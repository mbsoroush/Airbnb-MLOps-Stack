"""Export and serve a real trained Pipeline (needs scikit-learn)."""
import json

import pytest
from sklearn.linear_model import LogisticRegression

from airbnb_ops.ml.columns import make_column_plan
from airbnb_ops.ml.metrics import positive_scores
from airbnb_ops.ml.pipeline import build_pipeline
from airbnb_ops.serving.bundle import (
    INFO_FILE,
    MODEL_FILE,
    POINTER_FILE,
    ExportError,
    load_export,
    write_export,
)
from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from airbnb_ops.serving.predictor import predict_rows
from airbnb_ops.serving.service import ModelService
from airbnb_ops.serving.settings import ServingSettings
from api_support import make_bundle
from ml_synthetic import make_feature_frame


@pytest.fixture(scope="module")
def trained():
    frame = make_feature_frame()
    plan = make_column_plan(frame)
    pipeline = build_pipeline(plan, LogisticRegression(max_iter=2000))
    pipeline.fit(frame[list(plan.input_columns)], frame["high_demand_proxy"])
    return pipeline, frame, plan


def _bundle(trained, **overrides):
    pipeline, _, plan = trained
    return make_bundle(
        pipeline, input_columns=list(plan.input_columns),
        excluded_constant_columns=list(plan.excluded_constant), **overrides,
    )


def test_an_export_has_the_model_its_info_and_a_pointer(trained, tmp_path):
    folder = write_export(_bundle(trained), tmp_path, "http://localhost:5001")
    assert folder == tmp_path / "abc123"
    assert (folder / MODEL_FILE).exists()
    assert (tmp_path / POINTER_FILE).read_text().strip() == "abc123"
    info = json.loads((folder / INFO_FILE).read_text())
    assert info["run_id"] == "abc123" and len(info["model_sha256"]) == 64
    assert info["input_columns"] == list(FEATURE_COLUMNS)
    assert info["tags"]["dataset_version"] == "v1"


def test_loading_from_the_root_or_the_folder_gives_the_same_predictions(trained, tmp_path):
    pipeline, frame, plan = trained
    folder = write_export(_bundle(trained), tmp_path)
    by_root, by_folder = load_export(tmp_path), load_export(folder)
    X = frame[list(plan.input_columns)].head(25)
    expected = positive_scores(pipeline, X)
    assert (positive_scores(by_root.pipeline, X) == expected).all()
    assert (positive_scores(by_folder.pipeline, X) == expected).all()
    assert by_root.source == "export" and by_root.run_id == "abc123"
    assert by_root.params["threshold"] == "0.5"


def test_a_tampered_model_file_is_refused(trained, tmp_path):
    folder = write_export(_bundle(trained), tmp_path)
    (folder / MODEL_FILE).write_bytes((folder / MODEL_FILE).read_bytes() + b"x")
    with pytest.raises(ExportError, match="failed verification"):
        load_export(tmp_path)


def test_a_tampered_model_in_an_export_without_a_manifest_still_fails_the_hash_check(
    trained, tmp_path
):
    folder = write_export(_bundle(trained), tmp_path)
    (folder / "MANIFEST.json").unlink()
    (folder / MODEL_FILE).write_bytes((folder / MODEL_FILE).read_bytes() + b"x")
    with pytest.raises(ExportError, match="does not match the hash"):
        load_export(tmp_path)


def test_a_missing_or_incomplete_export_says_how_to_create_it(tmp_path):
    with pytest.raises(ExportError, match="airbnb-ops export-model"):
        load_export(tmp_path)
    (tmp_path / POINTER_FILE).write_text("nope\n")
    with pytest.raises(ExportError, match="points at 'nope'"):
        load_export(tmp_path)


def test_a_run_without_an_id_cannot_be_exported(trained, tmp_path):
    with pytest.raises(ExportError, match="run id"):
        write_export(_bundle(trained, run_id=None), tmp_path)


def test_the_service_serves_an_export_end_to_end(trained, tmp_path):
    write_export(_bundle(trained), tmp_path)
    service = ModelService(ServingSettings(model_uri=str(tmp_path)))
    service.load()
    assert service.state.loaded, service.state.error
    info = service.info()
    assert info["source"] == "export" and info["run_id"] == "abc123"
    assert info["excluded_constant_columns"] == ["instant_bookable"]
    results = predict_rows(
        service.require_model().pipeline, [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD],
        service.columns, service.state.threshold,
    )
    assert len(results) == 2
    for r in results:
        assert 0 <= r["probability"] <= 1 and r["prediction"] in (0, 1)


def test_requests_with_nulls_and_unseen_categories_are_scored(trained):
    pipeline, _, plan = trained
    row = {**EXAMPLE_RECORD, "listing_price": None, "bedrooms": None,
           "days_since_last_review": None, "neighbourhood_name": "A quarter never seen"}
    (result,) = predict_rows(pipeline, [row], list(plan.input_columns), 0.5)
    assert 0 <= result["probability"] <= 1


def test_the_contract_columns_are_the_pipeline_inputs(trained):
    _, _, plan = trained
    assert list(plan.input_columns) == list(FEATURE_COLUMNS) == list(EXAMPLE_RECORD)
