"""The model bundle: manifest, tamper detection, a self-contained predict.py, determinism and
adversarial input (needs scikit-learn)."""
import importlib.util
import json
import math
import shutil

import pytest
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from airbnb_ops.cli import app
from airbnb_ops.ml.columns import make_column_plan
from airbnb_ops.ml.pipeline import build_pipeline
from airbnb_ops.serving.bundle import (
    BUNDLE_FILES,
    INFO_FILE,
    MANIFEST_FILE,
    MODEL_FILE,
    PREDICT_FILE,
    ExportError,
    load_export,
    seal_export,
    verify_export,
    write_export,
)
from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from airbnb_ops.serving.predictor import predict_rows
from api_support import make_bundle
from ml_synthetic import make_feature_frame

runner = CliRunner()


@pytest.fixture(scope="module")
def trained():
    frame = make_feature_frame()
    plan = make_column_plan(frame)
    pipeline = build_pipeline(plan, LogisticRegression(max_iter=2000))
    pipeline.fit(frame[list(plan.input_columns)], frame["high_demand_proxy"])
    return pipeline, frame, plan


@pytest.fixture()
def sealed(trained, tmp_path):
    pipeline, _, plan = trained
    bundle = make_bundle(
        pipeline, input_columns=list(plan.input_columns),
        excluded_constant_columns=list(plan.excluded_constant),
    )
    return write_export(bundle, tmp_path)


def _manifest(folder):
    return json.loads((folder / MANIFEST_FILE).read_text())


def test_an_export_is_a_sealed_bundle_with_a_manifest_of_every_file(sealed):
    manifest = _manifest(sealed)
    assert [f["name"] for f in manifest["files"]] == list(BUNDLE_FILES)
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in manifest["files"])
    assert len(manifest["bundle_sha256"]) == 64 and manifest["run_id"] == "abc123"
    assert {"python", "scikit-learn", "pandas", "numpy", "joblib"} <= set(manifest["environment"])
    assert verify_export(sealed) == []


def test_changing_the_model_file_is_detected(sealed):
    with open(sealed / MODEL_FILE, "ab") as handle:
        handle.write(b"x")
    assert any(MODEL_FILE in p for p in verify_export(sealed))
    with pytest.raises(ExportError, match="failed verification"):
        load_export(sealed)


def test_changing_the_metadata_is_detected_too(sealed):
    info = json.loads((sealed / INFO_FILE).read_text())
    info["params"]["threshold"] = "0.01"
    (sealed / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n")
    assert any(INFO_FILE in p for p in verify_export(sealed))
    with pytest.raises(ExportError):
        load_export(sealed)


def test_a_missing_or_extra_file_is_detected(sealed):
    (sealed / "notes.txt").write_text("not part of the bundle")
    assert any("notes.txt" in p for p in verify_export(sealed))
    (sealed / "notes.txt").unlink()
    (sealed / PREDICT_FILE).unlink()
    assert any(PREDICT_FILE in p and "missing" in p for p in verify_export(sealed))


def test_a_tampered_manifest_is_detected(sealed):
    manifest = _manifest(sealed)
    manifest["files"][0]["sha256"] = "0" * 64
    (sealed / MANIFEST_FILE).write_text(json.dumps(manifest))
    assert verify_export(sealed)


def test_an_old_export_without_a_manifest_still_loads_and_can_be_sealed(sealed):
    (sealed / MANIFEST_FILE).unlink()
    (sealed / PREDICT_FILE).unlink()
    assert load_export(sealed).run_id == "abc123"  # falls back to the model hash check
    assert verify_export(sealed) == [f"{MANIFEST_FILE} is missing (run `airbnb-ops seal-bundle`)"]
    seal_export(sealed)
    assert verify_export(sealed) == []


def test_sealing_a_folder_without_a_model_is_an_error(tmp_path):
    with pytest.raises(ExportError):
        seal_export(tmp_path)


def test_the_cli_verifies_seals_and_reports_a_broken_bundle(sealed, tmp_path):
    root = sealed.parent
    ok = runner.invoke(app, ["verify-bundle", "--path", str(root)])
    assert ok.exit_code == 0 and "intact" in ok.output
    (sealed / MANIFEST_FILE).unlink()
    assert runner.invoke(app, ["verify-bundle", "--path", str(root)]).exit_code == 1
    assert runner.invoke(app, ["seal-bundle", "--path", str(root)]).exit_code == 0
    assert runner.invoke(app, ["verify-bundle", "--path", str(root)]).exit_code == 0
    (sealed / MODEL_FILE).write_bytes(b"broken")
    assert runner.invoke(app, ["verify-bundle", "--path", str(root)]).exit_code == 1
    assert runner.invoke(app, ["verify-bundle", "--path", str(tmp_path / "none")]).exit_code == 1


def _import_predict(folder):
    spec = importlib.util.spec_from_file_location("bundle_predict_copy", folder / PREDICT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_standalone_predict_file_matches_the_serving_path(sealed, trained):
    _, frame, plan = trained
    standalone = _import_predict(sealed)
    model, info = standalone.load_bundle(sealed)
    records = frame[list(plan.input_columns)].head(30).astype(object)
    records = records.where(records.notna(), None).to_dict("records")
    mine = standalone.predict(model, info, records, threshold=0.5)
    served = predict_rows(load_export(sealed).pipeline, records, plan.input_columns, 0.5)
    assert [m["prediction"] for m in mine] == [s["prediction"] for s in served]
    assert [m["probability"] for m in mine] == [s["probability"] for s in served]


def test_the_standalone_predict_file_refuses_a_tampered_bundle_and_bad_records(sealed):
    standalone = _import_predict(sealed)
    model, info = standalone.load_bundle(sealed)
    with pytest.raises(ValueError, match="input columns"):
        standalone.predict(model, info, [{"accommodates": 2}])
    (sealed / MODEL_FILE).write_bytes(b"broken")
    with pytest.raises(ValueError, match="does not match"):
        standalone.load_bundle(sealed)


def test_the_standalone_file_is_a_copy_of_the_packaged_template(sealed):
    from airbnb_ops.serving import bundle_predict

    assert (sealed / PREDICT_FILE).read_text() == open(bundle_predict.__file__).read()


def test_loading_twice_and_predicting_twice_gives_identical_output(sealed):
    first, second = load_export(sealed), load_export(sealed)
    rows = [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD] * 10
    a = predict_rows(first.pipeline, rows, FEATURE_COLUMNS, 0.5)
    b = predict_rows(second.pipeline, rows, FEATURE_COLUMNS, 0.5)
    assert a == b == predict_rows(first.pipeline, rows, FEATURE_COLUMNS, 0.5)


def test_exporting_the_same_model_twice_gives_the_same_model_hash(trained, tmp_path):
    pipeline, _, plan = trained
    bundle = make_bundle(pipeline, input_columns=list(plan.input_columns))
    first = write_export(bundle, tmp_path / "a")
    second = write_export(bundle, tmp_path / "b")
    hashes = [
        {f["name"]: f["sha256"] for f in _manifest(folder)["files"]}[MODEL_FILE]
        for folder in (first, second)
    ]
    assert hashes[0] == hashes[1]


def _record(**changes):
    return {**EXAMPLE_RECORD, **changes}


ADVERSARIAL = {
    "huge numbers": _record(listing_price=1e12, accommodates=10**9, host_listing_count=10**9),
    "zeros": _record(accommodates=0, minimum_nights=0, maximum_nights=0, listing_price=0.0),
    "all optional fields missing": _record(
        bedrooms=None, beds=None, bathrooms=None, listing_price=None,
        total_reviews_before_cutoff=None, unique_reviewers_before_cutoff=None,
        avg_comment_len_before_cutoff=None, max_comment_len_before_cutoff=None,
        days_since_last_review=None, avg_minimum_nights_calendar_last_90d=None,
        avg_maximum_nights_calendar_last_90d=None, avg_minimum_nights_calendar_last_30d=None,
        avg_maximum_nights_calendar_last_30d=None),
    "unseen categories": _record(
        room_type="Spaceship", property_type="Castle", neighbourhood_name="Atlantis"),
    "empty strings": _record(room_type="", property_type="", neighbourhood_name=""),
    "unicode and very long text": _record(
        neighbourhood_name="München-Schwabing é中文" * 500),
    "extreme rates": _record(available_rate_last_30d=1.0, available_rate_last_90d=0.0),
}


@pytest.mark.parametrize("case", sorted(ADVERSARIAL))
def test_unusual_but_valid_input_gives_a_probability_not_a_crash(sealed, case):
    bundle = load_export(sealed)
    result = predict_rows(bundle.pipeline, [ADVERSARIAL[case]], FEATURE_COLUMNS, 0.5)[0]
    assert 0.0 <= result["probability"] <= 1.0 and not math.isnan(result["probability"])
    assert result["prediction"] in (0, 1)


def test_a_batch_of_adversarial_rows_is_scored_in_one_call_in_order(sealed):
    bundle = load_export(sealed)
    rows = [ADVERSARIAL[name] for name in sorted(ADVERSARIAL)]
    batch = predict_rows(bundle.pipeline, rows, FEATURE_COLUMNS, 0.5)
    single = [predict_rows(bundle.pipeline, [r], FEATURE_COLUMNS, 0.5)[0] for r in rows]
    assert batch == single


def test_the_copied_bundle_keeps_working_after_a_move(sealed, tmp_path):
    moved = tmp_path / "elsewhere" / "bundle"
    shutil.copytree(sealed, moved)
    assert verify_export(moved) == []
