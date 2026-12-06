"""The reproducibility check on a real exported pipeline, loaded twice (needs scikit-learn)."""
from sklearn.ensemble import RandomForestClassifier

from airbnb_ops.ml.columns import make_column_plan
from airbnb_ops.ml.pipeline import build_pipeline
from airbnb_ops.ml.split import stratified_split
from airbnb_ops.serving.bundle import load_export, write_export
from airbnb_ops.serving.predictor import predict_rows
from airbnb_ops.serving.repro import run_repro_check, sample_rows
from api_support import make_bundle
from ml_synthetic import make_feature_frame


def test_a_random_forest_exported_and_loaded_twice_predicts_identically(tmp_path):
    frame = make_feature_frame()
    split = stratified_split(frame)
    plan = make_column_plan(split.train)
    columns = list(plan.input_columns)
    forest = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42, n_jobs=1)
    pipeline = build_pipeline(plan, forest).fit(split.train[columns], split.y_train)
    write_export(make_bundle(pipeline, input_columns=columns), tmp_path)

    first, second = load_export(tmp_path), load_export(tmp_path)
    assert first.pipeline is not second.pipeline  # two independent loads

    def predictor(bundle):
        return lambda rows: predict_rows(bundle.pipeline, rows, columns, 0.5)

    sample = sample_rows(split.test, 50, 42)
    result = run_repro_check(predictor(first), predictor(second), sample, columns,
                             "high_demand_proxy", 0.5)
    assert result.identical and result.match_rate == 1.0 and result.n_rows == 50
    assert 0.0 <= result.accuracy <= 1.0
