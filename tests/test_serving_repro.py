import random

import numpy as np
import pandas as pd
import pytest

from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from airbnb_ops.serving.predictor import predict_rows
from airbnb_ops.serving.repro import render_report, run_repro_check, sample_rows
from api_support import FakeModel


def _frame(n=200, positive_rate=0.6, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(EXAMPLE_RECORD if i % 2 else EXAMPLE_BUSY_RECORD) for i in range(n)]
    frame = pd.DataFrame(rows)
    frame["accommodates"] = rng.integers(1, 8, n)  # something that differs per row
    frame["listing_id"] = np.arange(n)
    frame["high_demand_proxy"] = (rng.random(n) < positive_rate).astype(int)
    return frame


def _predictor(model, threshold=0.5):
    return lambda rows: predict_rows(model, rows, FEATURE_COLUMNS, threshold)


class NoisyModel(FakeModel):
    """A model that is not reproducible: its probabilities change on every call."""

    def predict_proba(self, X):
        self.probabilities = [random.random() for _ in range(len(X))]
        return super().predict_proba(X)


def test_the_sample_is_fixed_for_a_seed_and_has_the_requested_size():
    frame = _frame()
    a, b = sample_rows(frame, 50, 42), sample_rows(frame, 50, 42)
    assert len(a) == 50 and a["listing_id"].tolist() == b["listing_id"].tolist()
    assert sample_rows(frame, 50, 7)["listing_id"].tolist() != a["listing_id"].tolist()
    assert a["listing_id"].is_unique


def test_a_small_frame_is_used_in_full():
    assert len(sample_rows(_frame(n=20), 50, 42)) == 20


def test_a_deterministic_model_is_reproducible():
    sample = sample_rows(_frame(), 50, 42)
    model = FakeModel([0.9, 0.2, 0.55])
    result = run_repro_check(
        _predictor(model), _predictor(FakeModel([0.9, 0.2, 0.55])), sample, FEATURE_COLUMNS,
        "high_demand_proxy", 0.5,
    )
    assert result.identical and result.match_rate == 1.0 and result.max_abs_diff == 0.0
    assert result.n_rows == 50 and result.threshold == 0.5


def test_a_model_that_changes_between_runs_fails_the_check():
    sample = sample_rows(_frame(), 50, 42)
    result = run_repro_check(
        _predictor(NoisyModel()), _predictor(NoisyModel()), sample, FEATURE_COLUMNS,
        "high_demand_proxy", 0.5,
    )
    assert not result.identical and result.match_rate < 1.0 and result.max_abs_diff > 0


def test_a_tiny_probability_difference_is_not_hidden():
    sample = sample_rows(_frame(n=10), 10, 1)

    def shifted(rows):
        out = predict_rows(FakeModel([0.7]), rows, FEATURE_COLUMNS, 0.5)
        out[3]["probability"] += 1e-9
        return out

    result = run_repro_check(
        _predictor(FakeModel([0.7])), shifted, sample, FEATURE_COLUMNS, "high_demand_proxy", 0.5
    )
    assert not result.identical and result.match_rate == pytest.approx(0.9)


def test_accuracy_and_the_majority_baseline_are_computed_from_the_labels():
    sample = pd.DataFrame([{**EXAMPLE_RECORD, "high_demand_proxy": y} for y in [1, 1, 1, 0]])
    result = run_repro_check(
        _predictor(FakeModel([0.9])), _predictor(FakeModel([0.9])), sample, FEATURE_COLUMNS,
        "high_demand_proxy", 0.5,
    )
    assert result.accuracy == 0.75  # predicts 1 for all rows: right on three of four
    assert result.positive_rate == 0.75 and result.majority_baseline == 0.75


def test_missing_values_in_the_sample_are_passed_through():
    sample = _frame(n=5)
    sample["listing_price"] = np.nan
    seen = FakeModel([0.5])
    run_repro_check(_predictor(seen), _predictor(FakeModel([0.5])), sample, FEATURE_COLUMNS,
                    "high_demand_proxy", 0.5)
    assert seen.seen[0]["listing_price"].isna().all()


def test_an_empty_sample_is_refused():
    with pytest.raises(ValueError, match="empty"):
        run_repro_check(_predictor(FakeModel()), _predictor(FakeModel()), _frame().iloc[0:0],
                        FEATURE_COLUMNS, "high_demand_proxy", 0.5)


def test_the_report_states_the_verdict_and_the_caveat():
    sample = sample_rows(_frame(), 50, 42)
    ok = run_repro_check(_predictor(FakeModel()), _predictor(FakeModel()), sample,
                         FEATURE_COLUMNS, "high_demand_proxy", 0.5)
    context = {"run_id": "abc", "run_name": "v5", "source": "export", "dataset_version": "v1",
               "seed": 42}
    text = render_report(ok, context)
    for needle in ("PASSED", "abc", "Match rate", "100.0%", "majority class", "sanity check"):
        assert needle in text
    bad = run_repro_check(_predictor(NoisyModel()), _predictor(NoisyModel()), sample,
                          FEATURE_COLUMNS, "high_demand_proxy", 0.5)
    assert "FAILED" in render_report(bad, context)
