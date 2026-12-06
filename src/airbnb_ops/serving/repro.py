"""Reproducibility check: the same model must give the same answers for the same rows (pure)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

Predictor = Callable[[Sequence[Mapping[str, Any]]], list[dict[str, Any]]]


@dataclass(frozen=True)
class ReproResult:
    n_rows: int
    identical: bool  # every probability and decision is exactly equal
    match_rate: float  # share of rows whose probability and decision are exactly equal
    max_abs_diff: float  # largest probability difference between the two runs
    accuracy: float  # decisions against the true label on the sample (a sanity check only)
    majority_baseline: float  # accuracy of always predicting the majority class on the sample
    positive_rate: float
    threshold: float


def sample_rows(frame: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """A fixed random sample (same rows for the same seed); all rows if there are fewer than n."""
    if len(frame) <= n:
        return frame.reset_index(drop=True)
    return frame.sample(n=n, random_state=seed).reset_index(drop=True)


def run_repro_check(
    first: Predictor,
    second: Predictor,
    sample: pd.DataFrame,
    columns: Sequence[str],
    label: str,
    threshold: float,
) -> ReproResult:
    """Predict the sample with two predictors (two independent loads of the same model)."""
    if sample.empty:
        raise ValueError("the sample is empty")
    rows = sample[list(columns)].to_dict("records")
    a, b = first(rows), second(rows)
    prob_a = np.array([r["probability"] for r in a], dtype=float)
    prob_b = np.array([r["probability"] for r in b], dtype=float)
    pred_a = np.array([r["prediction"] for r in a])
    pred_b = np.array([r["prediction"] for r in b])
    same = (prob_a == prob_b) & (pred_a == pred_b)
    truth = sample[label].to_numpy()
    positive_rate = float(np.mean(truth))
    return ReproResult(
        n_rows=len(sample),
        identical=bool(same.all()),
        match_rate=float(np.mean(same)),
        max_abs_diff=float(np.max(np.abs(prob_a - prob_b))),
        accuracy=float(np.mean(pred_a == truth)),
        majority_baseline=max(positive_rate, 1 - positive_rate),
        positive_rate=positive_rate,
        threshold=float(threshold),
    )


def render_report(result: ReproResult, context: Mapping[str, Any]) -> str:
    """Markdown report; `context` says which model, dataset and sample were checked."""
    verdict = "PASSED: both runs are identical" if result.identical else "FAILED: runs differ"
    lines = [
        "# Reproducibility check",
        "",
        f"- Result: **{verdict}**",
        f"- Model run: `{context.get('run_id')}` ({context.get('run_name')}), loaded twice "
        f"from `{context.get('source')}`",
        f"- Dataset: `{context.get('dataset_version')}`, sample of {result.n_rows} rows from the "
        f"held-out test part (seed {context.get('seed')})",
        f"- Decision threshold: {result.threshold}",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Rows predicted twice | {result.n_rows} |",
        f"| Match rate (identical probability and decision) | {result.match_rate:.1%} |",
        f"| Largest probability difference | {result.max_abs_diff:.3g} |",
        f"| Accuracy against the label on this sample | {result.accuracy:.1%} |",
        f"| Accuracy of always predicting the majority class | {result.majority_baseline:.1%} |",
        f"| Positive rate in the sample | {result.positive_rate:.1%} |",
        "",
        "Fifty rows are too few for a reliable accuracy: it is only a sanity check that the "
        "served model is the one that was trained. Model quality is judged in the experiment "
        "report, on the full test part and with cross-validation.",
    ]
    return "\n".join(lines) + "\n"
