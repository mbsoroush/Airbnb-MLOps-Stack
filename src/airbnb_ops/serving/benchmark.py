"""Time many single requests against one batch request (pure; the HTTP call is injected)."""
from __future__ import annotations

import http.client
import json
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

Post = Callable[[str, Mapping[str, Any]], tuple[int, Any]]


class KeepAliveClient:
    """One persistent HTTP connection, so the timings measure the API and not TCP set-up."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        parsed = urlparse(base_url)
        self._connection = http.client.HTTPConnection(
            parsed.hostname or "localhost", parsed.port or 80, timeout=timeout
        )

    def post(self, path: str, payload: Mapping[str, Any]) -> tuple[int, Any]:
        body = json.dumps(payload)
        self._connection.request("POST", path, body, {"Content-Type": "application/json"})
        response = self._connection.getresponse()
        data = response.read().decode("utf-8")
        return response.status, json.loads(data or "{}")

    def close(self) -> None:
        self._connection.close()


@dataclass(frozen=True)
class BenchmarkResult:
    n_predictions: int
    single_total_s: float
    single_ms_per_prediction: float
    batch_total_s: float  # median over the repeats
    batch_ms_per_prediction: float
    speedup: float
    batch_repeats: int
    errors: int  # responses that were not HTTP 200


def run_benchmark(
    post: Post,
    records: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 5,
    warmup: int = 3,
    clock: Callable[[], float] = time.perf_counter,
    single_path: str = "/predict",
    batch_path: str = "/predict-batch",
) -> BenchmarkResult:
    """N single calls (one after another) against one batch call of the same N records.

    The batch is timed `repeats` times and the median is reported, because a single timing of
    one call is noisy. Warm-up calls are not timed.
    """
    if not records:
        raise ValueError("no records to send")
    n = len(records)
    errors = 0

    def checked(path: str, payload: Mapping[str, Any]) -> None:
        nonlocal errors
        status, _ = post(path, payload)
        errors += status != 200

    for record in list(records)[:warmup]:
        checked(single_path, record)
    checked(batch_path, {"records": list(records)})

    start = clock()
    for record in records:
        checked(single_path, record)
    single_total = clock() - start

    timings = []
    for _ in range(repeats):
        start = clock()
        checked(batch_path, {"records": list(records)})
        timings.append(clock() - start)
    batch_total = statistics.median(timings)

    return BenchmarkResult(
        n_predictions=n,
        single_total_s=single_total,
        single_ms_per_prediction=single_total / n * 1000,
        batch_total_s=batch_total,
        batch_ms_per_prediction=batch_total / n * 1000,
        speedup=single_total / batch_total if batch_total else float("inf"),
        batch_repeats=repeats,
        errors=errors,
    )


def render_table(result: BenchmarkResult) -> str:
    n = result.n_predictions
    rows = [
        ("Mode", "Calls", "Predictions", "Total time (s)", "Time per prediction (ms)"),
        (f"{n} single calls", str(n), str(n), f"{result.single_total_s:.3f}",
         f"{result.single_ms_per_prediction:.2f}"),
        ("1 batch call", "1", str(n), f"{result.batch_total_s:.3f}",
         f"{result.batch_ms_per_prediction:.2f}"),
    ]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def render_report(result: BenchmarkResult, url: str) -> str:
    return (
        "# API benchmark: single calls against one batch\n\n"
        f"- Target: `{url}`\n"
        f"- {result.n_predictions} predictions each way; the batch is timed "
        f"{result.batch_repeats} times and the median is shown; single calls use one "
        "persistent connection, one after another\n\n"
        f"{render_table(result)}\n\n"
        f"The batch call is **{result.speedup:.1f} times faster** for the same predictions. "
        f"Non-200 responses during the run: {result.errors}.\n"
    )
