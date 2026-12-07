"""Request and prediction metrics in the Prometheus text format (pure, no dependencies).

Only counts and timings are recorded, never feature values: labels are the HTTP method, the
route template (not the raw URL), the status code and the predicted label.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

PREFIX = "airbnb_api"
DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
OTHER = "other"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(**labels: str) -> str:
    inner = ",".join(f'{key}="{_escape(str(value))}"' for key, value in labels.items())
    return "{" + inner + "}" if inner else ""


class _Histogram:
    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.total = 0
        self.sum = 0.0

    def observe(self, value: float) -> None:
        self.total += 1
        self.sum += value
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[index] += 1

    def lines(self, name: str, **labels: str) -> list[str]:
        out = [f"{name}_bucket{_labels(**labels, le=format(bound, 'g'))} {count}"
               for bound, count in zip(self.buckets, self.counts, strict=True)]
        out.append(f"{name}_bucket{_labels(**labels, le='+Inf')} {self.total}")
        out.append(f"{name}_sum{_labels(**labels)} {self.sum:.6f}")
        out.append(f"{name}_count{_labels(**labels)} {self.total}")
        return out


class Metrics:
    """Thread-safe counters and histograms for the API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._durations: dict[str, _Histogram] = {}
        self._predictions: dict[str, int] = defaultdict(int)
        self._probabilities = _Histogram(PROBABILITY_BUCKETS)

    def observe_request(self, method: str, path: str, status: int, seconds: float) -> None:
        with self._lock:
            self._requests[(method, path, str(status))] += 1
            self._durations.setdefault(path, _Histogram(DURATION_BUCKETS)).observe(seconds)

    def observe_predictions(self, results: Iterable[Mapping[str, Any]]) -> None:
        with self._lock:
            for result in results:
                self._predictions[str(result["prediction_label"])] += 1
                self._probabilities.observe(float(result["probability"]))

    def render(self, model_loaded: bool, run_id: str | None = None) -> str:
        """The Prometheus text exposition of everything recorded so far."""
        with self._lock:
            out = [
                f"# HELP {PREFIX}_requests_total HTTP requests by method, route and status.",
                f"# TYPE {PREFIX}_requests_total counter",
            ]
            for (method, path, status), count in sorted(self._requests.items()):
                out.append(
                    f"{PREFIX}_requests_total{_labels(method=method, path=path, status=status)}"
                    f" {count}"
                )
            out += [
                f"# HELP {PREFIX}_request_duration_seconds Request latency by route.",
                f"# TYPE {PREFIX}_request_duration_seconds histogram",
            ]
            for path, histogram in sorted(self._durations.items()):
                out += histogram.lines(f"{PREFIX}_request_duration_seconds", path=path)
            out += [
                f"# HELP {PREFIX}_predictions_total Predictions made, by predicted label.",
                f"# TYPE {PREFIX}_predictions_total counter",
            ]
            for label, count in sorted(self._predictions.items()):
                out.append(f"{PREFIX}_predictions_total{_labels(label=label)} {count}")
            out += [
                f"# HELP {PREFIX}_prediction_probability Probability of the positive class.",
                f"# TYPE {PREFIX}_prediction_probability histogram",
            ]
            out += self._probabilities.lines(f"{PREFIX}_prediction_probability")
            out += [
                f"# HELP {PREFIX}_model_loaded 1 when a model is loaded, 0 otherwise.",
                f"# TYPE {PREFIX}_model_loaded gauge",
                f"{PREFIX}_model_loaded {int(model_loaded)}",
            ]
            if model_loaded and run_id:
                out += [
                    f"# HELP {PREFIX}_model_info The served run (always 1).",
                    f"# TYPE {PREFIX}_model_info gauge",
                    f"{PREFIX}_model_info{_labels(run_id=run_id)} 1",
                ]
        return "\n".join(out) + "\n"
