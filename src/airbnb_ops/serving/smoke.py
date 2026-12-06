"""A smoke test for a running API: sends the example requests and checks the answers (pure)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HttpFn = Callable[[str, str, dict | None], tuple[int, dict]]


@dataclass(frozen=True)
class SmokeResult:
    name: str
    expected: int
    status: int
    ok: bool
    detail: str


def default_http(method: str, url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(body or "{}")
        except ValueError:
            return exc.code, {"raw": body}


def _load(directory: Path, name: str) -> dict:
    return json.loads((Path(directory) / name).read_text(encoding="utf-8"))


def run_smoke(base_url: str, examples_dir: Path, http: HttpFn = default_http) -> list[SmokeResult]:
    """Health, model info, valid predictions (batch and its alias) and three bad requests."""
    base = base_url.rstrip("/")
    results: list[SmokeResult] = []

    def check(name: str, method: str, path: str, payload, expected: int,
              predicate: Callable[[dict], tuple[bool, str]]) -> None:
        try:
            status, body = http(method, base + path, payload)
        except Exception as exc:  # noqa: BLE001 - an unreachable API is a failed check
            results.append(SmokeResult(name, expected, 0, False, f"{type(exc).__name__}: {exc}"))
            return
        ok, detail = predicate(body) if status == expected else (False, str(body)[:200])
        results.append(SmokeResult(name, expected, status, ok and status == expected, detail))

    def has(key: str) -> Callable[[dict], tuple[bool, str]]:
        return lambda body: (key in body, f"has {key}" if key in body else f"no {key}")

    def names(key: str, field: str) -> Callable[[dict], tuple[bool, str]]:
        def predicate(body: dict) -> tuple[bool, str]:
            listed: Any = body.get(key, [])
            if listed and isinstance(listed[0], dict):
                listed = [item.get("field") for item in listed]
            return field in listed, f"{key} = {listed}"
        return predicate

    def batch_count(body: dict) -> tuple[bool, str]:
        n = len(body.get("predictions", []))
        return n > 0 and body.get("count") == n, f"count={body.get('count')}"

    check("GET /health", "GET", "/health", None, 200,
          lambda b: (b.get("model_loaded") is True, f"model_loaded={b.get('model_loaded')}"))
    check("GET /model-info", "GET", "/model-info", None, 200, has("run_id"))
    check("POST /predict (valid)", "POST", "/predict",
          _load(examples_dir, "valid_predict_request.json"), 200, has("prediction_label"))
    check("POST /predict-batch (valid)", "POST", "/predict-batch",
          _load(examples_dir, "valid_batch_request.json"), 200, batch_count)
    check("POST /predict/batch (alias)", "POST", "/predict/batch",
          _load(examples_dir, "valid_batch_request.json"), 200, batch_count)
    check("POST /predict (missing listing_price)", "POST", "/predict",
          _load(examples_dir, "bad_request_missing_field.json"), 422,
          names("missing_fields", "listing_price"))
    check("POST /predict (wrong type)", "POST", "/predict",
          _load(examples_dir, "bad_request_wrong_type.json"), 422,
          names("invalid_fields", "accommodates"))
    check("POST /predict (leakage field)", "POST", "/predict",
          _load(examples_dir, "bad_request_leakage_field.json"), 422,
          names("forbidden_fields", "high_demand_proxy"))
    return results
