from pathlib import Path

from airbnb_ops.serving.smoke import run_smoke

EXAMPLES = Path(__file__).parent.parent / "api_examples"


def healthy_http(method, url, payload):
    path = url.split("localhost:8000")[1]
    if path == "/health":
        return 200, {"status": "ok", "model_loaded": True}
    if path == "/model-info":
        return 200, {"run_id": "abc"}
    if path in ("/predict-batch", "/predict/batch"):
        return 200, {"count": 2, "predictions": [{}, {}]}
    if "high_demand_proxy" in payload:
        return 422, {"forbidden_fields": ["high_demand_proxy"]}
    if "listing_price" not in payload:
        return 422, {"missing_fields": ["listing_price"]}
    if payload.get("accommodates") == "large":
        return 422, {"invalid_fields": [{"field": "accommodates"}]}
    return 200, {"prediction": 1, "prediction_label": "high_demand_proxy"}


def test_a_healthy_api_passes_all_eight_checks():
    results = run_smoke("http://localhost:8000/", EXAMPLES, healthy_http)
    assert len(results) == 8
    assert "POST /predict/batch (alias)" in [r.name for r in results]
    assert all(r.ok for r in results), [r for r in results if not r.ok]


def test_a_leaky_api_that_accepts_the_forbidden_field_fails():
    def leaky(method, url, payload):
        if payload and "high_demand_proxy" in payload:
            return 200, {"prediction": 1, "prediction_label": "x"}
        return healthy_http(method, url, payload)

    results = {r.name: r for r in run_smoke("http://localhost:8000", EXAMPLES, leaky)}
    assert not results["POST /predict (leakage field)"].ok
    assert results["POST /predict (valid)"].ok


def test_a_model_that_is_not_loaded_fails_the_health_check():
    def not_loaded(method, url, payload):
        if url.endswith("/health"):
            return 503, {"model_loaded": False}
        return healthy_http(method, url, payload)

    results = {r.name: r for r in run_smoke("http://localhost:8000", EXAMPLES, not_loaded)}
    assert not results["GET /health"].ok and results["GET /health"].status == 503


def test_an_unreachable_api_fails_every_check_without_raising():
    def down(method, url, payload):
        raise ConnectionRefusedError("nothing is listening")

    results = run_smoke("http://localhost:8000", EXAMPLES, down)
    assert len(results) == 8 and not any(r.ok for r in results)
    assert all("ConnectionRefusedError" in r.detail for r in results)


def test_the_error_body_must_name_the_field():
    def vague(method, url, payload):
        status, body = healthy_http(method, url, payload)
        return (status, {}) if status == 422 else (status, body)

    results = run_smoke("http://localhost:8000", EXAMPLES, vague)
    assert [r.ok for r in results].count(False) == 3
