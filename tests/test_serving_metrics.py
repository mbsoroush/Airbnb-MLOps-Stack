"""The Prometheus text output (pure)."""
import re

from airbnb_ops.serving.metrics import Metrics


def _value(text: str, series: str) -> float:
    match = re.search(rf"^{re.escape(series)} (\S+)$", text, re.M)
    assert match, f"{series} not found in:\n{text}"
    return float(match.group(1))


def _req(method, path, status):
    return f'airbnb_api_requests_total{{method="{method}",path="{path}",status="{status}"}}'


def test_an_empty_registry_still_renders_valid_text_with_the_model_gauge():
    text = Metrics().render(model_loaded=False)
    assert "# TYPE airbnb_api_requests_total counter" in text
    assert _value(text, "airbnb_api_model_loaded") == 0
    assert "airbnb_api_model_info" not in text.replace("# HELP airbnb_api_model_info", "")
    assert text.endswith("\n")


def test_requests_are_counted_by_method_route_and_status():
    m = Metrics()
    for status in (200, 200, 422):
        m.observe_request("POST", "/predict", status, 0.02)
    text = m.render(True, "abc123")
    assert _value(text, _req("POST", "/predict", 200)) == 2
    assert _value(text, _req("POST", "/predict", 422)) == 1


def test_the_latency_histogram_is_cumulative_and_consistent():
    m = Metrics()
    for seconds in (0.004, 0.02, 0.3, 20.0):
        m.observe_request("GET", "/health", 200, seconds)
    text = m.render(True)
    name = 'airbnb_api_request_duration_seconds_bucket{path="/health",le="%s"}'
    assert _value(text, name % "0.005") == 1
    assert _value(text, name % "0.025") == 2
    assert _value(text, name % "0.5") == 3
    assert _value(text, name % "10") == 3
    assert _value(text, name % "+Inf") == 4
    assert _value(text, 'airbnb_api_request_duration_seconds_count{path="/health"}') == 4
    total = _value(text, 'airbnb_api_request_duration_seconds_sum{path="/health"}')
    assert abs(total - 20.324) < 1e-6


def test_predictions_are_counted_by_label_and_probability_bucket():
    m = Metrics()
    m.observe_predictions([
        {"prediction_label": "high_demand_proxy", "probability": 0.91},
        {"prediction_label": "high_demand_proxy", "probability": 0.55},
        {"prediction_label": "not_high_demand_proxy", "probability": 0.12},
    ])
    text = m.render(True)
    assert _value(text, 'airbnb_api_predictions_total{label="high_demand_proxy"}') == 2
    assert _value(text, 'airbnb_api_predictions_total{label="not_high_demand_proxy"}') == 1
    assert _value(text, 'airbnb_api_prediction_probability_bucket{le="0.2"}') == 1
    assert _value(text, 'airbnb_api_prediction_probability_bucket{le="0.6"}') == 2
    assert _value(text, 'airbnb_api_prediction_probability_bucket{le="+Inf"}') == 3


def test_the_model_info_gauge_names_the_run_and_labels_are_escaped():
    text = Metrics().render(True, 'ab"c\\d\ne')
    assert _value(text, "airbnb_api_model_loaded") == 1
    assert 'run_id="ab\\"c\\\\d\\ne"' in text
