"""/metrics through the real app with a fake model."""
import re

import pytest
from fastapi.testclient import TestClient

from airbnb_ops.serving.app import create_app
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from api_support import FakeModel, make_bundle, make_service


@pytest.fixture()
def client():
    return TestClient(create_app(make_service(make_bundle(FakeModel([0.9, 0.2])))))


def _value(text, series):
    match = re.search(rf"^{re.escape(series)} (\S+)$", text, re.M)
    assert match, series
    return float(match.group(1))


def _req(method, path, status):
    return f'airbnb_api_requests_total{{method="{method}",path="{path}",status="{status}"}}'


def test_metrics_is_prometheus_text_and_reports_the_served_run(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert _value(response.text, "airbnb_api_model_loaded") == 1
    assert 'airbnb_api_model_info{run_id="abc123"} 1' in response.text


def test_requests_and_predictions_are_counted(client):
    client.post("/predict", json=EXAMPLE_RECORD)
    client.post("/predict-batch", json={"records": [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD]})
    text = client.get("/metrics").text
    assert _value(text, _req("POST", "/predict", 200)) == 1
    assert _value(
        text, _req("POST", "/predict-batch", 200)) == 1
    total = sum(float(v) for v in re.findall(r"^airbnb_api_predictions_total\{.*\} (\S+)$",
                                             text, re.M))
    assert total == 3
    assert _value(text, "airbnb_api_prediction_probability_count") == 3


def test_failed_requests_are_counted_under_their_status(client):
    client.post("/predict", json={**EXAMPLE_RECORD, "high_demand_proxy": 1})
    text = client.get("/metrics").text
    assert _value(text, _req("POST", "/predict", 422)) == 1
    assert "airbnb_api_predictions_total" not in re.sub(r"^#.*$", "", text, flags=re.M)


def test_unknown_urls_share_one_label_so_the_series_count_stays_bounded(client):
    for number in range(5):
        client.get(f"/no-such-page-{number}")
    text = client.get("/metrics").text
    assert _value(text, _req("GET", "other", 404)) == 5
    assert "no-such-page" not in text


def test_no_feature_value_or_text_reaches_the_metrics(client):
    client.post("/predict", json=EXAMPLE_RECORD)
    text = client.get("/metrics").text
    for value in (EXAMPLE_RECORD["neighbourhood_name"], EXAMPLE_RECORD["property_type"],
                  str(EXAMPLE_RECORD["listing_price"])):
        assert value not in text


def test_without_a_model_metrics_still_answer_and_say_so():
    client = TestClient(create_app(make_service(None)))
    text = client.get("/metrics").text
    assert _value(text, "airbnb_api_model_loaded") == 0
    assert client.post("/predict", json=EXAMPLE_RECORD).status_code == 503
    assert _value(client.get("/metrics").text,
                  _req("POST", "/predict", 503)) == 1
