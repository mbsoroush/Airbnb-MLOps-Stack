"""The FastAPI app with a fake model (needs `serve`; no MLflow, no database)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airbnb_ops.serving.app import create_app
from airbnb_ops.serving.contract import FEATURE_COLUMNS, FORBIDDEN_FIELDS
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from airbnb_ops.serving.settings import ServingSettings
from api_support import FakeModel, make_bundle, make_service

EXAMPLES = Path(__file__).parent.parent / "api_examples"


def _example(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def _client(model=None, bundle=None, settings=None, loaded=True):
    model = model or FakeModel([0.62])
    service = make_service(
        (bundle or make_bundle(model)) if loaded else None, settings, load=False
    )
    return TestClient(create_app(service)), model


@pytest.fixture()
def client():
    test_client, model = _client()
    with test_client:
        test_client.model = model
        yield test_client


@pytest.fixture()
def empty_client():
    test_client, _ = _client(loaded=False)
    with test_client:
        yield test_client


def test_the_root_and_swagger_are_available(client):
    assert client.get("/").json()["docs"] == "/docs"
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/", "/health", "/model-info", "/predict", "/predict-batch"} <= set(paths)


def test_health_is_200_when_the_model_loaded_during_startup(client):
    body = client.get("/health").json()
    assert client.get("/health").status_code == 200
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_health_is_503_with_the_reason_when_no_model_is_loaded(empty_client):
    response = empty_client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False
    assert "no model here" in response.json()["error"]
    assert empty_client.get("/").status_code == 200  # the app itself stays up


def test_predictions_are_503_without_a_model(empty_client):
    for path, payload in (("/predict", EXAMPLE_RECORD),
                          ("/predict-batch", {"records": [EXAMPLE_RECORD]})):
        response = empty_client.post(path, json=payload)
        assert response.status_code == 503
        assert response.json()["detail"]["message"] == "The model is not loaded."
        assert "no model here" in response.json()["detail"]["reason"]


def test_model_info_describes_the_served_run(client):
    body = client.get("/model-info").json()
    assert body["run_id"] == "abc123" and body["dataset_version"] == "v1"
    assert body["threshold"] == 0.5 and body["feature_count"] == 26
    assert body["versions"]["trained_sklearn"] == "1.5.2"


def test_model_info_without_a_model_reports_the_error(empty_client):
    body = empty_client.get("/model-info").json()
    assert body["model_loaded"] is False and body["run_id"] is None
    assert "no model here" in body["error"]


def test_a_valid_prediction_has_the_documented_shape(client):
    response = client.post("/predict", json=_example("valid_predict_request.json"))
    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1, "prediction_label": "high_demand_proxy",
        "probability": 0.62, "threshold": 0.5,
    }


def test_the_model_receives_the_training_columns_in_training_order(client):
    client.post("/predict", json={**EXAMPLE_RECORD, "listing_price": None})
    seen = client.model.seen[-1]
    assert list(seen.columns) == list(FEATURE_COLUMNS)
    assert seen["listing_price"].isna().all()


def test_a_batch_keeps_order_and_reports_the_count():
    test_client, model = _client(FakeModel([0.9, 0.1]))
    with test_client:
        response = test_client.post("/predict-batch", json=_example("valid_batch_request.json"))
    body = response.json()
    assert response.status_code == 200 and body["count"] == 2
    assert [p["prediction"] for p in body["predictions"]] == [1, 0]
    assert model.seen[0]["accommodates"].tolist() == [2, 1]


def test_the_batch_alias_behaves_exactly_like_predict_batch():
    test_client, _ = _client(FakeModel([0.9, 0.1]))
    with test_client:
        body = _example("valid_batch_request.json")
        original = test_client.post("/predict-batch", json=body)
        alias = test_client.post("/predict/batch", json=body)
        bad = test_client.post("/predict/batch", json={"records": [
            {**EXAMPLE_RECORD, "high_demand_proxy": 1}]})
        paths = test_client.get("/openapi.json").json()["paths"]
    assert alias.status_code == 200 and alias.json() == original.json()
    assert bad.status_code == 422 and bad.json()["forbidden_fields"] == ["high_demand_proxy"]
    assert "/predict/batch" in paths and "/predict-batch" in paths


def test_every_operation_id_in_the_openapi_is_unique(client):
    spec = client.get("/openapi.json").json()
    ids = [op["operationId"] for path in spec["paths"].values() for op in path.values()]
    assert len(ids) == len(set(ids)) and "predict_batch_alias" in ids


def test_the_batch_alias_is_503_without_a_model(empty_client):
    response = empty_client.post("/predict/batch", json={"records": [EXAMPLE_RECORD]})
    assert response.status_code == 503


def test_batch_limits_are_1_and_100(client):
    full = client.post("/predict-batch", json={"records": [EXAMPLE_RECORD] * 100})
    assert full.status_code == 200
    for records in ([], [EXAMPLE_RECORD] * 101):
        response = client.post("/predict-batch", json={"records": records})
        assert response.status_code == 422
        assert response.json()["invalid_fields"][0]["field"] == "records"


def test_the_threshold_override_changes_the_decision():
    test_client, _ = _client(settings=ServingSettings(threshold_override=0.7))
    with test_client:
        body = test_client.post("/predict", json=EXAMPLE_RECORD).json()
        assert test_client.get("/model-info").json()["threshold"] == 0.7
    assert body["prediction"] == 0 and body["threshold"] == 0.7 and body["probability"] == 0.62


def test_the_positive_class_comes_from_classes_not_column_one():
    test_client, _ = _client(FakeModel([0.8], classes=(1, 0)))
    with test_client:
        assert test_client.post("/predict", json=EXAMPLE_RECORD).json()["probability"] == 0.8


def test_missing_field_is_named(client):
    response = client.post("/predict", json=_example("bad_request_missing_field.json"))
    assert response.status_code == 422
    assert response.json()["missing_fields"] == ["listing_price"]
    assert "Missing required fields: listing_price" in response.json()["message"]


def test_wrong_type_is_named(client):
    response = client.post("/predict", json=_example("bad_request_wrong_type.json"))
    assert response.status_code == 422
    assert response.json()["invalid_fields"][0]["field"] == "accommodates"


def test_the_leakage_field_is_rejected_by_name(client):
    response = client.post("/predict", json=_example("bad_request_leakage_field.json"))
    body = response.json()
    assert response.status_code == 422
    assert body["forbidden_fields"] == ["high_demand_proxy"]
    assert "high_demand_proxy" in body["message"] and "Forbidden fields" in body["message"]
    assert not client.model.seen  # the model was never called


@pytest.mark.parametrize("field", FORBIDDEN_FIELDS)
def test_every_forbidden_field_is_named_in_single_and_batch_requests(client, field):
    single = client.post("/predict", json={**EXAMPLE_RECORD, field: 123456})
    assert single.json()["forbidden_fields"] == [field]
    batch = client.post("/predict-batch",
                        json={"records": [EXAMPLE_RECORD, {**EXAMPLE_BUSY_RECORD, field: 1}]})
    assert batch.status_code == 422 and batch.json()["forbidden_fields"] == [field]


def test_unknown_fields_are_named_separately(client):
    response = client.post("/predict", json={**EXAMPLE_RECORD, "colour": "red"})
    body = response.json()
    assert body["unknown_fields"] == ["colour"] and not body["forbidden_fields"]


@pytest.mark.parametrize("field,value", [("accommodates", "2"), ("instant_bookable", "true"),
                                         ("listing_price", "145"), ("minimum_nights", -1),
                                         ("available_rate_last_30d", 1.5)])
def test_strict_types_and_ranges_return_422(client, field, value):
    response = client.post("/predict", json={**EXAMPLE_RECORD, field: value})
    assert response.status_code == 422
    assert response.json()["invalid_fields"][0]["field"] == field


def test_null_is_fine_for_optional_fields_and_not_for_required_ones(client):
    assert client.post("/predict", json={**EXAMPLE_RECORD, "bedrooms": None}).status_code == 200
    assert client.post("/predict", json={**EXAMPLE_RECORD, "accommodates": None}).status_code == 422


def test_malformed_json_gets_a_clear_422(client):
    response = client.post("/predict", content=b"{not json",
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422 and "not valid JSON" in response.text


def test_error_bodies_do_not_echo_the_values_that_were_sent(client):
    response = client.post("/predict", json={**EXAMPLE_RECORD, "room_type": 987654})
    assert response.status_code == 422 and "987654" not in response.text


def test_a_model_failure_is_a_clean_500_and_the_service_stays_up():
    class Broken(FakeModel):
        def predict_proba(self, X):
            raise RuntimeError("secret internal detail")

    test_client, _ = _client(Broken())
    with test_client:
        response = test_client.post("/predict", json=EXAMPLE_RECORD)
        assert response.status_code == 500
        assert response.json()["detail"]["error"] == "RuntimeError"
        assert "secret internal detail" not in response.text
        assert test_client.get("/health").status_code == 200


def test_the_openapi_documents_the_error_responses(client):
    spec = client.get("/openapi.json").json()
    responses = spec["paths"]["/predict"]["post"]["responses"]
    assert {"200", "422", "503"} <= set(responses)
    assert spec["components"]["schemas"]["ListingFeatures"]["additionalProperties"] is False
    assert "example" in spec["components"]["schemas"]["ListingFeatures"]


@pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "NaN"])
def test_non_finite_numbers_are_rejected_not_passed_to_the_model(client, literal):
    body = json.dumps(EXAMPLE_RECORD).replace(
        '"listing_price": 145.0', f'"listing_price": {literal}')
    assert literal in body
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
