# Metrics

The API exposes `GET /metrics` in the Prometheus text format. It uses no extra dependency (the
format is written by `serving/metrics.py`), and it answers even when no model is loaded.

| Metric | Type | Labels | Use |
|---|---|---|---|
| `airbnb_api_requests_total` | counter | method, path, status | traffic and error rate (for example 422 and 503) |
| `airbnb_api_request_duration_seconds` | histogram | path | latency per route |
| `airbnb_api_predictions_total` | counter | label | share of `high_demand_proxy` predictions |
| `airbnb_api_prediction_probability` | histogram | none | spread of predicted probabilities |
| `airbnb_api_model_loaded` | gauge | none | 1 when a model is loaded |
| `airbnb_api_model_info` | gauge | run_id | which run is served |

`path` is the route template (`/predict`), and every unknown URL is counted as `other`, so a
scanner cannot create endless series. Labels never contain feature values or text.

## Look at it

```bash
make api-up
curl -s http://localhost:8000/metrics | head -40
```

On the kind cluster, `kubectl port-forward svc/airbnb-api 8000:80` gives the same address. The pods
carry the `prometheus.io/*` annotations, which a Prometheus with annotation-based discovery reads.

A scrape job for a Prometheus on the same host:

```yaml
scrape_configs:
  - job_name: airbnb-api
    metrics_path: /metrics
    static_configs:
      - targets: ["localhost:8000"]
```

## Not included

No Prometheus, Grafana or Alertmanager is installed by this repository, so there are no
dashboards or alerts. The prediction histogram is a starting point for drift monitoring (compare
its shape over time with the training data), but nothing here compares them: drift detection,
model quality monitoring against real outcomes, and retraining triggers are not built.
