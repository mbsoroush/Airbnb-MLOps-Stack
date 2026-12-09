# Swagger screenshots (serving API)

Taken from the running service with the real model loaded. No credentials are visible in any of them.

1. `02_predict_schema.png`: `POST /predict` expanded, showing the request schema (the 26-field input contract).
2. `03_predict_success.png`: a successful `POST /predict` response.
3. `04_predict_validation_error.png`: the 422 that names the forbidden field `high_demand_proxy`.
4. `05_batch_predict_success.png`: a successful `POST /predict-batch` response with two predictions.
5. `06_model_info.png`: `GET /model-info`, showing the served run, its dataset and the threshold.

The page with all endpoints, including the `/predict/batch` alias, is `../deploy/04_docs.png`.
Start the API with `make api` (local) or `make api-up` (Docker); `make api-smoke` sends the same
requests from the command line.
