# Stage 7 screenshots

Take these yourself. Name the files exactly as below and keep credentials out of the frame.

1. `01_health.png`: `GET /health` returning 200 with `model_loaded: true`. Start the service with
   `make api-up`, wait until `docker compose ps api` says `healthy`, open http://localhost:8000/docs,
   expand `GET /health`, then Try it out and Execute. Capture the response.
2. `02_predict.png`: `POST /predict` with the prefilled example, response code 200.
3. `03_batch.png`: `POST /predict-batch` (or its alias `POST /predict/batch`), response code 200 with
   two predictions.
4. `04_docs.png`: the `/docs` page showing all endpoints, including the `/predict/batch` alias.
5. `05_docker_images.png`: the output of `make images`, or of `docker images airbnb-api`, showing
   `airbnb-api:optimized` and `airbnb-api:naive` with their sizes.

`make api-smoke` checks the same endpoints from the command line before you take the screenshots.
