# Stage 7 screenshots

1. `01_health.png`: `GET /health` of the Docker container returning 200 with `model_loaded: true`.
2. `04_docs.png`: the `/docs` page showing all endpoints, including the `/predict/batch` alias.
3. `05_docker_images.png`: `docker images airbnb-api`, showing `airbnb-api:optimized` against
   `airbnb-api:naive` and their sizes.

The prediction, batch and model-info responses are in `../api/`.
