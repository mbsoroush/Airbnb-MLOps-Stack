.PHONY: install lint test test-db db-up db-down ingest view features features-v2 perf bi-up bi-setup bi-down af-up af-trigger af-test af-down mlflow-up mlflow-down experiments experiments-dry compare-runs export-model api api-build api-up api-down api-smoke repro-check benchmark images k8s-validate compose-check demo-model kind-demo kind-down verify-bundle seal-bundle run

install:
	python -m pip install -e ".[db,dev,features,ml,serve]"

lint:
	python -m ruff check .

test:
	python -m pytest

# Includes integration tests. Uses a separate airbnb_test database, never your main data.
test-db:
	AIRBNB_DB_HOST=localhost python -m pytest

db-up:
	docker compose up -d postgres

db-down:
	docker compose down

# Needs data/raw/munich/{listings,calendar,reviews}.csv.gz
ingest:
	docker compose run --rm ingest

# (Re)create the materialized view analytics.mv_airbnb_neighbourhood_summary
view:
	airbnb-ops build-view

# Feature dataset: versioned feature datasets under data/features/ (needs make ingest first).
# The cutoff of each version lives in src/airbnb_ops/features/versions.py: v1 uses the earliest
# valid cutoff, v2 avoids the Christmas and New Year label window of v1.
features:
	airbnb-ops build-features --version v1

features-v2:
	airbnb-ops build-features --version v2

# EXPLAIN ANALYZE + benchmark; writes reports/sql_performance.md and the plan
perf:
	airbnb-ops perf-report

# Metabase: start it, then (once Metabase is up) create the read-only DB role and
# provision admin, connection and dashboard. Needs AIRBNB_READER_PASSWORD and
# METABASE_ADMIN_PASSWORD in .env (see .env.example) and the view built (make view).
bi-up:
	docker compose up -d metabase

bi-setup:
	airbnb-ops create-reader
	airbnb-ops metabase-setup

bi-down:
	docker compose stop metabase

# Airflow: start it (needs AIRFLOW_ADMIN_PASSWORD in .env and the view built), then trigger the DAG.
# Open http://localhost:8080. The run report lands in reports/airflow_runs/.
af-up:
	docker compose up -d airflow

af-trigger:
	docker compose exec airflow airflow dags unpause airbnb_neighbourhood_summary
	docker compose exec airflow airflow dags trigger airbnb_neighbourhood_summary

# Run the DAG once in-process (no scheduler), handy for debugging.
af-test:
	docker compose exec airflow airflow dags test airbnb_neighbourhood_summary

af-down:
	docker compose stop airflow

# Experiment tracking (stage 5). `make mlflow-up` starts the local MLflow server on
# http://localhost:5001 (development setup, no authentication). `make experiments` trains every
# run on the v1 feature dataset, logs it, selects the final model and writes
# reports/experiments_v1.md. `make experiments-dry` does the same in memory, without a server.
mlflow-up:
	docker compose up -d --build mlflow

mlflow-down:
	docker compose stop mlflow

experiments:
	airbnb-ops experiments --version v1 --robustness-version v2

experiments-dry:
	airbnb-ops experiments --version v1 --robustness-version v2 --dry-run

compare-runs:
	airbnb-ops compare-runs

# Model serving (stage 6). `make export-model` writes the selected model to ./models (needs
# `make mlflow-up` and `make experiments` first). `make api` runs the API locally (Swagger at
# http://127.0.0.1:8000/docs); `make api-up` runs it in Docker on port 8000 and serves ./models.
# `make api-smoke` sends the example requests in api_examples/ to the running API.
export-model:
	airbnb-ops export-model

api:
	airbnb-ops serve

api-build:
	docker compose build api

api-up:
	docker compose up -d --build api

api-down:
	docker compose stop api

api-smoke:
	airbnb-ops api-smoke

# Packaging and deployment (stage 7). `make repro-check` loads the selected model twice and checks
# identical predictions on 50 rows. `make benchmark` times 100 single calls against one batch call
# on the running API (`make api` or `make api-up` first). `make images` builds the optimized and
# the naive API image and prints their sizes. `make k8s-validate` checks deploy/k8s offline.
repro-check:
	airbnb-ops repro-check

benchmark:
	airbnb-ops benchmark-api

images:
	scripts/compare_images.sh

k8s-validate:
	scripts/validate_k8s.sh

compose-check:
	AIRFLOW_ADMIN_PASSWORD=$${AIRFLOW_ADMIN_PASSWORD:-placeholder} docker compose config -q

# The exported model is a bundle: model.joblib, export.json, predict.py and a MANIFEST.json with the
# sha256 of every file. `make verify-bundle` checks it; `make seal-bundle` adds the manifest to an
# export made before manifests existed. The API refuses a sealed bundle that fails verification.
verify-bundle:
	airbnb-ops verify-bundle

seal-bundle:
	airbnb-ops seal-bundle

# Kubernetes on a local kind cluster (stage 8). `make kind-demo` builds the image, creates the
# cluster, deploys the manifests and records evidence in reports/k8s_evidence/ (needs docker, kind,
# kubectl and an exported model: `make export-model`, or `make demo-model` for a synthetic one).
# `make kind-down` deletes the cluster.
demo-model:
	python scripts/make_demo_model.py

kind-demo:
	scripts/kind_demo.sh

kind-down:
	kind delete cluster --name $${KIND_CLUSTER:-airbnb-demo}

run:
	airbnb-ops run
