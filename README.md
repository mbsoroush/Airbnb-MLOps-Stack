# Airbnb MLOps Stack

[![ci](https://github.com/mbsoroush/Airbnb-MLOps-Stack/actions/workflows/ci.yml/badge.svg)](https://github.com/mbsoroush/Airbnb-MLOps-Stack/actions/workflows/ci.yml)

A small, production-minded MLOps stack from raw data to a deployed model API, built around
public Airbnb data: reproducible ingestion, PII handling, validated analytics, SQL performance
tuning, a dashboard defined as code, scheduled orchestration with Airflow, a versioned
feature dataset, tracked model experiments, a validated FastAPI service, a hash-pinned model
bundle, and its container and Kubernetes packaging (run on a local kind cluster).

Not affiliated with Airbnb. The data comes from Inside Airbnb (see the attribution below).

## Status

| Stage | Scope | State |
|---|---|---|
| 1. Ingestion | CLI, PII handling, cleaning, Postgres loader, tests, CI, Docker | done |
| 2. Analytics and BI | baseline query, `EXPLAIN ANALYZE`, materialized view, indexes, benchmark; Metabase dashboard provisioned from code | done |
| 3. Orchestration | Airflow DAG: refresh, validate, branch, report | done |
| 4. Feature dataset | extended ingest, versioned feature datasets v1/v2, validation, PII audit | done |
| 5. Experiment tracking | MLflow runs, leakage and baseline controls, final-model selection, grouped comparisons | done |
| 6. Model serving | FastAPI service: validated input, leakage fields rejected, offline model export, Docker | done |
| 7. Packaging and deployment | multi-stage image against a naive one, reproducibility check, batch benchmark, compose, Kubernetes manifests run on a kind cluster with evidence, hash-pinned model bundle, Prometheus metrics | done |

## Architecture

```mermaid
flowchart LR
    A[Inside Airbnb files<br/>listings, calendar, reviews] --> B[clean + PII pseudonymization]
    B --> C[(Postgres: core schema)]
    C --> D[(analytics.mv_airbnb_neighbourhood_summary)]
    D --> E[Metabase dashboard<br/>read-only role]
    F[Airflow DAG, daily] -->|refresh concurrently| D
    F -->|validate| D
    F --> G[run report<br/>success or failure]
    C --> I[data/features<br/>versioned feature dataset, DVC<br/>validation + PII audit]
    I --> J[MLflow runs<br/>leaky, dummy, logistic, forest<br/>grouped comparisons]
    J --> K[selected clean model<br/>tagged selected_for_serving]
    K --> X[export-model<br/>models/run_id + sha256]
    X --> L[FastAPI service<br/>/predict, /predict/batch<br/>/health, Swagger]
    L --> M[multi-stage Docker image<br/>no model baked in]
    M --> N[Kubernetes manifests<br/>2 replicas, probes, ClusterIP]
    H[CI: lint, tests, DAG run,<br/>image build, manifest checks] -.-> B
```

## Quickstart

```bash
make install            # editable install with db, dev, features and ml extras
make test               # unit tests (database tests are skipped)

make db-up              # Postgres 16 via docker compose
# place Munich files in data/raw/munich/ (see the README there), then:
make ingest

make features           # data/features/listing_availability_features_v1.* plus metadata, validation, PII audit
make features-v2        # comparison dataset with a later cutoff

make mlflow-up          # local MLflow server on http://localhost:5001 (dev setup, no auth)
make experiments        # train and log every run on v1, select the final model, write the report
make compare-runs       # the run comparison table from mlflow.search_runs

make export-model       # write the selected model to ./models (served without MLflow)
make api                # run the API locally, Swagger at http://127.0.0.1:8000/docs
make api-smoke          # send the example requests in api_examples/ to the running API
make api-up             # run the API in Docker on port 8000
make repro-check        # the selected model predicts 50 rows identically after two loads
make benchmark          # 100 single calls against one batch call, on the running API
make images             # build the optimized and the naive API image, print their sizes
make k8s-validate       # validate deploy/k8s offline
make verify-bundle      # check the exported model against its MANIFEST.json
make kind-demo          # run the manifests on a local kind cluster, evidence in reports/k8s_evidence/

make test-db            # full tests incl. database ones (separate airbnb_test database)
make perf               # EXPLAIN ANALYZE + benchmark -> reports/sql_performance.md

make view               # (re)build the materialized view the dashboard reads
cp .env.example .env    # then set AIRBNB_READER_PASSWORD and METABASE_ADMIN_PASSWORD
make bi-up              # Metabase on http://localhost:3000 (first start takes a minute or two)
make bi-setup           # read-only DB role + Metabase admin, connection and dashboard
```

Tiny demo pipeline on the bundled CSVs (no database needed):

```bash
airbnb-ops run          # writes data/processed/... and reports/pipeline_run_report.md
```

## SQL performance

`make perf` measures three ways of producing the neighbourhood summary on the Munich snapshot
and writes `reports/sql_performance.md`, `reports/baseline_explain_analyze.txt` (the plan) and
compares them. `reports/explain_notes.md` explains what the plan shows.

- **Naive join** of listings, calendar and reviews: slow, and also wrong. Joining tables of
  different grain repeats rows, so `AVG(price)` is weighted by review counts.
- **Baseline**: CTEs aggregate to listing grain first. Correct, but it re-reads millions of
  calendar rows to produce 25 result rows.
- **Materialized view** `analytics.mv_airbnb_neighbourhood_summary` with a unique index (for
  `REFRESH ... CONCURRENTLY`) and a `num_listings` index. Dashboards only read this.

A test asserts the view returns exactly the same numbers as the baseline.

## Dashboard (Metabase)

![Metabase dashboard](screenshots/metabase_dashboard.png)

The dashboard is defined as data in `src/airbnb_ops/metabase/dashboard.py` and provisioned
through Metabase's REST API by `airbnb-ops metabase-setup` (run by `make bi-setup`):

- **Cards:** listings, average/median price, review activity and availability by
  neighbourhood, a top-10 table, and a data-freshness tile. Every card is a SQL query on
  `analytics.mv_airbnb_neighbourhood_summary`, so opening the dashboard never runs a big join.
- **Idempotent:** objects are found by name and updated in place. Edit the file, run
  `make bi-setup` again, and Metabase converges to what is in code.
- **Least privilege:** Metabase connects as `metabase_reader`, a role that can read only the
  `analytics` schema (`airbnb-ops create-reader`). Default privileges keep that access when
  the view is rebuilt. It cannot read `core` or create anything.
- **Secrets** come from `.env` (gitignored): `METABASE_ADMIN_PASSWORD`,
  `AIRBNB_READER_PASSWORD`. Nothing secret is committed.
- `airbnb-ops metabase-setup --dry-run` prints the full dashboard definition without calling
  Metabase. The image is pinned in `docker-compose.yml` (override with `METABASE_VERSION`).

**Data-quality note:** some listings have extreme prices (two private rooms above 68,000 per
night), so neighbourhood averages can be badly skewed. The price card shows the median next to
the average for that reason. About a third of Munich listings have no price at all.

**Manual fallback:** Metabase's API changes between versions. If automated setup ever fails,
add the database in the Metabase UI with the reader credentials and create each question as
a native query using the SQL from `--dry-run`.

The Metabase app database is a local H2 file in a Docker volume, which is fine for development;
production should use Postgres for it.

## Orchestration (Airflow)

DAG `airbnb_neighbourhood_summary` (`dags/`) runs daily at 03:00 UTC:

```
read_config -> refresh_summary -> validate_summary -> choose_report_path -> write_success_report
                                                                         \-> write_failure_report
```

<p align="center">
  <a href="screenshots/airflow_dag_run.png"><img src="screenshots/airflow_dag_run.png" width="720" alt="A successful run of the DAG in Airflow: every task that ran is green, and the failure branch was skipped"></a><br>
  <sub>A successful run of the DAG in Airflow: every task that ran is green, and the failure branch was skipped</sub>
</p>

- **Thin DAG, tested logic.** All behaviour lives in `src/airbnb_ops/pipeline.py`, which needs
  only a tiny `SqlRunner` protocol. Airflow supplies a `PostgresHook` adapter; tests use a fake
  runner or a real Postgres. The module imports neither pandas nor SQLAlchemy.
- **Refresh** uses `REFRESH MATERIALIZED VIEW CONCURRENTLY` (readers are never blocked), creates
  the view if missing, and rebuilds it with the `rebuild` run parameter after the SQL changes.
- **Validation** (`sql/03_validate_summary.sql`): *error* checks fail the run (empty view, null
  neighbourhoods, negative prices, availability outside 0..1, view not reconciling with `core`);
  *warn* checks are reported only (price outliers above a threshold, share of listings with no
  price).
- **Branching:** a markdown report is written to `reports/airflow_runs/` either way. On failure
  the report is written first and then the task raises, so the run is red in the UI *and*
  leaves evidence.
- **Config, no secrets in code:** Connection `airbnb_warehouse` (env `AIRFLOW_CONN_*`) and
  Variables `airbnb_reports_dir`, `airbnb_price_outlier_threshold`, `airbnb_max_null_price_share`.
- **Settings:** `catchup=False`, `max_active_runs=1`, retries on data tasks, none on the report.

```bash
make db-up && make ingest && make view     # data and view must exist
# set AIRFLOW_ADMIN_PASSWORD in .env, then:
make af-up                                  # http://localhost:8080, user: admin
make af-trigger                             # unpause + trigger; see reports/airflow_runs/
```

**Dev-only caveat:** the container runs `airflow standalone` (SQLite metadata DB, one process,
SimpleAuthManager with a plaintext password file). Production would use the official multi-service
deployment, a Postgres metadata DB, and a real auth manager. The Airflow version is pinned
(`AIRFLOW_VERSION`, default 3.4.0); CI installs it with the official constraints file and runs the
DAG end to end on the small fixture city.

## Feature dataset

`airbnb-ops build-features` turns the `core` tables into one clean, versioned table: one row per
listing at one cutoff date, 26 model-input columns and a binary label. It is the input for the
experiment tracking and serving parts.

```
core tables --SQL aggregation--> pure assembly --> validation --> data/features/ + reports/
```

- **Aggregated in SQL, never in pandas.** Reviews and calendar rows are summed up by numbered
  SQL files (`sql/11` to `sql/14`); only one row per listing reaches Python. Dates are bound
  parameters, not formatted into the SQL.
- **Windows.** Features use the 90 days up to and including the cutoff (and the last 30 of
  them); the label uses the 30 days strictly after it. Reviews are filtered with
  `review_date <= cutoff`.
- **Label.** `high_demand_proxy = 1` when `future_available_rate_30d <= 0.30`. A day is
  unavailable when it is booked **or blocked by the host**, so this is a low-availability
  proxy, not confirmed booking demand.
- **Output files** in `data/features/` (version `v1` shown): `listing_availability_features_v1.csv`
  and `.parquet`, `_metadata.json` (cutoff and how it was chosen, windows, the column contract,
  forbidden fields, row counts, file hashes, limitations), `_validation_report.json` and
  `pii_audit_v1.csv`. A readable summary goes to `reports/features_v1.md`.
- **A version is immutable.** Rebuilding gives identical bytes; if the content would differ the
  command refuses unless you pass `--overwrite` (or choose a new `--version`).

**Cutoffs.** `v1` uses the earliest valid cutoff (calendar start + 90 days), derived from the
data, not typed in. `v2` uses a configured cutoff, 2027-02-22, chosen only because its label
window avoids Christmas and New Year; it was never chosen by model score. `v1` and `v2` contain
the same listings, so they are not independent evidence for each other.

**Missing values** (each rule is counted in the metadata and the report): `bathrooms` is parsed
from `bathrooms_text`; missing room/property type becomes `unknown`; a missing
`instant_bookable` or `host_is_superhost` becomes `False` (a modeling choice, not a fact); rows
without `accommodates`, `minimum_nights` or `maximum_nights` are dropped; listings without a
full history or label window are dropped. Price, bedrooms, beds and bathrooms stay missing for
the model pipeline to impute.

**Privacy.** `host_key` and `reviewer_key` are only used inside SQL to count a host's listings
and distinct reviewers; they are never returned. Review comments are read at ingest only to
store their length (`comment_len`); the text is discarded and never reaches the warehouse. The
PII audit table lists what happens to every sensitive column, and validation fails if a
forbidden column appears in the feature table.

**Limitations (read before trusting a score).**
- Inside Airbnb's calendar is a forward-looking snapshot. The history window and the label
  window both describe the future as seen on one day, so this is **not a true temporal split**;
  that would need several snapshots.
- Reviews end on the snapshot date, before any valid cutoff, so the review features are the
  same for every cutoff, and `days_since_last_review` differs between cutoffs only by a constant.
- Because `available_rate_last_30d` and the label come from the same calendar, a model can score
  well on this data without proving that it would predict real bookings.

**Source inspection.** Every build starts with a connection check and inspects the source
tables (`sql/15`, `sql/16`): row counts, null counts, the tables and columns of `core`, and
whether calendar prices exist. The result is stored in the metadata and shown in the report.
The Munich calendar has no `price` or `adjusted_price` column, so no calendar price features are
built; `listing_price` comes from `core.listing`.

**Unusable columns.** Columns that are constant or more than 95% missing are dropped when they
are not part of the column contract. Contract columns are never dropped, because the serving
API fixes them; a constant or almost empty contract column is kept and triggers a warning in
the build output and the validation report. Today the table has only contract columns, so the
rule is a safety net: it matters when a new feature is added.

**Ingest changes.** `sql/04_core_ml_columns.sql` adds the extra columns (bedrooms, beds,
bathrooms text, maximum nights, instant bookable, superhost, comment length) with
`ADD COLUMN IF NOT EXISTS`, so existing databases are upgraded in place. The new columns are
optional in the input files: a file without them (such as the small test fixtures) still loads,
with NULL. After re-ingesting Munich, run `make view` to refresh the dashboard view.

**DVC.** `dvc.yaml` has `build_features_v1` and `build_features_v2` stages. DVC cannot track
Postgres state, so the stages depend on the raw files and the code and assume the database was
loaded from those files by `make ingest`.

**Tests.** The builder is tested without a database by a fake reader backed by an independent
pandas implementation (`tests/features_reference.py`). With Postgres (`make test-db`) the real
SQL is compared against that reference on the `mini_city_ml` fixture, which has a 140 day
calendar and one listing for every rule above (see `tests/fixtures/make_mini_city_ml.py`).

## Experiment tracking (stage 5)

`airbnb-ops experiments` trains every run on the feature dataset, logs it to MLflow, picks the
final clean model and writes `reports/experiments_v1.md` (comparison table, selected run,
written explanation). `airbnb-ops compare-runs` prints the table straight from
`mlflow.search_runs`.

```
data/features (verified by sha256) --> split --> run helper --> MLflow --> selection --> report
```

**The runs** (one shared run helper, the same five metrics everywhere: accuracy, precision,
recall, f1, roc_auc with `zero_division=0`):

| Run | Purpose |
|---|---|
| `v0_leaky_logistic_regression` | given `future_available_rate_30d` on purpose; looks suspiciously perfect and is rejected |
| `v1_dummy_baseline` | `DummyClassifier(most_frequent)`: what a useless model scores |
| `v2` / `v3` logistic regression | plain and `class_weight=balanced` |
| `v4_threshold_0.30 / 0.40 / 0.60` | the balanced model at other decision thresholds (0.50 is v3) |
| `v5` / `v5b` random forest | moderately deep and regularised forests |
| `v6_host_grouped_*`, `v6_neighbourhood_grouped_*`, `v6_cross_version_v2_*` | extra comparisons for the selected configuration (not candidates) |

<p align="center">
  <a href="screenshots/mlflow_runs.png"><img src="screenshots/mlflow_runs.png" width="720" alt="The experiment in MLflow: the leaky run scores about 1.0, the dummy 0.5, and one clean run is tagged selected_for_serving"></a><br>
  <sub>The experiment in MLflow: the leaky run scores about 1.0, the dummy 0.5, and one clean run is tagged selected_for_serving</sub>
</p>

**One Pipeline, one transformation.** The logged model is a single sklearn Pipeline:
normalize types, then a ColumnTransformer, then the model. Numeric columns get median
imputation with a missing-value indicator and scaling; heavy-tailed columns (price, review
counts, night limits) get `log1p` first, which is what keeps a price of about 80,000 per night
and a third of prices missing from distorting the model. Booleans are cast to 0/1, categoricals
are one-hot encoded with rare categories grouped. The treatment is part of the dataset's
feature contract (`preprocessing_contract` in the metadata), so serving applies the identical
transformation.

**Split and selection.** A stratified 80/20 split (`random_state=42`). Runs are compared by
5-fold cross-validated metrics on the training part (`cv_*`); the test part is scored once per
run (the bare metrics, the conventional comparison) and is never used to choose. The
rule: among clean standard runs that beat the dummy by 0.05 cross-validated ROC AUC, take
the highest cross-validated ROC AUC (within 0.001 counts as a tie; ties, such as the same model
at different thresholds, go to the higher cross-validated F1). ROC AUC comes first because the
positive class is the majority: a dummy that always predicts it already scores an F1 of about
0.73, so F1 alone cannot show skill. The winner is tagged
`selected_for_serving=true` and `production_candidate=true`; a later run moves the tag.

**`instant_bookable`.** The Munich file has no values for it, so after the fill rule it is
constant False. A constant column carries no information, so the model excludes it. It stays
in the request contract. The exclusion is data-driven: if another city's data varies, the
column is used.

**Grouped comparisons.** A random split can flatter a model that memorises hosts. The
host-grouped run holds out whole hosts; group labels come from a separate read-only query
(`sql/20_host_groups.sql`, `host_key` never leaves SQL), stay in memory, and are never logged,
written to a file or committed. Only the resulting metrics are logged. Without database access
this comparison is skipped with a message. The neighbourhood-grouped run uses the feature
table. Evaluating on `v2` is a robustness check only: `v1` and `v2` contain the same listings.

**Every run records** the dataset version, file name and sha256, cutoff, git commit (`unknown`
outside a checkout, plus a dirty flag), scikit-learn, pandas, Python and MLflow versions and the
random seed, as tags and params. Artifacts per run: `confusion_matrix.png`,
`classification_report.json`, `feature_columns.json`, `dataset_metadata_snapshot.json` and the
model.

**How to read the scores.** About 57% of listings are positive, so a trivial model already gets
a high accuracy and F1: compare ROC AUC and the dummy. The label and the strongest feature
(`available_rate_last_30d`) come from the same forward-looking calendar snapshot, so a good
score does not prove that the model predicts real bookings, and none of the splits here is a
true temporal split. `days_since_last_review` is kept because the contract is fixed; the report
shows how much it carries on its own.

**MLflow server (development setup).** `make mlflow-up` builds and starts `Dockerfile.mlflow`
(MLflow 2.20.3, the same version as the `ml` extra, with SQLAlchemy kept below 2.1 because
MLflow 2.20.3 imports a class that SQLAlchemy 2.1 removed): SQLite backend in a volume, artifacts served
through the server (`--serve-artifacts`), no authentication, port 5001 (macOS uses 5000 for
AirPlay). This is for development, not production: use a real database, an artifact store and
authentication there. To use another server (for example a remote one) set `MLFLOW_TRACKING_URI`
and, if needed, `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` in the shell or `.env`.
`make experiments-dry` runs everything with an in-memory tracker, without a server.

**Tests.** The training logic is tested with an in-memory tracker on synthetic data that has
the real column contract (`tests/ml_synthetic.py`); only `mlflow_tracker.py` imports MLflow, and a
separate test uses a file-based MLflow store. CI runs them in their own `ml` job.

## Model serving (stage 6)

A FastAPI service in front of the model selected in stage 5. Swagger is at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /` | pointers to the docs and the other endpoints |
| `GET /health` | **200** when the model is loaded, **503** with the reason when it is not |
| `GET /model-info` | the served run, its dataset version and hash, the decision threshold and where it came from, metrics, and the scikit-learn version it was trained with against the one serving it |
| `POST /predict` | one listing: `prediction`, `prediction_label`, `probability`, `threshold` |
| `POST /predict-batch` | 1 to 100 listings in `records`; results keep the request order |
| `POST /predict/batch` | an alias of `/predict-batch` |

<p align="center">
  <a href="screenshots/deploy/04_docs.png"><img src="screenshots/deploy/04_docs.png" width="720" alt="Swagger UI of the serving API: the five endpoints and the /predict/batch alias"></a><br>
  <sub>Swagger UI of the serving API: the five endpoints and the /predict/batch alias</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="screenshots/api/03_predict_success.png"><img src="screenshots/api/03_predict_success.png" width="400" alt="POST /predict: prediction, label, probability and threshold"></a><br>
      <sub>POST /predict: prediction, label, probability and threshold</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="screenshots/api/05_batch_predict_success.png"><img src="screenshots/api/05_batch_predict_success.png" width="400" alt="POST /predict-batch: two listings, in request order"></a><br>
      <sub>POST /predict-batch: two listings, in request order</sub>
    </td>
  </tr>
</table>

**Input contract.** `ListingFeatures` is written by hand (so Swagger and the errors stay
readable) and has exactly the 26 model-input columns of the dataset contract. A test compares it
with the metadata of a built dataset (same fields, same order, same nullability), so the API and
the dataset cannot drift apart. Fields are required; those the data can lack (`listing_price`,
`bedrooms`, review statistics and so on) may be `null`, and the model pipeline imputes them.
Types are strict: `"2"` is not accepted for a number, and `1` is not accepted for a boolean.

<p align="center">
  <a href="screenshots/api/02_predict_schema.png"><img src="screenshots/api/02_predict_schema.png" width="720" alt="The request schema: the 26 contract fields, all required, with nullable ones marked"></a><br>
  <sub>The request schema: the 26 contract fields, all required, with nullable ones marked</sub>
</p>

**Leakage is refused.** `extra="forbid"`: audit and label-window fields (`listing_id`,
`cutoff_date`, `dataset_version`, `future_*`, `high_demand_proxy`) and the pseudonymised keys
are rejected, as is anything unknown. A 422 names them in `forbidden_fields`, `unknown_fields`,
`missing_fields` and `invalid_fields` (with the batch record index) and never echoes the values
that were sent.

<p align="center">
  <a href="screenshots/api/04_predict_validation_error.png"><img src="screenshots/api/04_predict_validation_error.png" width="720" alt="A leakage field is refused with a 422 that names it (forbidden_fields)"></a><br>
  <sub>A leakage field is refused with a 422 that names it (forbidden_fields)</sub>
</p>

**Where the model comes from.** The service never crashes at start: it tries `MODEL_URI` (a path,
or a `runs:/` or `models:/` URI), then `MLFLOW_RUN_ID`, then the clean run tagged
`selected_for_serving`, then the exported model in `./models`; if all fail it stays up and
`/health` and `/predict` answer 503 with each reason. The decision threshold is the selected run's
own `threshold` parameter; `PREDICTION_THRESHOLD` overrides it. The positive class is found
through `classes_`, and the request is turned into a DataFrame in exactly the training column
order, so the pipeline casts and imputes it exactly as in training.

<p align="center">
  <a href="screenshots/api/06_model_info.png"><img src="screenshots/api/06_model_info.png" width="720" alt="GET /model-info: the served run, its dataset hash, the threshold and the metrics"></a><br>
  <sub>GET /model-info: the served run, its dataset hash, the threshold and the metrics</sub>
</p>

**Offline export.** `make export-model` writes the selected model to `models/<run_id>/`
(`model.joblib` plus `export.json` with its sha256 and run metadata) and a `selected.txt`
pointer; `models/` is git-ignored. The API checks the sha256 before loading, and the Docker image
mounts the folder read-only, so it needs no MLflow server. Pickled models are version-sensitive:
the `serve` and `ml` extras pin the same scikit-learn, the run records its version, and
`/model-info` reports a mismatch. Only load exports you created yourself.

**Docker.** `Dockerfile.api` (non-root user, health check, port 8000) and the `api` compose
service. After code changes rebuild with `docker compose build api`. To load from MLflow instead
build with `API_EXTRAS=serve,ml` and set `API_MODEL_URI=` empty.

**Tests.** The API is tested with a fake model that has `predict_proba` and `classes_` and
FastAPI's `TestClient` (no MLflow, no database): the five request files in `api_examples/`, a
missing model (503), batch limits, strict types, null handling, every forbidden field by name,
threshold override and a model that fails (500). A separate test exports and serves a real
trained pipeline. CI runs them in an `api` job that also builds the image and checks that the
container starts without a model and reports it.

**Selected run.** `v5_random_forest`, run id `72d067b78ad94d3096276f59f37e5e95` on the author's
tracking server; `make experiments` creates your own, and `make export-model` serves whichever run
is tagged `selected_for_serving`. The six Swagger screenshots are listed in
`screenshots/api/README.md`.

**What the predictions mean.** The target is a low-availability proxy (booked or blocked by the
host), and the strongest input comes from the same forward-looking calendar as the label, so a
probability from this API is not a forecast of real bookings. See the limitations above.

## Packaging and deployment (stage 7)

The serving image is built in two stages (`Dockerfile.api`): a builder creates the virtual
environment with the pinned serving dependencies, and the runtime stage receives only that
environment, runs as a non-root user and has a health check. `Dockerfile.api.naive` is the
deliberate counter-example (full Python image, the whole repository copied in, development and
training dependencies, root user), and `make images` builds both and prints their sizes. Neither image
contains the model: it is loaded at startup from a mounted export (`MODEL_URI=/models`) or from MLflow,
so a new model never needs a new image.

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="screenshots/deploy/05_docker_images.png"><img src="screenshots/deploy/05_docker_images.png" width="400" alt="Multi-stage image (787 MB) against the naive one (3.26 GB)"></a><br>
      <sub>Multi-stage image (787 MB) against the naive one (3.26 GB)</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="screenshots/deploy/01_health.png"><img src="screenshots/deploy/01_health.png" width="400" alt="The container reports a loaded model: GET /health returns 200"></a><br>
      <sub>The container reports a loaded model: GET /health returns 200</sub>
    </td>
  </tr>
</table>

- **Reproducibility.** `make repro-check` loads the selected model twice, predicts a fixed sample of
  50 held-out rows with each load, and requires identical output; it reports the match rate and the
  accuracy on that sample (a sanity check, not an evaluation) in `reports/reproducibility_check.md`.
- **Batching.** `POST /predict/batch` is an alias of `/predict-batch`. `make benchmark` times 100 single
  calls against one batch call and writes the table to `reports/api_benchmark.md`;
  `docs/packaging-and-benchmark.md` explains why the batch wins.
- **Measured** on the author's MacBook: the reproducibility check matched 100% of 50 rows with a
  probability difference of 0; 100 single calls took 1.57 s against 0.017 s for one batch call
  (about 91 times faster); the optimized image is 787 MB against 3,258 MB for the naive one.
- **Model bundle.** The exported model is a bundle: `model.joblib`, `export.json` (metrics, tags,
  input columns), a self-contained `predict.py` and a `MANIFEST.json` with the size and sha256 of every
  file, the Python and library versions, and one bundle hash. The API refuses a bundle that fails
  verification (a changed model file, metadata or an extra file); `make verify-bundle` checks it by hand
  and `make seal-bundle` adds a manifest to an older export. Tests cover tamper detection, determinism,
  parity between `predict.py` and the API path, and unusual input. See `docs/model-bundle.md`.
- **Metrics.** `GET /metrics` serves Prometheus-format request counts and latency by route, prediction
  counts by label, a histogram of predicted probabilities and a model-loaded gauge. Labels are only
  the method, the route template, the status and the predicted label, never feature values. No
  Prometheus or Grafana is installed here, and there are no alerts or drift checks; see
  `docs/monitoring.md`.
- **Compose.** `docker compose up` runs the API with the exported model mounted read-only and a
  restart policy; `make compose-check` validates the file.
- **Kubernetes.** `deploy/k8s/` has a Deployment (2 replicas, a readiness probe that waits for the
  model to load, a liveness probe, resource limits, non-root), a ClusterIP Service, a ConfigMap, a
  PersistentVolumeClaim for the exported model and a Secret example with placeholders only. The
  image name is a placeholder. The manifests are validated offline (`make k8s-validate`, and in CI
  with kubeconform). `docs/deployment-concepts.md` answers the design questions (replicas, the
  readiness delay, Secrets, ClusterIP against LoadBalancer).
- **Kubernetes on kind.** `make kind-demo` applies the manifests to a local kind cluster and records
  evidence in `reports/k8s_evidence/`: pods that stay out of service without a model, self-healing
  when a pod is deleted under load, and a rolling update and rollback with no failed requests. CI
  runs the same script (the `kind` job) with a small synthetic model. It is a single-node
  development cluster; see `docs/kubernetes-on-kind.md`.

## What is not covered

This is a complete, working stack, not a production system. Left out on purpose:

- **Real traffic and a real cluster.** The manifests run on a one-node kind cluster (CI and
  `make kind-demo`); nothing is deployed to a cloud or a shared cluster, and there is no
  autoscaling, disruption budget or Ingress with TLS.
- **Monitoring beyond the metrics endpoint.** `/metrics` exists, but no Prometheus, Grafana or
  alerts are installed, and there is no drift detection or quality monitoring against real
  outcomes.
- **Retraining and model promotion.** Models are trained by hand (`make experiments`) and chosen
  by a tag; there is no scheduled retraining and no registry promotion flow.
- **Automated deployment.** CI builds, tests and validates, and an image is published on version
  tags, but nothing deploys it.
- **API authentication.** The API is meant to sit inside a cluster behind a ClusterIP Service.
- **A true temporal evaluation.** The calendar is one forward-looking snapshot, so the label and
  the features describe the same period; scores say nothing about real bookings (see the
  limitations in the feature dataset section).

## Design decisions

- **PII never enters the warehouse.** Only needed columns are read (names and free text such
  as `comments` are never loaded). `host_id` and `reviewer_id` become salted SHA-256 keys.
- **Bulk loading uses `COPY`**, in chunks for the calendar table. A full Munich snapshot
  (about 2.7M calendar rows) loads in roughly 30 seconds.
- **Cleaning is pure functions**, so it is unit-tested without a database. Real quirks handled:
  prices stored as text (`"$1,250.00"`), about a third of prices missing, duplicate review ids.
- **Config comes from the environment**; no secrets in the repo. See `.env.example`.
- **`core` has primary keys only.** Performance work is a separate, measured step, and derived
  objects live in the `analytics` schema, never in `core`.
- **SQL lives in the package** (`src/airbnb_ops/sql/`) as the single source of truth for the
  CLI, tests and the Airflow DAG. A test rejects `SELECT *`.
- **Integration tests use their own database** (`airbnb_test`), so they cannot touch loaded data.
- **The Metabase client is standard-library only** with an injectable HTTP transport, so the
  provisioning flow is tested against an in-memory fake of the API, with no server needed.
- **Optional `.env` loading** never overrides real environment variables.

## Data and attribution

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Munich snapshot dated 23 September
2026. Test fixtures are a small anonymized slice of the Albany snapshot (16 September 2026).
Raw city files are not committed.

## Layout

```
src/airbnb_ops/   package (cli, pii, transform, validate, analytics, ingest/, features/, ml/, serving/, metabase/), deploy/k8s/ (manifests), docs/, scripts/
src/airbnb_ops/sql/  core schema, baseline query, materialized view
tests/            unit tests + fixtures (database tests need Postgres)
reports/          generated performance reports and plan notes
dags/             Airflow DAG (thin wrapper around airbnb_ops/pipeline.py)
notebooks/        thin walkthroughs that import from the package
```
## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
