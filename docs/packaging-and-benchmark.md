# Packaging and benchmark (stage 7)

## What is checked, and how to run it

| Check | Command | Output |
|---|---|---|
| The model predicts the same rows identically after two independent loads | `make repro-check` | `reports/reproducibility_check.md` |
| 100 single calls against one batch call | `make benchmark` | `reports/api_benchmark.md` |
| Optimized against naive image sizes | `make images` | a size table on the screen |
| The Kubernetes manifests are valid (no cluster needed) | `make k8s-validate` | kubeconform summary |

## Reproducibility check

`airbnb-ops repro-check` loads the selected model twice, takes a fixed sample of 50 rows from the
held-out test part of the feature dataset, predicts them with both loads, and requires every
probability and decision to be exactly equal. It reports the match rate, the largest probability
difference, and the accuracy against the label on that sample. Fifty rows is too few for a reliable
accuracy, so that number is only a sanity check next to the majority-class baseline that the report
also prints; model quality is judged in `reports/experiments_v1.md`. The command exits non-zero if
the runs differ.

## Why one batch call is faster than many single calls

Every request has a fixed cost that does not depend on how many listings it carries:

- the HTTP request is parsed and the response is serialized to JSON,
- the body is validated by Pydantic (once per record, but the framework work is once per request),
- FastAPI schedules the request on a worker thread,
- a pandas DataFrame is built and the sklearn pipeline is entered: type normalisation, imputation,
  scaling, one-hot encoding, then the forest.

With 100 single calls this fixed cost is paid 100 times. A batch pays it once, and the pipeline works
on all 100 rows in one vectorised pass instead of 100 passes over one row. The work that really
scales with the number of listings (the tree traversals) is the same either way. The benchmark uses
one persistent connection, so the difference it shows is the API's per-request cost, not TCP set-up.
Run `make benchmark` and read the table in `reports/api_benchmark.md`.

## Optimized image against the naive one

| | `Dockerfile.api` (optimized) | `Dockerfile.api.naive` |
|---|---|---|
| Base | `python:3.11-slim` | full `python:3.11` |
| Build | multi-stage: only the finished virtual environment is copied to the runtime stage | one stage, build leftovers stay |
| Installed | serving dependencies only | serving, training (MLflow) and development dependencies |
| Source | installed into the environment, not copied | the whole repository copied in, editable install |
| User | non-root | root |
| Health check | yes | no |

`make images` builds both and prints the sizes. Neither image contains the model: it is loaded at
startup from a mounted folder (`MODEL_URI=/models`, the exported model) or from an MLflow server, so
a new model never needs a new image and the image holds no data. The naive build uses its own ignore
file (`Dockerfile.api.naive.dockerignore`) that still excludes the model, `.env` and the data.

## Measured results

Measured on the author's MacBook with Docker Desktop, serving the exported `v5_random_forest` model
from the optimized image. Run the commands in the first table to get your own numbers.

### Reproducibility (`make repro-check`)

Fifty held-out rows, predicted with two independent loads of the model: **match rate 100.0%**, largest
probability difference **0**, so the runs are identical. Accuracy on that sample is 78.0% against 50.0%
for always predicting the majority class (a sanity check only, because fifty rows are too few to
estimate quality).

### Single calls against one batch (`make benchmark`)

| Mode | Calls | Predictions | Total time (s) | Time per prediction (ms) |
| --- | --- | --- | --- | --- |
| 100 single calls | 100 | 100 | 1.567 | 15.67 |
| 1 batch call | 1 | 100 | 0.017 | 0.17 |

The batch is about **91 times faster**. Its 17 ms for 100 listings is roughly the cost of one single call
(15.7 ms), so almost all of the time in a single call is fixed cost per request, not work per listing.
Part of that fixed cost is probably the forest itself: the model was trained with `n_jobs=-1`, which starts
a thread pool on every call. Serving with `n_jobs=1` would likely cut single-call latency; that was not
measured here.

### Image sizes (`make images`)

| Image | Size (MB) |
| --- | --- |
| `airbnb-api:optimized` (multi-stage, slim, serving dependencies) | 787 |
| `airbnb-api:naive` (full image, everything copied, development and training dependencies) | 3258 |

The naive image is **4.1 times larger**. The optimized one is still large because pandas, SciPy and
scikit-learn dominate it; the package's core dependencies also bring database and command-line libraries
that the API does not import, and moving them into extras would shrink it further (not done).
