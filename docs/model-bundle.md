# The model bundle

A pickled model is not enough to trust. The exported model is a small **bundle** whose files are
listed and hashed, so the API (and you) can tell if anything changed after export.

```
models/
  selected.txt                 which run to serve
  <run_id>/
    model.joblib               the full scikit-learn Pipeline (preprocessing + model)
    export.json                metrics, params, tags, input columns, model sha256
    predict.py                 self-contained prediction, needs only joblib and pandas
    MANIFEST.json              size and sha256 of the three files, library versions, bundle hash
```

## Why

- **Integrity.** `load_export` verifies the manifest before it unpickles anything. A changed
  `model.joblib`, edited metadata (for example a different threshold) or an extra file makes the
  load fail, and `/health` reports why. Unpickling a modified file can run arbitrary code, so the
  check comes first. The manifest is not a signature: someone who can edit the folder can edit the
  manifest too. It protects against accidents and partial copies, not against a malicious owner of
  the volume.
- **Reproducibility.** The manifest records the Python, scikit-learn, pandas, numpy and joblib
  versions the model was exported with (a pickle is tied to its library versions).
- **Use without the repository.** `predict.py` loads the bundle (after verifying it) and scores
  records with no `airbnb_ops` import, and a test checks that it agrees with the API's own path.

## Commands

| Command | What it does |
|---|---|
| `make export-model` | export the selected run as a sealed bundle |
| `make verify-bundle` | recompute every hash and list problems; exit code 1 if there are any |
| `make seal-bundle` | add `predict.py` and a manifest to an export made before manifests existed |

Older exports (no manifest) still load, with the earlier model-hash check only.

## What the tests prove

Tampering with the model, the metadata, the manifest or the file list is detected; the same input
gives the same output across reloads; exporting the same model twice gives the same model hash;
`predict.py` and the API agree; and unusual but valid input (huge numbers, all optional fields
missing, unseen categories, empty or very long strings) gives a probability between 0 and 1
instead of an error. The API also rejects `Infinity` and `NaN` in numeric fields (previously
`Infinity` was accepted by fields with only a lower bound).
