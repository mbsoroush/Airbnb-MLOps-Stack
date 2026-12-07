"""Self-contained prediction for this exported model: needs joblib and pandas, not airbnb_ops.

    from predict import load_bundle, predict
    model, info = load_bundle()
    predict(model, info, [record])

`load_bundle` first checks every file against MANIFEST.json. This file is copied into each model
export by `airbnb-ops export-model` / `seal-bundle`; edit the original in the repository, not the
copy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_THRESHOLD = 0.5


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(folder=HERE):
    """Raise ValueError if a file is missing or does not match MANIFEST.json."""
    folder = Path(folder)
    manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = folder / entry["name"]
        if not path.exists():
            raise ValueError(f"{entry['name']} is missing")
        if entry["name"] != "predict.py" and _sha256(path) != entry["sha256"]:
            raise ValueError(f"{entry['name']} does not match MANIFEST.json")
    return manifest


def load_bundle(folder=HERE):
    """Return (model, info) after verifying the files."""
    import joblib

    folder = Path(folder)
    verify(folder)
    info = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    return joblib.load(folder / "model.joblib"), info


def predict(model, info, records, threshold=None):
    """One dict per record: prediction (0 or 1), probability and the threshold used."""
    import pandas as pd

    columns = info["input_columns"]
    for record in records:
        wrong = sorted(set(record) ^ set(columns))
        if wrong:
            raise ValueError(f"record does not match the model's input columns: {wrong}")
    if threshold is None:
        threshold = float(info.get("params", {}).get("threshold", DEFAULT_THRESHOLD))
    frame = pd.DataFrame([dict(r) for r in records], columns=columns)
    classes = list(model.classes_)
    scores = model.predict_proba(frame)[:, classes.index(1)] if 1 in classes else [0.0] * len(frame)
    return [
        {
            "prediction": int(score >= threshold),
            "probability": round(float(score), 6),
            "threshold": float(threshold),
        }
        for score in scores
    ]
