"""A loaded model plus what we know about it, and the offline export format (pure)."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

EXPORT_FORMAT = 1
MODEL_FILE = "model.joblib"
INFO_FILE = "export.json"
POINTER_FILE = "selected.txt"
MANIFEST_FILE = "MANIFEST.json"
PREDICT_FILE = "predict.py"
MANIFEST_FORMAT = 1
BUNDLE_FILES = (MODEL_FILE, INFO_FILE, PREDICT_FILE)
LIBRARIES = ("scikit-learn", "pandas", "numpy", "joblib", "scipy")


class ExportError(RuntimeError):
    """An exported model is missing, incomplete or does not match its recorded hash."""


@dataclass
class ModelBundle:
    pipeline: Any
    source: str  # "mlflow" or "export"
    model_uri: str
    run_id: str | None = None
    run_name: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)
    input_columns: list[str] = field(default_factory=list)
    excluded_constant_columns: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_export(bundle: ModelBundle, root: Path, tracking_uri: str = "") -> Path:
    """Write `<root>/<run_id>/model.joblib` + `export.json` and point `<root>/selected.txt` at it.

    The folder can be mounted read-only into the API container, which then needs no MLflow.
    """
    import joblib

    if not bundle.run_id:
        raise ExportError("only a model with a run id can be exported")
    target = Path(root) / bundle.run_id
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.pipeline, target / MODEL_FILE)
    info = {
        "format_version": EXPORT_FORMAT,
        "run_id": bundle.run_id,
        "run_name": bundle.run_name,
        "model_sha256": sha256_file(target / MODEL_FILE),
        "source_tracking_uri": tracking_uri,
        "tags": bundle.tags,
        "params": bundle.params,
        "metrics": bundle.metrics,
        "input_columns": bundle.input_columns,
        "excluded_constant_columns": bundle.excluded_constant_columns,
    }
    (target / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    seal_export(target)
    (Path(root) / POINTER_FILE).write_text(bundle.run_id + "\n", encoding="utf-8")
    return target


def environment() -> dict[str, str]:
    """The Python and library versions the model was exported with (pickles are version-bound)."""
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _bundle_id(files: list[dict[str, Any]]) -> str:
    """One hash for the whole bundle: change any file and it changes."""
    lines = "\n".join(f"{f['name']}:{f['sha256']}" for f in sorted(files, key=lambda f: f["name"]))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def seal_export(folder: Path) -> Path:
    """Write predict.py and MANIFEST.json (sha256 and size of every file) into an export folder.

    Safe to repeat, and works on an older export that has only model.joblib and export.json.
    """
    folder = Path(folder)
    for name in (MODEL_FILE, INFO_FILE):
        if not (folder / name).exists():
            raise ExportError(f"cannot seal {folder}: {name} is missing")
    template = Path(__file__).with_name("bundle_predict.py")
    (folder / PREDICT_FILE).write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    files = [
        {"name": name, "bytes": (folder / name).stat().st_size,
         "sha256": sha256_file(folder / name)}
        for name in BUNDLE_FILES
    ]
    info = json.loads((folder / INFO_FILE).read_text(encoding="utf-8"))
    manifest = {
        "format_version": MANIFEST_FORMAT,
        "run_id": info.get("run_id"),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment(),
        "bundle_sha256": _bundle_id(files),
        "files": files,
    }
    path = folder / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def verify_export(folder: Path) -> list[str]:
    """Problems found in a sealed export folder (an empty list means it is intact)."""
    folder = Path(folder)
    path = folder / MANIFEST_FILE
    if not path.exists():
        return [f"{MANIFEST_FILE} is missing (run `airbnb-ops seal-bundle`)"]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        listed = {f["name"]: f for f in manifest["files"]}
    except (ValueError, KeyError, TypeError):
        return [f"{MANIFEST_FILE} is not a valid manifest"]
    problems = []
    for name, entry in listed.items():
        file = folder / name
        if not file.exists():
            problems.append(f"{name} is missing")
        elif file.stat().st_size != entry.get("bytes"):
            problems.append(f"{name} has a different size than the manifest")
        elif sha256_file(file) != entry.get("sha256"):
            problems.append(f"{name} does not match its recorded sha256")
    allowed = set(listed) | {MANIFEST_FILE}
    for file in sorted(folder.iterdir()):
        if file.name not in allowed and file.name != "__pycache__":
            problems.append(f"{file.name} is not listed in the manifest")
    if not problems and manifest.get("bundle_sha256") != _bundle_id(list(listed.values())):
        problems.append("bundle_sha256 does not match the listed files")
    return problems


def resolve_export_dir(path: Path) -> Path:
    """Accept an export folder or an export root that has a selected.txt pointer."""
    path = Path(path)
    if (path / MODEL_FILE).exists():
        return path
    pointer = path / POINTER_FILE
    if pointer.exists():
        run_id = pointer.read_text(encoding="utf-8").strip()
        if run_id and (path / run_id / MODEL_FILE).exists():
            return path / run_id
        raise ExportError(f"{pointer} points at {run_id!r}, which has no {MODEL_FILE}")
    raise ExportError(
        f"no exported model in {path}: expected {MODEL_FILE} or {POINTER_FILE}. "
        "Create one with `airbnb-ops export-model`."
    )


def load_export(path: Path) -> ModelBundle:
    """Load an exported model after checking its sha256 (pickle files are only loaded if they
    match the hash recorded at export time; only load exports you created yourself)."""
    import joblib

    folder = resolve_export_dir(path)
    info_path = folder / INFO_FILE
    if not info_path.exists():
        raise ExportError(f"{info_path} is missing")
    if (folder / MANIFEST_FILE).exists():
        problems = verify_export(folder)
        if problems:
            raise ExportError(f"{folder} failed verification: " + "; ".join(problems))
    info = json.loads(info_path.read_text(encoding="utf-8"))
    actual = sha256_file(folder / MODEL_FILE)
    if actual != info.get("model_sha256"):
        raise ExportError(
            f"{MODEL_FILE} in {folder} does not match the hash recorded at export time"
        )
    return ModelBundle(
        pipeline=joblib.load(folder / MODEL_FILE),
        source="export",
        model_uri=str(folder),
        run_id=info.get("run_id"),
        run_name=info.get("run_name"),
        metrics=info.get("metrics", {}),
        params=info.get("params", {}),
        tags=info.get("tags", {}),
        input_columns=info.get("input_columns", []),
        excluded_constant_columns=info.get("excluded_constant_columns", []),
    )
