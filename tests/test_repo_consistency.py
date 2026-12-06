"""Guards for decisions that live in several files, so they cannot drift apart."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_make_and_dvc_build_v2_with_the_same_command():
    make = re.search(r"^\tairbnb-ops build-features --version v2.*$", _read("Makefile"), re.M)
    dvc = re.search(r"cmd: (airbnb-ops build-features --version v2.*)$", _read("dvc.yaml"), re.M)
    assert make and dvc
    assert make.group(0).strip() == dvc.group(1).strip() == "airbnb-ops build-features --version v2"
    assert "--cutoff" not in _read("Makefile") and "--cutoff" not in _read("dvc.yaml")


def test_only_committed_reports_are_uncached_dvc_outputs():
    text = _read("dvc.yaml")
    uncached = re.findall(r"- (\S+):\n\s+cache: false", text)
    assert uncached and all(path.startswith("reports/") for path in uncached)
    for name in ("metadata.json", "validation_report.json", "pii_audit"):
        assert name in text
    assert not re.search(r"(metadata\.json|validation_report\.json|pii_audit_v\d\.csv):\n\s+cache",
                         text)


def test_readme_status_table_lists_seven_numbered_stages():
    rows = re.findall(r"^\| (\d)\. ([^|]+?) \|", _read("README.md"), re.M)
    assert [(n, name) for n, name in rows] == [
        ("1", "Ingestion"), ("2", "Analytics and BI"), ("3", "Orchestration"),
        ("4", "Feature dataset"), ("5", "Experiment tracking"), ("6", "Model serving"),
        ("7", "Packaging and deployment"),
    ]


def test_no_course_wording_in_visible_files():
    pattern = re.compile(r"\b(HW\s?\d+\w*|exercise)\b", re.IGNORECASE)
    files = [ROOT / n for n in ("README.md", "Makefile", "docker-compose.yml", ".env.example",
                                "dvc.yaml", "Dockerfile", "Dockerfile.mlflow", "Dockerfile.api",
                                "pyproject.toml")]
    files += sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "src").rglob("*.sql"))
    files += sorted((ROOT / "reports").glob("*.md")) + sorted((ROOT / "dags").glob("*.py"))
    offenders = [f.name for f in files if pattern.search(f.read_text(encoding="utf-8"))]
    assert not offenders, offenders
    assert not (ROOT / "reports" / "hw01_a_run_report.md").exists()


def test_mlflow_versions_match_and_the_port_avoids_airplay():
    pin = re.search(r'"mlflow==([\d.]+)"', _read("pyproject.toml")).group(1)
    assert re.search(rf"ARG MLFLOW_VERSION={re.escape(pin)}", _read("Dockerfile.mlflow"))
    compose = _read("docker-compose.yml")
    assert f"MLFLOW_VERSION:-{pin}" in compose
    assert "${MLFLOW_HOST_PORT:-5001}:5000" in compose
    assert "--serve-artifacts" in compose and "mlflow-artifacts:/" in compose
    assert "MLFLOW_HOST_PORT" in _read(".env.example")


def test_sqlalchemy_is_pinned_below_2_1_for_mlflow_in_the_image_and_the_extra():
    dockerfile = _read("Dockerfile.mlflow")
    assert '"sqlalchemy>=2.0,<2.1"' in dockerfile
    assert '"sqlalchemy>=2.0,<2.1"' in _read("pyproject.toml")


def test_serve_and_ml_extras_pin_the_same_scikit_learn_and_pandas_range():
    text = _read("pyproject.toml")
    ml = re.search(r"^ml = \[(.*?)^\]", text, re.S | re.M).group(1)
    serve = re.search(r"^serve = \[(.*?)^\]", text, re.S | re.M).group(1)
    for pattern in (r'"scikit-learn==[\d.]+"', r'"pandas>=[\d.]+,<\d+"'):
        assert re.search(pattern, ml).group(0) == re.search(pattern, serve).group(0)
    assert "fastapi" in serve and "mlflow" not in serve


def test_the_api_image_runs_as_a_non_root_user_with_a_health_check():
    dockerfile = _read("Dockerfile.api")
    assert re.search(r"^USER \w+", dockerfile, re.M) and "USER root" not in dockerfile
    assert "HEALTHCHECK" in dockerfile and "ARG EXTRAS=serve" in dockerfile
    assert "--host\", \"0.0.0.0" in dockerfile and "EXPOSE 8000" in dockerfile
    assert "COPY models" not in dockerfile


def test_the_api_service_mounts_the_export_read_only_and_models_stay_out_of_images():
    compose = _read("docker-compose.yml")
    assert "dockerfile: Dockerfile.api" in compose
    assert "${API_HOST_PORT:-8000}:8000" in compose
    assert "./models:/models:ro" in compose
    assert "EXTRAS: ${API_EXTRAS:-serve}" in compose
    ignored = _read(".dockerignore").splitlines()
    assert "models" in ignored and "mlruns" in ignored


def test_makefile_has_the_serving_targets_and_ci_has_an_api_job():
    make = _read("Makefile")
    for target in ("export-model:", "api:", "api-up:", "api-smoke:", "api-build:"):
        assert re.search(rf"^{re.escape(target)}", make, re.M), target
    ci = _read(".github/workflows/ci.yml")
    assert re.search(r"^  api:", ci, re.M) and "docker build -f Dockerfile.api" in ci


def test_the_six_swagger_screenshots_are_listed_with_the_expected_names():
    text = _read("screenshots/api/README.md")
    for name in ("01_docs_all_endpoints", "02_predict_schema", "03_predict_success",
                 "04_predict_validation_error", "05_batch_predict_success", "06_model_info"):
        assert f"{name}.png" in text


def test_generated_and_local_ml_files_are_ignored_by_git():
    ignore = _read(".gitignore").splitlines()
    for entry in ("mlruns/", "mlartifacts/", "models/", "outputs/", "*.joblib", "*.pkl",
                  "host_groups*"):
        assert entry in ignore


def test_the_ml_extra_pins_scikit_learn_and_mlflow():
    text = _read("pyproject.toml")
    assert re.search(r'"scikit-learn==[\d.]+"', text) and re.search(r'"mlflow==[\d.]+"', text)
    assert "ml = [" in text
