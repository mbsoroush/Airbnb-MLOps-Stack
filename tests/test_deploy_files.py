"""Static checks of the packaging and deployment files (images, scripts, manifests, docs)."""
import os
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
K8S = ROOT / "deploy" / "k8s"


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _manifests() -> dict[str, dict]:
    return {str(p.relative_to(K8S)): _load(p) for p in sorted(K8S.rglob("*.yaml"))}


def _container(deployment: dict) -> dict:
    return deployment["spec"]["template"]["spec"]["containers"][0]


def test_the_optimized_image_is_multi_stage_slim_and_non_root():
    dockerfile = _text("Dockerfile.api")
    assert len(re.findall(r"^FROM ", dockerfile, re.M)) == 2
    assert "COPY --from=builder /opt/venv /opt/venv" in dockerfile
    assert dockerfile.count("python:3.11-slim") == 2
    assert re.search(r"^USER api", dockerfile, re.M) and "HEALTHCHECK" in dockerfile
    assert "EXPOSE 8000" in dockerfile and "ENV MODEL_URI=/models" in dockerfile


def test_the_naive_image_is_deliberately_naive_but_never_bakes_in_secrets_or_the_model():
    naive = _text("Dockerfile.api.naive")
    assert re.search(r"^FROM python:3\.11$", naive, re.M)  # the full image, not slim
    assert "COPY . ." in naive and "-e " in naive and "dev" in naive
    assert "USER" not in naive and "HEALTHCHECK" not in naive
    assert "DELIBERATELY NAIVE" in naive
    ignored = _text("Dockerfile.api.naive.dockerignore").splitlines()
    for entry in (".env", "models", ".git", ".venv", "data"):
        assert entry in ignored
    assert "models" in _text(".dockerignore").splitlines()


def test_neither_image_copies_the_model_in():
    for name in ("Dockerfile.api", "Dockerfile.api.naive"):
        assert not re.search(r"^COPY\s+(--\S+\s+)?models", _text(name), re.M), name


@pytest.mark.parametrize("script", ["compare_images.sh", "validate_k8s.sh", "kind_demo.sh"])
def test_scripts_are_strict_and_executable(script):
    path = ROOT / "scripts" / script
    assert os.access(path, os.X_OK)
    assert "set -euo pipefail" in path.read_text(encoding="utf-8")


def test_the_image_script_builds_both_images_and_prints_sizes():
    script = _text("scripts/compare_images.sh")
    assert "-f Dockerfile.api -t airbnb-api:optimized" in script
    assert "-f Dockerfile.api.naive -t airbnb-api:naive" in script
    assert "docker images airbnb-api" in script


def test_the_deployment_has_two_replicas_and_a_readiness_probe_with_an_initial_delay():
    deployment = _manifests()["deployment.yaml"]
    assert deployment["kind"] == "Deployment" and deployment["spec"]["replicas"] == 2
    container = _container(deployment)
    readiness, liveness = container["readinessProbe"], container["livenessProbe"]
    assert readiness["httpGet"]["path"] == "/health"
    assert readiness["initialDelaySeconds"] >= 15 and readiness["failureThreshold"] >= 3
    assert liveness["httpGet"]["path"] == "/"  # liveness must not depend on the model
    assert liveness["initialDelaySeconds"] > readiness["initialDelaySeconds"]


def test_the_deployment_is_non_root_limited_and_uses_a_placeholder_image():
    deployment = _manifests()["deployment.yaml"]
    spec = deployment["spec"]["template"]["spec"]
    assert spec["securityContext"]["runAsNonRoot"] is True
    container = _container(deployment)
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert {"requests", "limits"} <= set(container["resources"])
    image = container["image"]
    assert "example.com" in image and image.endswith(":TAG")  # a placeholder, never :latest
    assert container["ports"][0] == {"name": "http", "containerPort": 8000}


def test_the_model_comes_from_a_read_only_volume_and_matches_the_image_and_compose():
    deployment = _manifests()["deployment.yaml"]
    container = _container(deployment)
    mount = container["volumeMounts"][0]
    assert mount["mountPath"] == "/models" and mount["readOnly"] is True
    volume = deployment["spec"]["template"]["spec"]["volumes"][0]
    assert volume["persistentVolumeClaim"]["claimName"] == _manifests()["pvc.yaml"][
        "metadata"]["name"]
    assert _manifests()["configmap.yaml"]["data"]["MODEL_URI"] == "/models"
    assert "ENV MODEL_URI=/models" in _text("Dockerfile.api")
    assert "./models:/models:ro" in _text("docker-compose.yml")


def test_the_service_is_cluster_ip_and_selects_the_deployment_pods():
    manifests = _manifests()
    service, deployment = manifests["service.yaml"], manifests["deployment.yaml"]
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == deployment["spec"]["selector"]["matchLabels"]
    assert deployment["spec"]["template"]["metadata"]["labels"].items() >= service["spec"][
        "selector"].items()
    port_names = {p["name"] for p in _container(deployment)["ports"]}
    assert service["spec"]["ports"][0]["targetPort"] in port_names


def test_the_only_secret_is_an_example_with_placeholders():
    manifests = _manifests()
    secrets = {name: m for name, m in manifests.items() if m["kind"] == "Secret"}
    assert list(secrets) == ["examples/secret.example.yaml"]
    secret = secrets["examples/secret.example.yaml"]
    assert "data" not in secret  # no base64 blob that could hide a real value
    for key, value in secret["stringData"].items():
        assert value == "REPLACE_ME" or "example.com" in value, key
    assert "deploy/k8s/secret.yaml" in _text(".gitignore").splitlines()
    assert "*.zip" in _text(".gitignore").splitlines()


def test_no_manifest_contains_a_credential_looking_value():
    pattern = re.compile(r"(password|secret|token|api[_-]?key)\s*[:=]\s*(.+)", re.I)
    for path in sorted(K8S.rglob("*")):
        if path.suffix in {".yaml", ".md"}:
            for line in path.read_text(encoding="utf-8").splitlines():
                match = None if line.lstrip().startswith("#") else pattern.search(line)
                if match:
                    value = match.group(2).strip().strip("\"'")
                    assert value == "REPLACE_ME" or len(value) < 6, (path.name, line)


def test_every_manifest_is_a_namespaced_workload_object_with_labels():
    for name, manifest in _manifests().items():
        assert manifest["apiVersion"] and manifest["kind"], name
        assert manifest["metadata"]["labels"]["app.kubernetes.io/name"] == "airbnb-api", name


def test_compose_keeps_the_api_running_and_matches_the_image():
    compose = _load(ROOT / "docker-compose.yml")["services"]["api"]
    assert compose["restart"] == "unless-stopped"
    assert compose["build"]["dockerfile"] == "Dockerfile.api"
    assert compose["ports"][0].endswith(":8000")


def test_the_four_concept_questions_are_answered_and_the_benchmark_is_explained():
    concepts = _text("docs/deployment-concepts.md")
    for heading in ("## 1. Why run more than one replica?", "## 2. Why does the readiness probe",
                    "## 3. Why use a Secret", "## 4. ClusterIP or LoadBalancer?"):
        assert heading in concepts, heading
    packaging = _text("docs/packaging-and-benchmark.md")
    assert "## Measured results" in packaging
    for needle in ("make benchmark", "make images", "make repro-check", "fixed cost",
                   "Dockerfile.api.naive", "Neither image contains the model", "startup"):
        assert needle in packaging, needle


def test_makefile_ci_and_screenshots_cover_stage_7():
    make = _text("Makefile")
    for target in ("repro-check:", "benchmark:", "images:", "k8s-validate:", "compose-check:"):
        assert re.search(rf"^{re.escape(target)}", make, re.M), target
    ci = _text(".github/workflows/ci.yml")
    assert re.search(r"^  deploy:", ci, re.M) and "kubeconform" in ci
    assert "docker compose config -q" in ci and "docker build -f Dockerfile.api" in ci
    shots = _text("screenshots/deploy/README.md")
    for name in ("01_health", "02_predict", "03_batch", "04_docs", "05_docker_images"):
        assert f"{name}.png" in shots


def test_the_pods_pause_before_shutdown_so_a_rolling_update_drops_no_requests():
    deployment = _manifests()["deployment.yaml"]
    container = _container(deployment)
    assert container["lifecycle"]["preStop"]["exec"]["command"][0] == "sleep"
    grace = deployment["spec"]["template"]["spec"]["terminationGracePeriodSeconds"]
    assert grace >= 15
    strategy = deployment["spec"]["strategy"]["rollingUpdate"]
    assert strategy["maxUnavailable"] == 0 and strategy["maxSurge"] >= 1


def test_the_kind_demo_covers_the_four_scenarios_with_the_repo_manifests():
    script = _text("scripts/kind_demo.sh")
    assert "set -euo pipefail" in script
    scenarios = ("Scenario 1: deploy without a model", "Scenario 2:",
                 "Scenario 3: self-healing", "Scenario 4: rolling update")
    for scenario in scenarios:
        assert scenario in script, scenario
    for manifest in ("configmap.yaml", "pvc.yaml", "service.yaml", "deployment.yaml"):
        assert f"deploy/k8s/{manifest}" in script, manifest
    assert "rollout undo" in script and "kind load docker-image" in script
    assert "MAX_ERRORS" in script and "reports/k8s_evidence" in script
    assert not re.search(r"(password|token|kubeconfig)", script, re.I)


def test_the_demo_model_script_and_make_targets_exist():
    assert "write_export" in _text("scripts/make_demo_model.py")
    make = _text("Makefile")
    for target in ("demo-model:", "kind-demo:", "kind-down:"):
        assert re.search(rf"^{re.escape(target)}", make, re.M), target


def test_ci_runs_the_kind_scenarios_on_a_cluster_it_creates():
    ci = _text(".github/workflows/ci.yml")
    assert re.search(r"^  kind:", ci, re.M)
    assert "helm/kind-action" in ci and "CREATE_CLUSTER=0 scripts/kind_demo.sh" in ci
    assert "scripts/make_demo_model.py" in ci


def test_the_bundle_is_documented_and_has_make_targets():
    docs = _text("docs/model-bundle.md")
    needles = ("MANIFEST.json", "predict.py", "verify-bundle", "seal-bundle", "not a signature")
    for needle in needles:
        assert needle in docs, needle
    make = _text("Makefile")
    for target in ("verify-bundle:", "seal-bundle:"):
        assert re.search(rf"^{re.escape(target)}", make, re.M), target
    assert "test_ml_serving_bundle" in _text(".github/workflows/ci.yml")


def test_pods_are_annotated_for_metrics_and_the_endpoint_is_documented():
    deployment = _manifests()["deployment.yaml"]
    annotations = deployment["spec"]["template"]["metadata"]["annotations"]
    assert annotations["prometheus.io/path"] == "/metrics"
    assert annotations["prometheus.io/port"] == "8000"
    docs = _text("docs/monitoring.md")
    for needle in ("/metrics", "airbnb_api_requests_total", "Not included", "feature values"):
        assert needle in docs, needle
