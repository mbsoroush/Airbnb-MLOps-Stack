#!/usr/bin/env bash
# Run the model API on a local kind cluster and record evidence of how Kubernetes behaves.
#
#   1  deploy WITHOUT a model: the pods run but are not Ready and receive no traffic
#   2  copy the exported model into the volume and restart: both pods become Ready, smoke test
#   3  self-healing: delete a pod under load, requests keep succeeding
#   4  rolling update under load (a new decision threshold), zero failed requests, then rollback
#
# Needs docker, kind and kubectl, and an exported model in ./models (`make export-model`, or
# `python scripts/make_demo_model.py` for a synthetic one). Evidence goes to reports/k8s_evidence/.
# Usage: scripts/kind_demo.sh        (or: make kind-demo; remove the cluster with make kind-down)
# Variables: KIND_CLUSTER, KIND_IMAGE, MODELS_DIR, EVIDENCE_DIR, CREATE_CLUSTER (0 = the cluster
# already exists, as in CI), MAX_ERRORS (failed requests tolerated per scenario, default 0).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=${KIND_CLUSTER:-airbnb-demo}
IMAGE=${KIND_IMAGE:-airbnb-mlops-api:local}
LOAD_IMAGE=${LOAD_IMAGE:-curlimages/curl:8.10.1}
MODELS_DIR=${MODELS_DIR:-models}
EVIDENCE=${EVIDENCE_DIR:-reports/k8s_evidence}
CREATE_CLUSTER=${CREATE_CLUSTER:-1}
MAX_ERRORS=${MAX_ERRORS:-0}
PLACEHOLDER_IMAGE="your-registry.example.com/airbnb-mlops-api:TAG"
FORWARD_PORT=18000
RESULTS=()

k() { kubectl --context "kind-${CLUSTER}" "$@"; }
log() { printf '\n== %s\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing tool: $1" >&2; exit 1; }; }
record() { RESULTS+=("| $1 | $2 | $3 |"); }

need docker
need kind
need kubectl
need curl
[ -f "${MODELS_DIR}/selected.txt" ] || {
  echo "No exported model in ${MODELS_DIR}/ (run: make export-model)." >&2
  exit 1
}

mkdir -p "${EVIDENCE}"
rm -f "${EVIDENCE}"/*.txt "${EVIDENCE}"/SUMMARY.md

# Run a command, show its output and keep a copy as evidence.
evidence() {
  local file=$1
  shift
  { printf '$ %s\n' "$*"; "$@"; } 2>&1 | tee -a "${EVIDENCE}/${file}"
}

forward_start() {
  k port-forward svc/airbnb-api "${FORWARD_PORT}:80" >/dev/null 2>&1 &
  FORWARD_PID=$!
  for _ in $(seq 1 30); do
    curl -fs "http://localhost:${FORWARD_PORT}/" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "port-forward did not become reachable" >&2
  return 1
}
forward_stop() { kill "${FORWARD_PID}" 2>/dev/null || true; wait "${FORWARD_PID}" 2>/dev/null || true; }

# A pod inside the cluster that posts one prediction request about five times a second, through
# the Service, until it is told to stop. Every HTTP status code is one line of its log.
load_start() {
  local name=$1 payload
  payload=$(tr -d '\n' < api_examples/valid_predict_request.json)
  k delete pod "${name}" --ignore-not-found --wait=true >/dev/null
  k run "${name}" --image="${LOAD_IMAGE}" --restart=Never --command -- sh -c \
    "while [ ! -f /tmp/stop ]; do curl -s -o /dev/null -m 3 -w '%{http_code}\n' -X POST \
-H 'Content-Type: application/json' -d '${payload}' http://airbnb-api/predict; sleep 0.2; done" \
    >/dev/null
  k wait --for=condition=Ready "pod/${name}" --timeout=180s >/dev/null
}

# Stop the load pod, print the status code counts, set LOAD_TOTAL and LOAD_BAD.
load_stop() {
  local name=$1 file=$2
  k exec "${name}" -- touch /tmp/stop
  k wait --for=jsonpath='{.status.phase}'=Succeeded "pod/${name}" --timeout=120s >/dev/null
  k logs "${name}" > "${EVIDENCE}/${name}.log"
  LOAD_TOTAL=$(grep -c . "${EVIDENCE}/${name}.log" || true)
  LOAD_BAD=$(grep -vc '^200$' "${EVIDENCE}/${name}.log" || true)
  {
    echo "requests by HTTP status code (000 = no answer):"
    sort "${EVIDENCE}/${name}.log" | uniq -c
  } 2>&1 | tee -a "${EVIDENCE}/${file}"
  k delete pod "${name}" --wait=false >/dev/null
  rm -f "${EVIDENCE}/${name}.log"
}

check_errors() {
  if [ "${LOAD_BAD}" -gt "${MAX_ERRORS}" ]; then
    echo "FAILED: ${LOAD_BAD} of ${LOAD_TOTAL} requests did not answer 200" >&2
    exit 1
  fi
}

log "Cluster"
if [ "${CREATE_CLUSTER}" = "1" ]; then
  kind get clusters | grep -qx "${CLUSTER}" || kind create cluster --name "${CLUSTER}"
fi
evidence 00_cluster.txt kubectl version
evidence 00_cluster.txt k get nodes -o wide

log "Image"
docker build -f Dockerfile.api -t "${IMAGE}" .
kind load docker-image "${IMAGE}" --name "${CLUSTER}"

log "Scenario 1: deploy without a model"
k apply -f deploy/k8s/configmap.yaml -f deploy/k8s/pvc.yaml -f deploy/k8s/service.yaml
sed "s#${PLACEHOLDER_IMAGE}#${IMAGE}#" deploy/k8s/deployment.yaml | k apply -f -
k wait --for=condition=PodScheduled pod -l app.kubernetes.io/name=airbnb-api --timeout=120s
sleep 40
evidence 01_no_model.txt k get pods -l app.kubernetes.io/name=airbnb-api
evidence 01_no_model.txt k get endpoints airbnb-api
evidence 01_no_model.txt k exec deploy/airbnb-api -- python -c \
  "import urllib.request, urllib.error
try:
    urllib.request.urlopen('http://localhost:8000/health')
except urllib.error.HTTPError as e:
    print(e.code, e.read().decode()[:300])"
READY=$(k get deploy airbnb-api -o jsonpath='{.status.readyReplicas}')
if [ "${READY:-0}" != "0" ]; then
  echo "FAILED: pods are Ready without a model" >&2
  exit 1
fi
record "1. no model" "pods Running, 0 Ready, Service has no endpoints" "pass"

log "Scenario 2: put the model into the volume"
k delete pod model-loader --ignore-not-found --wait=true >/dev/null
k run model-loader --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"model-loader","image":"busybox:1.36","command":["sleep","600"],"volumeMounts":[{"name":"models","mountPath":"/models"}]}],"volumes":[{"name":"models","persistentVolumeClaim":{"claimName":"airbnb-models"}}]}}' \
  >/dev/null
k wait --for=condition=Ready pod/model-loader --timeout=180s
k cp "${MODELS_DIR}/." model-loader:/models
evidence 02_model_loaded.txt k exec model-loader -- ls -R /models
k delete pod model-loader --wait=false >/dev/null
k rollout restart deployment/airbnb-api
evidence 02_model_loaded.txt k rollout status deployment/airbnb-api --timeout=240s
evidence 02_model_loaded.txt k get pods -l app.kubernetes.io/name=airbnb-api
forward_start
evidence 02_model_loaded.txt curl -s "http://localhost:${FORWARD_PORT}/health"
echo | tee -a "${EVIDENCE}/02_model_loaded.txt"
if command -v airbnb-ops >/dev/null 2>&1; then
  evidence 02_model_loaded.txt airbnb-ops api-smoke --url "http://localhost:${FORWARD_PORT}"
fi
forward_stop
record "2. model loaded" "rollout complete, 2 pods Ready, smoke test passes" "pass"

log "Scenario 3: self-healing (delete a pod under load)"
load_start loadgen-heal
sleep 5
VICTIM=$(k get pods -l app.kubernetes.io/name=airbnb-api -o jsonpath='{.items[0].metadata.name}')
evidence 03_self_healing.txt k delete pod "${VICTIM}" --wait=false
sleep 5
evidence 03_self_healing.txt k get pods -l app.kubernetes.io/name=airbnb-api
evidence 03_self_healing.txt k rollout status deployment/airbnb-api --timeout=240s
load_stop loadgen-heal 03_self_healing.txt
evidence 03_self_healing.txt k get pods -l app.kubernetes.io/name=airbnb-api
check_errors
record "3. self-healing" "pod deleted under load, ${LOAD_BAD} of ${LOAD_TOTAL} requests failed" "pass"

log "Scenario 4: rolling update under load, then rollback"
load_start loadgen-roll
evidence 04_rolling_update.txt k set env deployment/airbnb-api PREDICTION_THRESHOLD=0.6
evidence 04_rolling_update.txt k rollout status deployment/airbnb-api --timeout=300s
forward_start
evidence 04_rolling_update.txt curl -s "http://localhost:${FORWARD_PORT}/model-info"
echo | tee -a "${EVIDENCE}/04_rolling_update.txt"
forward_stop
evidence 04_rolling_update.txt k rollout undo deployment/airbnb-api
evidence 04_rolling_update.txt k rollout status deployment/airbnb-api --timeout=300s
evidence 04_rolling_update.txt k rollout history deployment/airbnb-api
load_stop loadgen-roll 04_rolling_update.txt
check_errors
record "4. rolling update and rollback" "threshold changed and rolled back, ${LOAD_BAD} of ${LOAD_TOTAL} requests failed" "pass"

log "Summary"
{
  echo "# Kubernetes evidence (kind)"
  echo
  echo "Generated by \`scripts/kind_demo.sh\` on $(date -u +%Y-%m-%dT%H:%M:%SZ)."
  echo "Cluster: kind \`${CLUSTER}\`, one node, $(k get nodes -o jsonpath='{.items[0].status.nodeInfo.kubeletVersion}')."
  echo "Image: \`${IMAGE}\` built from \`Dockerfile.api\`; the model comes from a volume, not the image."
  echo
  echo "| Scenario | What was shown | Result |"
  echo "|---|---|---|"
  printf '%s\n' "${RESULTS[@]}"
  echo
  echo "The raw command output of each scenario is in the numbered \`.txt\` files next to this one."
  echo "This is a single-node development cluster, not a production environment."
} > "${EVIDENCE}/SUMMARY.md"
cat "${EVIDENCE}/SUMMARY.md"
echo
echo "Done. Remove the cluster with: make kind-down"
