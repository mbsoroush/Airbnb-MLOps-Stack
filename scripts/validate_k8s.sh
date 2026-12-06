#!/usr/bin/env bash
# Validate the Kubernetes manifests offline (no cluster needed).
# Prefers kubeconform (a local binary, or its Docker image), then kubectl's client-side check.
# Usage: scripts/validate_k8s.sh   (or: make k8s-validate)
set -euo pipefail
cd "$(dirname "$0")/.."
dir=deploy/k8s

if command -v kubeconform >/dev/null 2>&1; then
  kubeconform -strict -summary "$dir"
elif command -v docker >/dev/null 2>&1; then
  docker run --rm -v "$PWD/$dir:/k8s:ro" ghcr.io/yannh/kubeconform:latest -strict -summary /k8s
elif command -v kubectl >/dev/null 2>&1; then
  kubectl apply --dry-run=client --validate=false -f "$dir"
else
  echo "Install kubeconform, Docker or kubectl to validate the manifests." >&2
  exit 1
fi
