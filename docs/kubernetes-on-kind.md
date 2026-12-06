# Kubernetes on kind

`scripts/kind_demo.sh` (run it with `make kind-demo`) applies the manifests in `deploy/k8s/` to a
local [kind](https://kind.sigs.k8s.io/) cluster, so the claims in the manifests are tested against
a real Kubernetes API instead of only being schema-checked. The same script runs in CI (the `kind`
job) with a small synthetic model, so no real data is needed there.

## Prerequisites

Docker, `kind` and `kubectl` (`brew install kind kubectl`), and an exported model in `./models`
(`make export-model`, or `make demo-model` for a synthetic one). Run `make kind-demo`; remove the
cluster afterwards with `make kind-down`.

## What it shows

| # | Scenario | What to look for |
|---|---|---|
| 1 | Deploy without a model | The pods are `Running` but `0/1` Ready, the Service has no endpoints, and `/health` inside the pod answers 503 with the reason. The readiness probe keeps a pod that cannot predict out of service. |
| 2 | Copy the model into the volume, restart | A throwaway pod copies `./models` into the volume (the model is not in the image). After a restart both pods become Ready and the API smoke test passes through the Service. |
| 3 | Self-healing | While a load pod posts about five prediction requests a second, one API pod is deleted. The Deployment starts a replacement and every request still answers 200, because the other replica serves meanwhile. |
| 4 | Rolling update and rollback | `PREDICTION_THRESHOLD` is changed, which replaces the pods one at a time (`maxUnavailable: 0`, `maxSurge: 1`). `/model-info` then reports the new threshold, `rollout undo` restores the old one, and the load pod records no failed requests. |

The `preStop` pause (5 s) in the Deployment is what keeps scenario 3 and 4 clean: without it a pod
can close its socket while the Service is still routing requests to it. The script fails if more
than `MAX_ERRORS` (default 0) requests do not answer 200.

## Evidence

Each run rewrites `reports/k8s_evidence/`: `SUMMARY.md` (a table of scenarios and request counts) and
one text file per scenario with the exact commands and their output (pods, endpoints, rollout
history, status-code counts). These are plain files, so they can be diffed and reviewed.

## Limits

One node, no real traffic, no autoscaling, no disruption budget, no authentication on the API and a
local volume. It proves the manifests behave as designed on a real Kubernetes API; it does not make
this a production deployment.
