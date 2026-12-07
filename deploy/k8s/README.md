# Kubernetes manifests (stage 7)

| File | What it is |
|---|---|
| `deployment.yaml` | the API, 2 replicas, readiness probe with an initial delay, liveness probe, resource limits, non-root |
| `service.yaml` | a ClusterIP Service in front of the pods (port 80 to the container's 8000) |
| `configmap.yaml` | non-secret settings (where the model is, the experiment name) |
| `pvc.yaml` | the volume that holds the exported model; the model is not in the image |
| `examples/secret.example.yaml` | a Secret with placeholders only; copy to `secret.yaml` (git-ignored) to use |

The image name in `deployment.yaml` is a placeholder (`your-registry.example.com/...:TAG`).

## Validate without a cluster

```
make k8s-validate
```

This runs kubeconform (a local binary or its Docker image), or `kubectl --dry-run=client` if that
is what you have. CI runs kubeconform on every push.

## Try it on a local cluster (kind, minikube or Docker Desktop Kubernetes)

1. Build the image and make it visible to the cluster, for example
   `docker build -f Dockerfile.api -t airbnb-mlops-api:local .` and
   `kind load docker-image airbnb-mlops-api:local`.
2. Create the volume: `kubectl apply -f deploy/k8s/pvc.yaml`.
3. Put the exported model into it (`make export-model` first): start a throwaway pod that mounts
   the claim, then `kubectl cp models/. <pod>:/models` and delete the pod.
4. Apply the rest: `kubectl apply -f deploy/k8s/` (this folder only; `examples/` is skipped), then
   `kubectl set image deployment/airbnb-api api=airbnb-mlops-api:local`.
5. Wait for both pods to become Ready, then `kubectl port-forward svc/airbnb-api 8000:80` and open
   http://localhost:8000/docs.

## Run the scenarios on kind

`make kind-demo` does all of the above on a local kind cluster and goes on to show what Kubernetes
does with this Deployment: pods that stay out of service without a model, self-healing when a pod
is deleted under load, and a rolling update (and rollback) with no failed requests. The command
output is kept in `reports/k8s_evidence/`. See `docs/kubernetes-on-kind.md`. A single-node kind
cluster is a development environment, not a production one.
