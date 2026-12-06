# Deployment concepts, answered for this project

The manifests are in `deploy/k8s/`. These answers explain the choices made there.

## 1. Why run more than one replica?

A replica is one running copy of the API pod. The Deployment asks for **2** because:

- **Availability.** If one pod crashes, is rescheduled or is being replaced during an update, the other
  keeps answering. With `maxUnavailable: 0` a rolling update starts a new pod first and removes an old
  one only when the new one is ready, so there is no gap.
- **Load sharing.** The Service spreads requests over the ready pods. The API is stateless (the
  model is loaded once per pod and never written to), so any pod can answer any request.

Replicas do not make one request faster, and each replica holds its own copy of the model in memory
(so memory use doubles). Batching, not replicas, is what makes many predictions cheaper
(`docs/packaging-and-benchmark.md`).

## 2. Why does the readiness probe wait before its first check?

At start-up the API loads the model (the pickle file is read and verified, libraries are imported).
That takes seconds, and until it is done `/health` answers **503**. A **readiness probe** tells
Kubernetes whether a pod may receive traffic; while it fails, the pod is kept out of the Service's
endpoints. `initialDelaySeconds: 30` skips the checks that are certain to fail, and `failureThreshold: 6`
with a 10-second period leaves another minute for a slow start before the pod is marked not ready.

The **liveness probe** is separate and checks `/` (which does not depend on the model) with a longer
delay. Liveness failures restart a pod, so it must never fail just because the model is still
loading; readiness failures only withhold traffic.

## 3. Why use a Secret and not a ConfigMap or the image?

Credentials (for example the login to an MLflow server) must stay out of the image, out of Git and out
of plain configuration. A **Secret** is the Kubernetes object for them: access to it can be limited
with RBAC, it is injected into the pod as environment variables or files, and it can be encrypted at
rest in the cluster. Be clear about its limits: its values are only base64-encoded by default, which
is not encryption, so a cluster needs access control and encryption at rest, and a production setup
usually adds an external secret manager.

This repository holds only `deploy/k8s/examples/secret.example.yaml` with `REPLACE_ME` placeholders.
The real `deploy/k8s/secret.yaml` is git-ignored, and a test checks that no manifest carries real
values. Non-secret settings (the model path, the experiment name) go in the ConfigMap.

## 4. ClusterIP or LoadBalancer?

- **ClusterIP** (the default and what `service.yaml` uses) gives the Service a virtual IP and a DNS
  name that work **inside the cluster only**. Other pods can call it, and you can reach it from your
  laptop with `kubectl port-forward`.
- **LoadBalancer** asks the cloud provider for an external load balancer with a public address.
  It exposes the service to the internet, usually costs money, and creates one load balancer per
  Service.

This API has no authentication, so it stays on ClusterIP. To publish it, put an Ingress (or a gateway)
in front, with TLS and authentication, and keep the Service itself internal.
