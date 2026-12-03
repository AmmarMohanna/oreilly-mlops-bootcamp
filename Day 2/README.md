# Day 2: Applied MLOps

Day 2 contains four independent demos. Use a separate Python 3.11 Conda
environment whose name exactly matches the lesson folder.

## Prerequisites

- Conda
- Docker Desktop
- Kubernetes enabled in Docker Desktop
- `kubectl`

Confirm the local services before starting:

```bash
docker info
kubectl cluster-info
```

## One-time environment setup

From the repository root, run `conda env list`. For each missing environment, run its create command.
Run the matching install command for each lesson.

```bash
conda create -n lesson-2-kubernetes-basics python=3.11 -y
conda run -n lesson-2-kubernetes-basics \
  python -m pip install -r "Day 2/lesson-2-kubernetes-basics/age_detection/requirements.txt"

conda create -n lesson-5-kubernetes-hpa python=3.11 -y
conda run -n lesson-5-kubernetes-hpa \
  python -m pip install -r "Day 2/lesson-5-kubernetes-hpa/age_detection/requirements.txt"

conda create -n lesson-7-ab-testing python=3.11 -y
conda run -n lesson-7-ab-testing \
  python -m pip install -r "Day 2/lesson-7-ab-testing/requirements.txt"

conda create -n lesson-10-mlops-practices python=3.11 -y
conda run -n lesson-10-mlops-practices \
  python -m pip install -r "Day 2/lesson-10-mlops-practices/requirements.txt"
```

## Demo guides

1. [Kubernetes basics](lesson-2-kubernetes-basics/README.md)
2. [Kubernetes horizontal pod autoscaling](lesson-5-kubernetes-hpa/README.md)
3. [A/B testing](lesson-7-ab-testing/README.md)
4. [End-to-end MLOps practices](lesson-10-mlops-practices/README.md)

The two age-detection lessons intentionally reuse the `age-detect` Kubernetes
resource names and NodePort `30600`. Clean up one lesson before starting the
other.

For the HPA lab, check CPU metrics before starting the load. [Metrics setup](lesson-5-kubernetes-hpa/README.md#confirm-metrics-are-available)

To use the Day 2 Postman requests, set the Postman working directory to the repository root.
The age request reads the sample photo from `Day 1/lesson-4-docker/images/`.

## Local verification, 3 December 2026

| Lesson | Result |
|---|---|
| Kubernetes basics | Both photos returned the expected age ranges. All 120 concurrent predictions matched across the host, Docker, and Kubernetes. |
| Autoscaling | CPU usage reached 186% of the pod's CPU request against a 50% target. The deployment grew from one ready pod to four and returned to one after load stopped. |
| A/B testing | The simulator sent 100 held-out records. Model A classified 49 of its 50 records correctly. Model B classified 47 of its 50 correctly. |
| MLOps practices | Holdout accuracy was 84.33% across 14,637 rows. All four tests passed. Prometheus and Grafana showed request count, exception count, and mean prediction time. |

All three Day 2 Postman requests passed with Newman.
