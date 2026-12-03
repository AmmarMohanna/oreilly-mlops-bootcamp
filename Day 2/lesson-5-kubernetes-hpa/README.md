# Lesson 5: Kubernetes Horizontal Pod Autoscaling

This demo deploys the age-detection API with CPU requests and limits, then uses
Kubernetes HPA to scale it under load.

## Set up the lesson environment

From the repository root:

```bash
conda activate lesson-5-kubernetes-hpa
cd "Day 2/lesson-5-kubernetes-hpa"
python -m pip install -r age_detection/requirements.txt
python -m pip check
```

## Build and deploy

```bash
docker build -t age-detect:latest ./age_detection
kubectl apply -f k8s-deployment.yml
kubectl rollout status deployment/age-detect --timeout=120s
curl http://localhost:30600/health
```

For Minikube, run `minikube image load age-detect:latest` before applying the
manifest.

## Confirm metrics are available

```bash
kubectl top nodes
kubectl top pods
```

If both commands show CPU usage, continue to the HPA.

If the Metrics API is missing on Docker Desktop with Kubernetes 1.34, install
Metrics Server from the lesson directory. The patch uses the node hostname and
its public certificate chain to verify the kubelet connection.

```bash
kubectl --context docker-desktop apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.1/components.yaml
kubectl --context docker-desktop -n kube-system patch deployment metrics-server \
  --type=strategic --patch-file metrics-server-docker-desktop.yaml
kubectl --context docker-desktop -n kube-system rollout status deployment/metrics-server --timeout=10m
kubectl top nodes
```

For other Kubernetes versions, check the [Metrics Server compatibility table](https://github.com/kubernetes-sigs/metrics-server#compatibility-matrix).
On Minikube, enable the metrics add-on if metrics are missing.

```bash
minikube addons enable metrics-server
```

## Apply and observe the HPA

```bash
kubectl apply -f hpa.yml
kubectl get hpa
kubectl describe hpa age-detect-hpa
```

Start a continuous synthetic-inference load:

```bash
kubectl run loadgen --restart=Never --image=busybox:1.36 -- \
  /bin/sh -c 'while true; do
    wget -q -O- http://age-detect:5000/stress >/dev/null
    sleep 0.02
  done'
```

Watch scaling in separate terminals:

```bash
kubectl get hpa -w
```

```bash
kubectl get pods -w
```

Wait for the number of ready replicas to increase. Then stop the load.

```bash
kubectl delete pod loadgen
kubectl get hpa -w
```

The default scale-down window is five minutes. When the HPA returns to one replica, press `Ctrl+C` to stop watching.

## Clean up

```bash
kubectl delete pod loadgen --ignore-not-found
kubectl delete -f hpa.yml
kubectl delete -f k8s-deployment.yml
```
