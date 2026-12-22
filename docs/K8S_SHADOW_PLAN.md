# Local Kubernetes shadow experiment

## Feasibility gate, 2026-12-22

Docker 29.7.2 and kubectl v1.36.1 were available. Neither kind nor minikube
was on PATH. No software was installed and no cluster was contacted. All
measurements are pending. This is a design for a single feasibility run.

### Gate recheck after the ten-seed jobs (2026-12-22)

Both training queues finished before the recheck. Docker CLI 29.7.2
(a7dcaa6) and kubectl client v1.36.1 (Kustomize v5.8.1) responded.
PowerShell could not find either kind or minikube. The gate remains closed.
Docker daemon readiness, pod startup, HPA and metrics availability remain
unverified. Keep this descriptive demonstration outside the main claims.

### Two-session limit

1. In session one, verify no training or evaluation is running, confirm
   the Docker daemon and a disposable local cluster, then check metrics-server,
   fresh CPU samples via `kubectl top pods`, and a working HPA. If kind's
   local kubelet certificate prevents scraping, prefer a trusted certificate.
   Restrict any `--kubelet-insecure-tls` workaround to metrics-server on
   that disposable cluster and record the loss of certificate verification.
   Measure readiness times and single-replica throughput before replay.
2. In session two, finish policy parity, run the read-only replay if all
   gates pass, and document the observations or blockers. Stop at the end
   of this session even if replay is incomplete. Record missing data as
   pending and remove only resources created for this demonstration.

## Setup and calibration

Use an isolated disposable local cluster only. Check the context before
creating resources. Keep all traffic local. Record manifests in k8s/ for a
CPU-bound HTTP service, CPU requests, readiness probe and an HPA with a 50%
CPU target and 1 to 20 replicas. Verify the metrics provider serves fresh
CPU measurements. The observer has read-only access and cannot scale.

Measure pod creation to Ready time over several starts with the image cached.
Log each duration and use half the median as the control interval to approximate
the simulator's two-step delay. Record observed median, interval, HPA sync
period and metrics age. If metrics repeat, label them stale.

Benchmark a single replica to estimate sustainable throughput. Define 50
request units per interval as that capacity. Replay the existing Azure day-1
series at the calibrated rate, preserving relative changes. Record the
conversion, offered requests and completions. Leave the source trace unchanged.

## Policy inputs

Export PPO_rand_no_time seed 0 through the existing exporter. Require exact
action agreement on 2,000 observations with the CPU SB3 model before using
the NumPy policy. Keep inputs in training order and clip to [0, 1].

| Input | Mapping and limitation |
| --- | --- |
| CPU | Average pod CPU usage divided by each pod's requested CPU. A sampled utilisation ratio can lag instantaneous demand. |
| Queue | Divide in-flight requests by max_queue_len. This includes active work as well as waiting requests. |
| VM count | (ready replicas - 1) / 19. Readiness omits pods still starting. |
| Trend | For offered units per interval x, use 0.5 + 0.5 tanh((x - rolling mean) / max(1, base_rate)). Use the configured trend_window and 0.5 initially. Trace rates approximate simulator arrivals. |

Skip inference on missing inputs or zero ready pods. Log the gap. Compute
the recommendation by adding action minus one to ready replicas and clipping
to 1 through 20. Never send recommendations to the cluster.

## Measurements and limits

Log timestamp, ready and HPA-desired replicas, recommendation, CPU, in-flight
requests, rate, trend, p95 latency, sample count and whether p95 exceeds
100 ms. Mark empty latency windows missing. This percentile differs from the
simulator latency signal. Report valid sample counts, exact agreement with
HPA desired replicas and a time plot of ready, desired and recommended counts.
For each violation window, record the first same-direction recommendation
and HPA change, their signed time difference or no match.

One trajectory supports descriptive comparisons only. HPA controls outcomes.
The run cannot establish policy performance, transfer or production readiness.
Stop after two unsuccessful working sessions and document the failure.
Any future actuated demonstration requires a separate disposable cluster,
a hard cap of 20 and automatic HPA handback after three consecutive violations.
