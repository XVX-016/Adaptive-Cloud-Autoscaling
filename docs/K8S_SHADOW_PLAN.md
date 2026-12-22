# Local Kubernetes shadow experiment

## Outcome of the two-session feasibility check

**The read-only replay completed on 22 December 2026.** The HPA controlled
all scaling. The policy only suggested counts. The local kind cluster was
deleted after the run. This single trajectory is outside the main study.

| Measurement | Observed result |
| --- | --- |
| Valid recommendations and HPA targets | 500 pairs, 47 exact matches (9.4%) |
| Ready and desired replicas | Both ranged from 1 to 13 |
| Oldest CPU sample | Median age 22.83 s, maximum 33.80 s |
| Repeated oldest timestamp | 450 of 500 windows |
| Number of CPU samples different from ready count | 35 windows |
| Offered requests | 111,658 |
| HTTP 204 responses, errors, still in flight at cutoff | 93,046 / 18,610 / 2 |
| Successful-response p95 above 100 ms | 348 of 463 measured windows |
| Windows with no successful response | 37, excluded from the latency denominator |

The latency measure covers successful responses completed within each window,
including connection setup. Errors and unfinished requests have no latency in
that distribution. Heavy initial overload and stale telemetry limit interpretation.
The repeated flag tracks the oldest timestamp across pods. It cannot establish
that every pod's sample was identical. Available readings were averaged even
when the sampled and ready pod counts differed.

![Replica counts and traffic outcomes](../k8s/replicas.png)

### Timing during latency violations

Each contiguous run of measured violations ends at a missing or compliant
window. Compare counts with the preceding observation. Within a run, match
the first change in each series in the same direction, taking the first pair
to complete. Signed times use sample timestamps for PPO minus HPA.
Only two of 51 runs matched, both upwards. In steps 48–75 the suggestion
changed 26.991 s earlier. In steps 79–219 it changed 3.071 s later. The
other 49 runs had no match. These are sampled changes in suggested and
desired counts. They do not establish which controller responds faster.

### Setup and calibration record

After training finished, WinGet installed Kubernetes.kind v0.33.0. The
disposable cluster used Kubernetes v1.37.0, Docker Desktop, a separate
temporary kubeconfig and metrics-server v0.9.2. The kubelet certificate
lacked a matching IP SAN. Only this local metrics-server used
`--kubelet-insecure-tls`, disabling kubelet certificate verification.
Metrics resolution was 15 s. The controller used its default HPA sync
period with no explicit override. The observed HPA changes were sampled
at the replay cadence, so the exact reconciliation times are unknown.
The CPU service requested and was limited to 200m per pod.

The first attempt used a shared readiness and work listener. Under load
readiness fell to zero and CPU observations became unusable. The attempt
stopped after 74 windows. [Initial startup](../k8s/initial-startup.csv)
and the [interrupted log](../k8s/interrupted.csv) are excluded above.
The revised service listens for probes separately on port 8001.

[Five cached starts](../k8s/startup.csv) took 3, 3, 3, 4 and 3 s. Half the
median gave 1.5 s per step. One replica returned 250 successful serial
requests in 10.3171 s (24.2315 requests/s). This is a short capacity estimate.
The Azure day-1 trace was interpolated to 500 steps and scaled to 372 units
at its 99th percentile. Each step offered the nearest integer to
`units × 24.2315 × 1.5 / 50` requests, spread evenly over the interval.
Divide the logged request count by 1.5 for requests per second.

### Reproduction and records

Run `python -m k8s.analyse` offline to regenerate the chart and
[violation windows](../k8s/windows.csv) from the [complete log](../k8s/steps.csv).
For a fresh run use a separate working directory without an existing steps.csv.
The observer refuses to overwrite that file.

1. With the local no_time seed-0 checkpoint, run `python -m k8s.export_shadow`.
   The NumPy exporter matched the CPU model on 2,000/2,000 deterministic
   actions across four simulated episodes. Weights remain local.
2. Use a disposable kind cluster named `scaleiq-shadow-1222` with
   KUBECONFIG pointing to a separate `scaleiq-shadow-1222.yaml`. Install
   metrics-server, cache python:3.12-alpine on the node and apply
   [service.yaml](../k8s/service.yaml) to that context. Verify readiness,
   recalibrate and update the interval and capacity in the observer.
3. Wait for idle CPU at one replica. Apply [hpa.yaml](../k8s/hpa.yaml),
   confirm a valid CPU target and run `python -m k8s.shadow`. The runner
   starts traffic via pod exec and reads deployment, HPA and pod metrics.
   The policy itself has no Kubernetes client. The local operator account
   retains cluster permissions. Remove the disposable cluster after capture.

## Initial feasibility gate, 2026-12-22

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
CPU measurements. The observer issues no scaling commands.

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
