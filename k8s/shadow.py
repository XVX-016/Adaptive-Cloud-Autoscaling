"""Observe a single kind HPA replay without sending any scaling actions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from backend.app.policies import NumpyPolicy

CONTEXT = "kind-scaleiq-shadow-1222"
KUBE = ["kubectl", "--context", CONTEXT, "--namespace", "default"]
ROOT = Path("k8s")
INTERVAL = 1.5
CAPACITY = 24.231534582558787 * INTERVAL


def read_resource(*args: str) -> dict:
    """Use a read-only query with a short timeout."""
    return json.loads(subprocess.check_output(KUBE + ["get", *args, "-o", "json"], timeout=4))


def demand() -> list[int]:
    """Interpolate the Azure preset and apply Replay's peak mapping."""
    trace = np.loadtxt("frontend/public/traces/azure_functions_2019_d01.csv",
                       delimiter=",", skiprows=1, usecols=1)
    values = np.interp(np.linspace(0, len(trace)-1, 500), np.arange(len(trace)), trace).round(4)
    units = values * 372 / np.percentile(values, 99)
    return np.rint(units * CAPACITY / 50).astype(int).tolist()


def main() -> None:
    """Measure telemetry at each completed 1.5-second window."""
    if Path(os.environ["KUBECONFIG"]).name != "scaleiq-shadow-1222.yaml":
        raise ValueError("Requires the disposable cluster configuration")
    agent = NumpyPolicy(ROOT / "weights/ppo_rand_no_time.npz")
    assert read_resource("deploy/cpu")["status"]["readyReplicas"] == 1
    assert read_resource("hpa/cpu")["status"]["currentMetrics"][0]["resource"]["current"]
    cmd = KUBE + ["exec", "-i", "traffic", "--", "python", "-u", "-c",
                  (ROOT / "traffic.py").read_text()]
    history = []
    previous = None
    with (ROOT / "steps.csv").open("x", newline="") as stream, ThreadPoolExecutor(2) as pool:
        out = csv.writer(stream)
        out.writerow(["step", "utc", "requests", "completions", "errors", "inflight",
                      "p95_ms", "violation", "ready", "hpa_desired", "cpu_ratio", "metric_age_s",
                      "repeated", "recommended", "units", "trend", "read_delay_s", "cpu_samples"])
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            proc.stdin.write(json.dumps([demand(), INTERVAL]))
            proc.stdin.close()
            for line in proc.stdout:
                step, stamp, count, pending, errors, latencies = json.loads(line)
                p95 = round(float(np.percentile(latencies, 95)), 3) if latencies else None
                units = count * 50 / CAPACITY
                history.append(units)
                trend = .5 + .5 * np.tanh((units - np.mean(history[-5:])) / 120)
                ready = desired = cpu = age = repeated = recommendation = samples = None
                try:
                    metrics = pool.submit(read_resource, "pods.metrics.k8s.io", "-l", "app=cpu")
                    state = pool.submit(read_resource, "deploy/cpu", "hpa/cpu")
                    by_kind = {r["kind"]: r["status"] for r in state.result()["items"]}
                    ready = by_kind["Deployment"].get("readyReplicas", 0)
                    desired = by_kind["HorizontalPodAutoscaler"]["desiredReplicas"]
                    pods = metrics.result()["items"]
                    samples = len(pods)
                    if pods and ready:
                        oldest = min(p["timestamp"] for p in pods)
                        age = round(time.time()-datetime.fromisoformat(oldest.replace("Z","+00:00")).timestamp(), 2)
                        repeated = oldest == previous
                        previous = oldest
                        readings = [p["containers"][0]["usage"]["cpu"] for p in pods]
                        factors = {"n": 1e-9, "u": 1e-6, "m": .001}
                        cpu = float(np.mean([float(v[:-1])*factors[v[-1]] if v[-1] in factors
                                             else float(v) for v in readings])) / .2
                        obs = np.clip([cpu, pending/1000, (ready-1)/19, trend], 0, 1)
                        recommendation = int(np.clip(ready + agent.predict(obs)[0]-1, 1, 20))
                except (subprocess.SubprocessError, ValueError, KeyError, IndexError) as error:
                    print(step, error, flush=True)
                out.writerow([step, datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                              count, len(latencies), errors, pending, p95,
                              int(p95 > 100) if p95 is not None else None, ready, desired, cpu,
                              age, repeated, recommendation, units, trend, round(time.time()-stamp,3), samples])
                stream.flush()
                if step % 50 == 0:
                    print(step, ready, desired, recommendation, p95, flush=True)
            if proc.wait() or len(history) != 500:
                raise RuntimeError("Incomplete replay")


if __name__ == "__main__":
    main()
