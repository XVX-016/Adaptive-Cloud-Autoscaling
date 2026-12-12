"""CI-free smoke test for the deployed RL-autoscaler FastAPI backend."""

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = ROOT / "frontend" / "public" / "traces"
REPLAY_JSON = ROOT / "frontend" / "public" / "data" / "replay_modes.json"
SCALE_MODES = ("mean", "peak", "percentile", "none")
REPLAY_POLICIES = ("ppo_stable", "threshold")
REPLAY_TRACES = ("synthetic_sample", "azure_functions_2019_d01", "nasa_jul95_d01")
MAX_STEPS = 500
TOL = 1e-6
# replay_modes.json stores rounded values: 2 dp for these keys, 4 dp for the rest.
DIGITS = {
    "avg_vms": 2,
    "total_cost": 2,
    "sla_violation_pct": 2,
    "reward_excl_scale": 2,
    "avg_cost": 4,
    "avg_latency": 4,
}


def check_endpoint(url: str, method: str = "GET", payload: dict | None = None) -> tuple[bool, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            if resp.status != 200:
                return False, f"HTTP {resp.status}: {body}"
            return True, body
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
    except Exception as exc:
        return False, str(exc)


def load_trace(name: str) -> list[float]:
    """Load up to MAX_STEPS request counts from a trace CSV."""
    values: list[float] = []
    with (TRACES_DIR / f"{name}.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            values.append(float(row["requests"]))
            if len(values) >= MAX_STEPS:
                break
    return values


def compare_block(
    label: str, rollout: dict, reference: dict
) -> list[str]:
    """Compare one backend summary block with the exported reference values."""
    mismatches: list[str] = []
    summary = rollout["summary"] if label == "all_steps" else rollout["summary_excl_warmup"]
    vms = rollout["vm_count"] if label == "all_steps" else rollout["vm_count"][20:]
    actual = dict(summary)
    actual["avg_vms"] = sum(vms) / max(1, len(vms))
    for key, ref in reference.items():
        if key not in actual:
            mismatches.append(f"{label}.{key}: missing in backend response")
            continue
        nd = DIGITS.get(key, 4)
        got = round(float(actual[key]), nd)
        if abs(got - float(ref)) > TOL:
            mismatches.append(f"{label}.{key}: backend={got} json={ref}")
    return mismatches


def check_replay(base: str, reference: dict) -> bool:
    """Call /api/replay for every trace and scale mode and compare with the JSON."""
    ok_all = True
    for trace in REPLAY_TRACES:
        load = load_trace(trace)
        for mode in SCALE_MODES:
            ok, body = check_endpoint(
                f"{base}/api/replay",
                method="POST",
                payload={"load": load, "policies": list(REPLAY_POLICIES), "scale_mode": mode},
            )
            tag = f"/api/replay {trace}/{mode}"
            if not ok:
                print(f"{tag}: FAIL ({body[:160]})")
                ok_all = False
                continue
            results = json.loads(body)["results"]
            missing = [p for p in REPLAY_POLICIES if p not in results]
            if missing:
                print(f"{tag}: FAIL (missing policies {missing})")
                ok_all = False
                continue
            if trace == "synthetic_sample":
                steps = len(results["ppo_stable"]["vm_count"])
                good = steps == len(load) and all(
                    "summary" in results[p] for p in REPLAY_POLICIES
                )
                print(f"{tag}: {'PASS' if good else 'FAIL'} (steps={steps}, no reference JSON)")
                ok_all = ok_all and good
                continue
            ref = reference["traces"][trace]["modes"][mode]
            problems: list[str] = []
            for policy in REPLAY_POLICIES:
                for block in ("all_steps", "excl_warmup"):
                    problems += [
                        f"{policy}.{m}" for m in compare_block(block, results[policy], ref[policy][block])
                    ]
            if problems:
                print(f"{tag}: FAIL ({len(problems)} mismatches)")
                for p in problems:
                    print(f"    {p}")
                ok_all = False
            else:
                print(f"{tag}: PASS (matches replay_modes.json, tol {TOL})")
    return ok_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test deployed RL-autoscaler backend.")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the backend (default: http://localhost:8000)",
    )
    args = parser.parse_args()
    base = args.url.rstrip("/")

    ok_health, msg_health = check_endpoint(f"{base}/api/health")
    print(f"/api/health: {'PASS' if ok_health else 'FAIL'} ({msg_health[:120]})")

    ok_sim, msg_sim = check_endpoint(
        f"{base}/api/simulate",
        method="POST",
        payload={"policies": ["threshold"], "mode": "train", "seed": 100},
    )
    if ok_sim:
        try:
            parsed = json.loads(msg_sim)
            ok_sim = isinstance(parsed, dict) and len(parsed) > 0
            summary = f"keys={list(parsed.keys())}"
        except Exception as exc:
            ok_sim = False
            summary = f"invalid JSON: {exc}"
    else:
        summary = msg_sim[:120]

    print(f"/api/simulate: {'PASS' if ok_sim else 'FAIL'} ({summary})")

    reference = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    ok_replay = check_replay(base, reference)
    print(f"/api/replay: {'PASS' if ok_replay else 'FAIL'}")

    overall = ok_health and ok_sim and ok_replay
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
