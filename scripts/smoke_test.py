"""CI-free smoke test for the deployed RL-autoscaler FastAPI backend."""

import argparse
import json
import sys
import urllib.error
import urllib.request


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
    overall = ok_health and ok_sim
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
