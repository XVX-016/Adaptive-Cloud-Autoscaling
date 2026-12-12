"""Check every trained model in results/models and write MANIFEST.json."""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.model_guard import MIN_TIMESTEPS, load_timesteps  # noqa: E402

MODELS_DIR = ROOT / "results" / "models"
MANIFEST_PATH = MODELS_DIR / "MANIFEST.json"


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest() -> list[dict[str, Any]]:
    """Print a report for each model and return the manifest entries."""
    entries: list[dict[str, Any]] = []
    for path in sorted(MODELS_DIR.glob("*.zip")):
        steps = load_timesteps(path)
        size = path.stat().st_size
        modified = datetime.fromtimestamp(path.stat().st_mtime).isoformat(" ", "seconds")
        flag = "OK" if steps >= MIN_TIMESTEPS else "SMOKE/INCOMPLETE"
        print(
            f"{path.name:34s} {steps:>8d} steps {size:>8d} B {modified} {flag}"
        )
        entries.append(
            {
                "name": path.name,
                "num_timesteps": steps,
                "size": size,
                "sha256": sha256_of(path),
            }
        )
    return entries


def main() -> None:
    """Check all models and write results/models/MANIFEST.json."""
    print(f"Minimum full-training timesteps: {MIN_TIMESTEPS}")
    entries = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    bad = [e["name"] for e in entries if e["num_timesteps"] < MIN_TIMESTEPS]
    print(f"\nWrote {MANIFEST_PATH} ({len(entries)} models).")
    print(f"Smoke/incomplete: {', '.join(bad) if bad else 'none'}")


if __name__ == "__main__":
    main()
