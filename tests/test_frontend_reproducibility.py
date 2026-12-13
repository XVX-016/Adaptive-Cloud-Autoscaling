"""Check that the Evidence Reproduce card and Rubric Map name real paths."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "frontend" / "src" / "app" / "evidence" / "page.tsx"


def _page_text() -> str:
    """Return the Evidence page source."""
    return PAGE.read_text(encoding="utf-8")


def _repo_paths() -> list[str]:
    """Extract every repository path from the Rubric Map rows."""
    return re.findall(r'repoPath:\s*"([^"]+)"', _page_text())


def _commands() -> list[str]:
    """Extract every shell command line from the Reproduce card."""
    lines = [line.strip() for line in _page_text().splitlines()]
    return [line for line in lines if line.startswith(("python ", "cd frontend"))]


def test_rubric_map_paths_exist() -> None:
    """Every Rubric Map repository path must exist in the repo."""
    paths = _repo_paths()
    assert len(paths) == 6, f"Expected 6 rubric rows, found {len(paths)}: {paths}"
    for path in paths:
        target = ROOT / path.rstrip("/")
        assert target.exists(), f"Rubric Map path does not exist: {path}"


def test_reproduce_commands_exist() -> None:
    """Every Reproduce command must point at a real module, script or folder."""
    commands = _commands()
    assert commands, "No commands found in the Reproduce card"
    for command in commands:
        if command.startswith("python -m "):
            parts = command.split()
            module = parts[2]
            if module == "pytest":
                for target in parts[3:]:
                    assert (ROOT / target).exists(), f"Test folder missing: {target}"
                continue
            module_path = ROOT / (module.replace(".", "/") + ".py")
            assert module_path.exists(), f"Module does not exist: {module}"
        elif command.startswith("python "):
            script = command.split()[1]
            assert (ROOT / script).exists(), f"Script does not exist: {script}"
        elif command.startswith("cd frontend"):
            package = ROOT / "frontend" / "package.json"
            assert package.exists(), "frontend/package.json is missing"
            scripts = json.loads(package.read_text(encoding="utf-8"))["scripts"]
            assert "build" in scripts, "frontend has no build script"


def test_no_stale_commands() -> None:
    """The old non-existent entry points must be gone."""
    text = _page_text()
    assert "scripts/train.py" not in text
    assert "scripts/evaluate.py" not in text
    assert "export_web_data.py" not in text
