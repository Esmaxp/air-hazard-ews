"""Truth firewall (CLAUDE.md rule 3, ADR-004).

1. Only the packages in TRUTH_ALLOWED may import `contracts.truth`.
2. Only `src/airews/eval/` may construct a `TruthOverlay` / `TruthMarker`.
3. RadarFrame, Plot and VideoDetection have no truth or entity-id fields.

The scanner is static (AST), so it also catches imports inside functions.
`scan_tree` takes any root directory so qa-reviewer's planted bugs can reuse it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from contracts import Plot, RadarFrame, VideoDetection

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "airews"

TRUTH_MODULE = "contracts.truth"
TRUTH_ALLOWED = {"eval", "scenario", "sensor", "frames"}  # ADR-004
OVERLAY_NAMES = {"TruthOverlay", "TruthMarker"}
OVERLAY_ALLOWED = {"eval"}
FORBIDDEN_FIELD_PARTS = ("truth", "entity", "label", "true_")


def _package_of(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else ""


def _imports_truth(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == TRUTH_MODULE or a.name.startswith(TRUTH_MODULE + ".")
                   for a in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == TRUTH_MODULE or node.module.startswith(TRUTH_MODULE + "."):
                lines.append(node.lineno)
            elif node.module == "contracts" and any(a.name == "truth" for a in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            # importlib.import_module("contracts.truth") / __import__("contracts.truth")
            if node.args and isinstance(node.args[0], ast.Constant):
                if str(node.args[0].value).startswith(TRUTH_MODULE):
                    lines.append(node.lineno)
    return lines


def _constructs_overlay(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                name = f.id
            elif isinstance(f, ast.Attribute):
                name = f.attr
            else:
                name = ""
            if name in OVERLAY_NAMES:
                lines.append(node.lineno)
    return lines


def scan_tree(root: Path) -> list[str]:
    """Return firewall violations under `root` (a directory laid out like src/airews)."""
    violations = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg = _package_of(path, root)
        if pkg not in TRUTH_ALLOWED:
            for ln in _imports_truth(tree):
                violations.append(f"{path}:{ln}: imports {TRUTH_MODULE} (package '{pkg}')")
        if pkg not in OVERLAY_ALLOWED:
            for ln in _constructs_overlay(tree):
                violations.append(f"{path}:{ln}: constructs truth overlay (package '{pkg}')")
    return violations


def test_source_tree_respects_firewall():
    assert SRC.is_dir()
    assert scan_tree(SRC) == []


@pytest.mark.parametrize("model", [RadarFrame, Plot, VideoDetection])
def test_no_truth_fields(model):
    bad = [f for f in model.model_fields
           if any(part in f.lower() for part in FORBIDDEN_FIELD_PARTS)]
    assert bad == [], f"{model.__name__} has truth-like fields {bad}"


# ---- the scanner itself must catch planted violations ----

PLANTED = {
    "track/a.py": "from contracts.truth import Scenario\n",
    "risk/b.py": "import contracts.truth as t\n",
    "classify/c.py": "from contracts import truth\n",
    "forecast/d.py": "def f():\n    from contracts.truth import EntityTruth\n",
    "stream/e.py": "import importlib\nm = importlib.import_module('contracts.truth')\n",
    "stream/f.py": "from contracts.stream import TruthOverlay\nx = TruthOverlay()\n",
}
CLEAN = {
    "eval/ok.py": "from contracts.truth import Scenario\nfrom contracts import TruthOverlay\n"
                  "x = TruthOverlay()\n",
    "sensor/ok.py": "from contracts.truth import Scenario\n",
    "track/ok.py": "from contracts import Plot, Track\n",
}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def test_scanner_catches_planted_violations(tmp_path):
    _write(tmp_path, PLANTED)
    found = scan_tree(tmp_path)
    for rel in PLANTED:
        assert any(str(tmp_path / rel) in v for v in found), f"missed {rel}"


def test_scanner_accepts_allowed_packages(tmp_path):
    _write(tmp_path, CLEAN)
    assert scan_tree(tmp_path) == []
