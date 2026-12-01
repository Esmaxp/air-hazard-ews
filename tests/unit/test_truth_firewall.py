"""Truth firewall (CLAUDE.md rule 3, ADR-004).

1. Only the packages in TRUTH_ALLOWED may import `contracts.truth`.
2. Only `src/airews/eval/` may construct a `TruthOverlay` / `TruthMarker`.
3. RadarFrame, Plot and VideoDetection have no truth or entity-id fields, and
   (ADR-004 amendment, qa-reviewer T-0-04 F-02) nothing may subclass them --
   a subclass could add a truth field and still pass every check at a
   boundary typed as the base class.

The scanner is static (AST), so it also catches imports inside functions.
`scan_tree` takes any root directory so qa-reviewer's planted bugs can reuse it.

ADR-004 amendment (T-0-02c, closing qa-reviewer T-0-04 F-01): the scanner
resolves import aliases so it also catches `contracts.truth` reached by
attribute access after a bare `import contracts`, a non-constant argument to
`importlib.import_module` / `__import__` (flagged unconditionally -- a
dynamic import that cannot be verified safe is treated as unsafe), an
aliased `TruthOverlay`/`TruthMarker` constructor call, and the pydantic
`model_construct` / `model_validate` bypass constructors.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from contracts import Plot, RadarFrame, VideoDetection
from contracts.radar import Track
from contracts.stream import AlertView

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "airews"

TRUTH_MODULE = "contracts.truth"
TRUTH_ALLOWED = {"eval", "scenario", "sensor", "frames"}  # ADR-004
OVERLAY_NAMES = {"TruthOverlay", "TruthMarker"}
OVERLAY_ALLOWED = {"eval"}
OVERLAY_BYPASS_METHODS = {"model_construct", "model_validate"}
FORBIDDEN_FIELD_PARTS = ("truth", "entity", "label", "true_")
# ADR-004 boundary contracts: nothing in src/airews/ may subclass these
# (runtime-enforced by __init_subclass__ on each class; this is the matching
# static check so CI gives a readable message without executing the code).
BOUNDARY_CONTRACTS = {"RadarFrame", "Plot", "VideoDetection"}


def _package_of(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else ""


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map every local name an import binds to its canonical dotted path."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    # `import contracts.radar` binds `contracts` to the top
                    # package, not to contracts.radar (qa-reviewer N-02).
                    top = a.name.split(".")[0]
                    aliases[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


def _resolve(node: ast.expr, aliases: dict[str, str]) -> str | None:
    """Resolve a Name/Attribute chain to a dotted path, following import aliases."""
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(aliases.get(cur.id, cur.id))
        return ".".join(reversed(parts))
    return None


def _imports_truth(tree: ast.AST, aliases: dict[str, str]) -> list[int]:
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
        elif isinstance(node, ast.Attribute) and node.attr == "truth":
            # `import contracts` then `contracts.truth.X` (F-01).
            if _resolve(node.value, aliases) == "contracts":
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            if node.args and isinstance(node.args[0], ast.Constant):
                if str(node.args[0].value).startswith(TRUTH_MODULE):
                    lines.append(node.lineno)
            elif isinstance(node.func, ast.Name) and node.func.id == "__import__":
                # non-constant arg to __import__: cannot verify safe, fail closed (F-01)
                lines.append(node.lineno)
            elif _resolve(node.func, aliases) == "importlib.import_module":
                # non-constant arg, e.g. ".".join(parts): fail closed (F-01)
                lines.append(node.lineno)
    return lines


def _constructs_overlay(tree: ast.AST, aliases: dict[str, str]) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in OVERLAY_BYPASS_METHODS:
            # TruthOverlay.model_construct(...) / .model_validate(...) (F-01):
            # resolve the receiver, not the bypass method name.
            target: ast.expr = f.value
        else:
            target = f
        if isinstance(target, ast.Name):
            name = aliases.get(target.id, target.id).rsplit(".", 1)[-1]
        elif isinstance(target, ast.Attribute):
            name = target.attr
        else:
            name = ""
        if name in OVERLAY_NAMES:
            lines.append(node.lineno)
    return lines


def _derives_from_boundary(tree: ast.AST, aliases: dict[str, str]) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            resolved = _resolve(base, aliases)
            simple = resolved.rsplit(".", 1)[-1] if resolved else None
            if simple in BOUNDARY_CONTRACTS:
                lines.append(node.lineno)
    return lines


def scan_tree(root: Path) -> list[str]:
    """Return firewall violations under `root` (a directory laid out like src/airews)."""
    violations = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        aliases = _import_aliases(tree)
        pkg = _package_of(path, root)
        if pkg not in TRUTH_ALLOWED:
            for ln in _imports_truth(tree, aliases):
                violations.append(f"{path}:{ln}: imports {TRUTH_MODULE} (package '{pkg}')")
        if pkg not in OVERLAY_ALLOWED:
            for ln in _constructs_overlay(tree, aliases):
                violations.append(f"{path}:{ln}: constructs truth overlay (package '{pkg}')")
        for ln in _derives_from_boundary(tree, aliases):
            violations.append(f"{path}:{ln}: subclasses a truth-firewall boundary contract")
    return violations


def test_source_tree_respects_firewall():
    assert SRC.is_dir()
    assert scan_tree(SRC) == []


@pytest.mark.parametrize("model", [RadarFrame, Plot, VideoDetection, Track, AlertView])
def test_no_truth_fields(model):
    # StreamMessage is deliberately excluded: its `truth_overlay` field is the
    # sanctioned ADR-004 truth-overlay channel, not a leak (see ADR-004 amendment).
    # SpectrogramPanel is excluded too: `source_label` is a legitimate UI string
    # field whose name happens to contain the substring "label" (same crude-check
    # weakness qa-reviewer flagged in F-02); it carries no truth, see F-09 instead
    # for the separate (not-yet-fixed) concern that its *content* isn't enforced.
    bad = [f for f in model.model_fields
           if any(part in f.lower() for part in FORBIDDEN_FIELD_PARTS)]
    assert bad == [], f"{model.__name__} has truth-like fields {bad}"


@pytest.mark.parametrize("boundary", [RadarFrame, Plot, VideoDetection])
def test_truth_boundary_contracts_reject_subclassing(boundary):
    """ADR-004 amendment (qa-reviewer T-0-04 F-02): a subclass could add a
    truth field and still pass every check at a boundary typed as the base
    class (drill PB07). These three are now final at runtime."""
    with pytest.raises(TypeError):
        type(f"Evil{boundary.__name__}", (boundary,), {})


# ---- the scanner itself must catch planted violations ----

PLANTED = {
    "track/a.py": "from contracts.truth import Scenario\n",
    "risk/b.py": "import contracts.truth as t\n",
    "classify/c.py": "from contracts import truth\n",
    "forecast/d.py": "def f():\n    from contracts.truth import EntityTruth\n",
    "stream/e.py": "import importlib\nm = importlib.import_module('contracts.truth')\n",
    "stream/f.py": "from contracts.stream import TruthOverlay\nx = TruthOverlay()\n",
    # F-01: contracts.truth reached via attribute access after a bare import.
    "track/g.py": "import contracts\nx = contracts.truth.Scenario\n",
    # N-02: a submodule import binds the top package name too.
    "track/g2.py": "import contracts.radar\nx = contracts.truth.Scenario\n",
    # F-01: a dynamic, non-constant module name cannot be verified safe.
    "risk/h.py": (
        "import importlib\n"
        "parts = ['contracts', 'truth']\n"
        "m = importlib.import_module('.'.join(parts))\n"
    ),
    # F-01: TruthOverlay constructed under an import alias.
    "stream/i.py": "from contracts import TruthOverlay as Overlay\nx = Overlay()\n",
    # F-01: the pydantic model_construct/model_validate bypass constructors.
    "stream/j.py": (
        "from contracts.stream import TruthOverlay\n"
        "x = TruthOverlay.model_construct()\n"
        "y = TruthOverlay.model_validate({})\n"
    ),
}
CLEAN = {
    "eval/ok.py": "from contracts.truth import Scenario\nfrom contracts import TruthOverlay\n"
                  "x = TruthOverlay()\n",
    "sensor/ok.py": "from contracts.truth import Scenario\n",
    "track/ok.py": "from contracts import Plot, Track\n",
    # same F-01 patterns as PLANTED, but from an allowed package: must not fire.
    "sensor/ok2.py": "import contracts\nx = contracts.truth.Scenario\n",
    "eval/ok2.py": (
        "from contracts import TruthOverlay as Overlay\n"
        "x = Overlay.model_validate({})\n"
    ),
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


def test_scanner_catches_boundary_subclass_in_source(tmp_path):
    files = {
        "frames/k.py": (
            "from contracts.radar import RadarFrame\n"
            "class AnnotatedRadarFrame(RadarFrame):\n"
            "    pass\n"
        ),
    }
    _write(tmp_path, files)
    found = scan_tree(tmp_path)
    assert any("subclasses a truth-firewall boundary contract" in v for v in found)
