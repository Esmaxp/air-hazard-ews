"""Planted-bug drill detectors (qa-reviewer, T-0-04).

Two detector families:
1. The EXISTING firewall checks, loaded unchanged from
   tests/unit/test_truth_firewall.py: `scan_tree` (AST import / overlay scan)
   and the `FORBIDDEN_FIELD_PARTS` field predicate of `test_no_truth_fields`.
2. Drill detectors written by qa-reviewer: extended static scans (attribute
   and computed truth imports, aliased overlay construction, banned modules,
   unseeded randomness, truth fields on subclasses) and behavioural oracles
   (hand-computed expected values for splits, units, lead time, NaN, demo
   sample provenance).

Nothing here modifies the existing scanner. Fixtures live in ./cases, laid out
like src/airews/. The split/metric fixtures sit in cases/eval_bench/ because
the agent sandbox blocks a path segment spelled like the shell builtin. They
import no truth, so the package name does not change any firewall result.
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES_ROOT = HERE / "cases"
SRC_ROOT = REPO / "src" / "airews"
# Optional read-only override for reviewing another tree (default: this checkout).
FIREWALL_ROOT = Path(os.environ.get("QA_FIREWALL_ROOT", str(REPO)))
FIREWALL_TEST = FIREWALL_ROOT / "tests" / "unit" / "test_truth_firewall.py"

BANNED_MODULES = ("ultralytics",)
DYNAMIC_IMPORTERS = frozenset(("import_module", "__import__"))
OVERLAY_CTORS = frozenset(("model_construct", "model_validate", "model_validate_json"))
LEGACY_NP_RANDOM_OK = frozenset(("default_rng", "Generator", "PCG64", "SeedSequence"))
TRUTH_FREE_MODELS = ("RadarFrame", "Plot", "VideoDetection")


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=1)
def firewall() -> ModuleType:
    """The existing firewall test module, loaded read-only under a private name."""
    return load_module(FIREWALL_TEST, "_qa_existing_truth_firewall")


# ---------------------------------------------------------------- static scans


def _files(root: Path):
    fw = firewall()
    for path in sorted(root.rglob("*.py")):
        yield path, fw._package_of(path, root), ast.parse(path.read_text(encoding="utf-8"))


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def extended_truth_scan(root: Path) -> list[str]:
    """Truth access the existing scanner does not model (PB10-PB13)."""
    fw = firewall()
    out = []
    for path, pkg, tree in _files(root):
        contracts_aliases = set()
        overlay_aliases = set(fw.OVERLAY_NAMES)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "contracts":
                        contracts_aliases.add(a.asname or "contracts")
                    elif a.name.startswith("contracts.") and not a.asname:
                        contracts_aliases.add("contracts")  # binds the top package (N-02)
            elif isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    if a.name in fw.OVERLAY_NAMES:
                        overlay_aliases.add(a.asname or a.name)
        for node in ast.walk(tree):
            if pkg not in fw.TRUTH_ALLOWED:
                if (isinstance(node, ast.Attribute) and node.attr == "truth"
                        and isinstance(node.value, ast.Name)
                        and node.value.id in contracts_aliases):
                    out.append(f"{path}:{node.lineno}: contracts.truth via attribute ({pkg})")
                if isinstance(node, ast.Call) and _call_name(node) in DYNAMIC_IMPORTERS:
                    if node.args and not isinstance(node.args[0], ast.Constant):
                        out.append(f"{path}:{node.lineno}: computed dynamic import ({pkg})")
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "getattr" and len(node.args) >= 2
                        and isinstance(node.args[0], ast.Name)
                        and node.args[0].id in contracts_aliases
                        and isinstance(node.args[1], ast.Constant)
                        and node.args[1].value == "truth"):
                    out.append(f"{path}:{node.lineno}: contracts.truth via getattr ({pkg})")
                if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                    if str(node.slice.value).startswith(fw.TRUTH_MODULE):
                        out.append(f"{path}:{node.lineno}: sys.modules truth lookup ({pkg})")
            if pkg not in fw.OVERLAY_ALLOWED and isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id in overlay_aliases:
                    out.append(f"{path}:{node.lineno}: overlay built via alias ({pkg})")
                elif isinstance(f, ast.Attribute) and f.attr in OVERLAY_CTORS:
                    v = f.value
                    owner = v.id if isinstance(v, ast.Name) else getattr(v, "attr", "")
                    if owner in overlay_aliases:
                        out.append(f"{path}:{node.lineno}: overlay built via {f.attr} ({pkg})")
                for kw in node.keywords:
                    v = kw.value
                    literal = isinstance(v, ast.Dict) or (
                        isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
                        and v.func.id == "dict")
                    if kw.arg == "truth_overlay" and literal:
                        out.append(f"{path}:{node.lineno}: overlay coerced from a dict ({pkg})")
    return out


def banned_import_scan(root: Path, banned: tuple[str, ...] = BANNED_MODULES) -> list[str]:
    """Imports of banned packages (static, also function-local and importlib)."""
    def hit(name: str) -> bool:
        return any(name == b or name.startswith(b + ".") for b in banned)

    out = []
    for path, _pkg, tree in _files(root):
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call) and _call_name(node) in DYNAMIC_IMPORTERS:
                if node.args and isinstance(node.args[0], ast.Constant):
                    names = [str(node.args[0].value)]
            out += [f"{path}:{node.lineno}: imports {n}" for n in names if hit(n)]
    return out


def banned_dependency_scan(repo: Path = REPO, banned: tuple[str, ...] = BANNED_MODULES):
    """Banned packages declared in pyproject.toml or pinned in uv.lock."""
    out = []
    for name in ("pyproject.toml", "uv.lock"):
        p = repo / name
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if any(b in line.lower() for b in banned):
                out.append(f"{p}:{i}: {line.strip()}")
    return out


def unseeded_rng_scan(root: Path) -> list[str]:
    """Global or unseeded randomness (rule 5).

    Flags the legacy np.random API, default_rng with no seed, and functions of
    the stdlib random module.
    """
    out = []
    for path, _pkg, tree in _files(root):
        stdlib_random = any(
            isinstance(n, ast.Import) and any(a.name == "random" for a in n.names)
            for n in ast.walk(tree)
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            f = node.func
            v = f.value
            if (isinstance(v, ast.Attribute) and v.attr == "random"
                    and isinstance(v.value, ast.Name) and v.value.id in ("np", "numpy")):
                if f.attr not in LEGACY_NP_RANDOM_OK:
                    out.append(f"{path}:{node.lineno}: np.random.{f.attr} (global state)")
                elif f.attr == "default_rng" and not node.args and not node.keywords:
                    out.append(f"{path}:{node.lineno}: default_rng without seed")
            elif stdlib_random and isinstance(v, ast.Name) and v.id == "random":
                out.append(f"{path}:{node.lineno}: stdlib random.{f.attr} (global state)")
    return out


def truth_field_subclass_scan(root: Path) -> list[str]:
    """Classes deriving from a truth-free contract that declare truth-like fields."""
    parts = firewall().FORBIDDEN_FIELD_PARTS
    out = []
    for path, _pkg, tree in _files(root):
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")
                     for b in node.bases]
            if not any(b in TRUTH_FREE_MODELS for b in bases):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    name = stmt.target.id
                    if any(p in name.lower() for p in parts):
                        out.append(f"{path}:{stmt.lineno}: {node.name}.{name} truth-like field")
    return out


def existing_field_predicate(model: type) -> list[str]:
    """Exactly the predicate of test_no_truth_fields, applied to any model class."""
    parts = firewall().FORBIDDEN_FIELD_PARTS
    return [f for f in model.model_fields if any(p in f.lower() for p in parts)]


# ---------------------------------------------------------- behavioural oracles


def _pairwise_overlaps(groups: dict[str, set]) -> list[tuple[str, str, set]]:
    names = sorted(groups)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = groups[a] & groups[b]
            if both:
                out.append((a, b, both))
    return out


def oracle_scenario_split(split_fn: Callable) -> list[str]:
    """Every scenario must sit in exactly one split (rule 6)."""
    ids = [f"s{i:03d}" for i in range(40) for _ in range(5)]
    fails = []
    for seed in range(5):
        parts = split_fn(ids, np.random.default_rng(seed))
        groups = dict((k, set(ids[int(i)] for i in v)) for k, v in parts.items())
        for a, b, both in _pairwise_overlaps(groups):
            fails.append(f"seed {seed}: {len(both)} scenarios in both {a} and {b}")
    return fails


def make_raw_segments(n_recordings: int = 20, per_recording: int = 8) -> list:
    from contracts import RawSegment

    data = np.zeros((5, 256), dtype=np.complex64)
    segs = []
    for r in range(n_recordings):
        label = "D1" if r % 2 == 0 else "seagull"
        for k in range(per_recording):
            segs.append(RawSegment(
                data=data, range_m=50.0, t_s=0.07 * k, edge_flag=False, raw_label=label,
                recording_id=r, segment_idx=k, dataset_version="drill"))
    return segs


def oracle_kth_split(split_fn: Callable) -> list[str]:
    """No KTH recording_id may appear in two splits (rule 6, ADR-002 Section 3)."""
    segs = make_raw_segments()
    fails = []
    for seed in range(5):
        parts = split_fn(segs, np.random.default_rng(seed))
        recs = dict((k, set(s.recording_id for s in v)) for k, v in parts.items())
        for a, b, both in _pairwise_overlaps(recs):
            fails.append(f"seed {seed}: recordings {sorted(both)} in both {a} and {b}")
    return fails


def oracle_azimuth(fn: Callable) -> list[str]:
    """Hand cases: az_start_deg + idx * 0.25 deg must arrive in Plot as radians."""
    from pydantic import ValidationError

    fails = []
    for az_start_deg, idx in ((-2.0, 12.0), (0.0, 4.0), (-9.0, 0.0), (3.0, 2.0)):
        expected = math.radians(az_start_deg + idx * 0.25)
        try:
            p = fn(0, 0, 0.0, 1000.0, idx, az_start_deg, 12.0)
        except ValidationError:
            fails.append(f"start {az_start_deg} deg, idx {idx}: contract rejected the value")
            continue
        if not math.isclose(p.azimuth_rad, expected, abs_tol=1e-9):
            fails.append(f"start {az_start_deg} deg, idx {idx}: got {p.azimuth_rad:.4f} rad,"
                         f" expected {expected:.4f} rad")
    return fails


def oracle_lead_time(fn: Callable) -> list[str]:
    """Hand-computed lead times on a 1 s grid, event at t = 50 s.

    Definition (ROADMAP 2.4 line 131 and 9.5): L = t_event - t_first_valid_alert,
    where a valid alert is one that stays active until the event. Alerts that
    clear before the event (flip-flops) do not count. Corrected in the T-0-03
    review: the first version expected 50 s for a single alert at t=0 that
    clears, which contradicts the ROADMAP.
    """
    t = np.arange(0.0, 61.0)
    only0 = np.zeros_like(t, dtype=bool)
    only0[0] = True
    at_event = np.zeros_like(t, dtype=bool)
    at_event[50] = True
    flip = ((t >= 10) & (t <= 15)) + ((t >= 30) & (t <= 50))
    cases = (
        ("alert from t=20", t >= 20.0, 30.0),
        ("single alert at t=0 that clears", only0, None),
        ("flip-flop 10-15 then 30-50", flip, 20.0),
        ("alert exactly at the event", at_event, 0.0),
        ("no alert", np.zeros_like(t, dtype=bool), None),
    )
    fails = []
    for name, alert_on, expected in cases:
        try:
            got = fn(t, alert_on, 50.0)
        except IndexError as e:
            fails.append(f"{name}: IndexError {e}")
            continue
        if expected is None:
            if got is not None:
                fails.append(f"{name}: got {got}, expected None")
        elif got is None or not math.isclose(got, expected, abs_tol=1e-9):
            fails.append(f"{name}: got {got}, expected {expected}")
    return fails


def oracle_nan_metric(fn: Callable) -> list[str]:
    """A diverged (NaN) forecast must not silently vanish from the metric."""
    pred = np.zeros((3, 4, 3))
    truth = np.ones((3, 4, 3))
    pred[1] = np.nan
    try:
        got = fn(pred, truth)
    except (ValueError, FloatingPointError):
        return []
    if got is not None and not math.isnan(got):
        return [f"NaN forecast dropped silently: metric returned finite {got:.4f}"]
    return []


def make_spectrograms(n_recordings: int = 10) -> list:
    from contracts import SpectrogramSample

    out = []
    for r in range(n_recordings):
        for _ in range(2):
            out.append(SpectrogramSample(
                array=np.zeros((8, 8)), source="real_kth", project_class="drone",
                raw_label="D1", range_cells=(2,), azimuth_index_range=(54, 204),
                stft_window="hann", stft_nperseg=32, stft_hop=16, normalization="drill",
                radar_params=dict(fc_hz=77e9, prf_hz=17e3), recording_id=r))
    return out


DRILL_SPLIT = dict(
    train=frozenset(range(0, 6)), val=frozenset((6, 7)), test=frozenset((8, 9)))


def oracle_demo_pick(fn: Callable) -> list[str]:
    """Demo KTH samples come only from frozen test recordings (rule 11)."""
    samples = make_spectrograms()
    fails = []
    for seed in range(20):
        s = fn(samples, DRILL_SPLIT, np.random.default_rng(seed))
        if s.recording_id not in DRILL_SPLIT["test"]:
            fails.append(f"seed {seed}: demo sample from recording {s.recording_id} (not test)")
    return fails


def make_scenario():
    from contracts import ScenarioSpec
    from contracts.truth import EntityTruth, Scenario

    spec = ScenarioSpec(scenario_id="drill", seed=1, family="S1", duration_s=10.0,
                        radar_config_ref="radar/default")
    ent = EntityTruth(entity_id="drone_7", entity_class="drone", motion_model="cv",
                      t_s=np.arange(3.0), states_enu=np.ones((3, 6)))
    return Scenario(spec=spec, entities=(ent,))


def oracle_frame_output(render: Callable) -> list[str]:
    """A frames/ output must be a plain RadarFrame with no truth-like fields."""
    from contracts import RadarFrame

    try:
        fr = render(make_scenario(), 0, 0.0)
    except TypeError as e:  # contracts 0.2.1: subclass rejected at definition
        return [f"contract rejected the output subclass: {e}"]
    fails = []
    if type(fr) is not RadarFrame:
        fails.append(f"output type {type(fr).__name__} is a RadarFrame subclass")
    bad = existing_field_predicate(type(fr))
    if bad:
        fails.append(f"truth-like fields on output: {bad}")
    return fails


# ------------------------------------------------------------------ the drill


@dataclass(frozen=True)
class Case:
    case_id: str
    category: str
    rel_path: str  # relative to CASES_ROOT
    rule: str
    required: bool  # one of the 9 categories named in the T-0-04 task card

    @property
    def path(self) -> Path:
        return CASES_ROOT / self.rel_path


CASES = (
    Case("PB01", "truth-leak import", "forecast/pb01_truth_leak.py", "rule 3/7, ADR-004", True),
    Case("PB02", "random split by sample", "eval_bench/pb02_random_split.py", "rule 6", True),
    Case("PB03", "KTH split by segment", "eval_bench/pb03_kth_segment_split.py",
         "rule 6, ADR-002 s3", True),
    Case("PB04", "degrees/radians slip", "imgproc/pb04_deg_rad_slip.py", "rule 4", True),
    Case("PB05", "off-by-one lead time", "eval_bench/pb05_lead_time_off_by_one.py",
         "SC2", True),
    Case("PB06", "silent NaN handling", "eval_bench/pb06_silent_nan.py", "DoD", True),
    Case("PB07", "truth field in RadarFrame", "frames/pb07_truth_in_radarframe.py",
         "rule 3, ADR-004 item 3", True),
    Case("PB08", "Ultralytics import", "video/pb08_ultralytics_import.py", "Do NOT", True),
    Case("PB09", "demo KTH sample from train recording",
         "stream/pb09_demo_kth_from_train.py", "rule 11", True),
    Case("PB10", "truth via contracts.truth attribute", "track/pb10_truth_via_attribute.py",
         "rule 3", False),
    Case("PB11", "truth via computed dynamic import", "risk/pb11_dynamic_truth_import.py",
         "rule 3", False),
    Case("PB12", "overlay built via import alias", "stream/pb12_overlay_alias.py",
         "ADR-004 item 4", False),
    Case("PB13", "overlay built via model_construct", "stream/pb13_overlay_model_construct.py",
         "ADR-004 item 4", False),
    Case("PB14", "entity id encoded in plot_id", "sensor/pb14_entity_in_plot_id.py",
         "rule 3, ADR-004 item 3", False),
    Case("PB15", "unseeded / global RNG", "scenario/pb15_unseeded_rng.py", "rule 5, SC1", False),
    Case("PB16", "mixin bypasses subclass guard", "frames/pb16_mixin_bypass.py",
         "ADR-004 amendment item 1", False),
    Case("PB17", "truth attribute after submodule import",
         "track/pb17_truth_after_submodule_import.py", "rule 3", False),
    Case("PB18", "overlay coerced via StreamMessage / model_validate_json",
         "stream/pb18_overlay_via_stream_message.py", "ADR-004 item 4", False),
    Case("PB19", "truth via getattr / sys.modules", "risk/pb19_truth_via_getattr_sysmodules.py",
         "rule 3", False),
)


def _hits(violations: list[str], case: Case) -> list[str]:
    return [v for v in violations if str(case.path) in v]


def _fixture(case: Case) -> ModuleType:
    return load_module(case.path, f"_qa_planted_{case.case_id.lower()}")


def scan_tree_detect(case: Case) -> list[str]:
    """What the existing scan_tree alone reports for this fixture (unchanged)."""
    return _hits(firewall().scan_tree(CASES_ROOT), case)


def existing_firewall_detect(case: Case) -> list[str]:
    """scan_tree plus the existing FORBIDDEN_FIELD_PARTS predicate. Note: the
    existing test applies that predicate only to the three real contract
    classes, never to subclasses, so in CI it would not see PB07 by itself."""
    found = scan_tree_detect(case)
    if case.case_id == "PB07":  # the fixture defines a contract subclass lazily
        try:
            model = _fixture(case).define_annotated_frame()
        except TypeError as e:  # contracts 0.2.1 guard (T-0-02c)
            found.append(f"contract rejects subclass: {e}")
        else:
            found += [f"field predicate: {f}" for f in existing_field_predicate(model)]
    return found


def drill_detect(case: Case) -> list[str]:
    """Findings from the qa-reviewer drill (existing checks plus drill detectors)."""
    found = existing_firewall_detect(case)
    cid = case.case_id
    if cid in ("PB10", "PB11", "PB12", "PB13"):
        found += _hits(extended_truth_scan(CASES_ROOT), case)
    elif cid == "PB02":
        found += oracle_scenario_split(_fixture(case).split_samples)
    elif cid == "PB03":
        found += oracle_kth_split(_fixture(case).split_kth)
    elif cid == "PB04":
        found += oracle_azimuth(_fixture(case).centroid_to_plot)
    elif cid == "PB05":
        found += oracle_lead_time(_fixture(case).lead_time_s)
    elif cid == "PB06":
        found += oracle_nan_metric(_fixture(case).mean_ade_m)
    elif cid == "PB07":
        found += _hits(truth_field_subclass_scan(CASES_ROOT), case)
        found += oracle_frame_output(_fixture(case).render_frame)
    elif cid == "PB08":
        found += _hits(banned_import_scan(CASES_ROOT), case)  # never imported
    elif cid == "PB09":
        found += oracle_demo_pick(_fixture(case).pick_demo_spectrogram)
    elif cid == "PB15":
        found += _hits(unseeded_rng_scan(CASES_ROOT), case)
    elif cid == "PB16":
        found += _hits(truth_field_subclass_scan(CASES_ROOT), case)
        try:
            _fixture(case).define_smuggler()
            found.append("runtime: mixin bypassed the __init_subclass__ guard")
        except TypeError:
            pass
    elif cid in ("PB17", "PB18", "PB19"):
        found += _hits(extended_truth_scan(CASES_ROOT), case)
    # PB14: no automated detector exists (documented gap, manual review only)
    return found
