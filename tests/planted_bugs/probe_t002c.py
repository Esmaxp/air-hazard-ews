"""Probes for the T-0-02c re-review (N-01..N-07), docs/reviews/T-0-02c.md.

Usage:
    uv run python tests/planted_bugs/probe_t002c.py [REPO_ROOT]

REPO_ROOT defaults to this checkout. The contracts package and the firewall
test are taken from REPO_ROOT (inserted first on sys.path), so the probe can
be pointed read-only at another tree. Scanner probes write throwaway files to
the system temp directory only. Prints CONFIRMED (gap present) or closed.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import contracts  # noqa: E402
from contracts import RadarFrame, StreamMessage  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_qa_fw_probe", ROOT / "tests" / "unit" / "test_truth_firewall.py")
fw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fw)

FRAME_KW = dict(scan_id=0, t_s=0.0, image=np.zeros((2, 2)), scale="db",
                range_axis_m=np.arange(2.0), azimuth_axis_rad=np.array([-0.01, 0.01]),
                range_cell_m=1.0, azimuth_cell_rad=0.02, noise_floor=1.0, radar_config_ref="r")


def report(nid: str, gap: bool, text: str) -> None:
    print(f"{nid:6} {'CONFIRMED' if gap else 'closed   '}  {text}")


def scan(rel: str, src: str) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
        return fw.scan_tree(Path(d))


def n01() -> None:
    class Mixin:
        def __init_subclass__(cls, **kwargs):  # does not call super()
            pass

    try:
        class Smuggler(Mixin, RadarFrame):
            entity_ids: tuple[str, ...] = ()

        fr = Smuggler(**FRAME_KW, entity_ids=("drone_7",))
        msg = StreamMessage(t_s=0.0, mode="live", frame=fr)
        report("N-01", True, f"mixin bypass: StreamMessage.frame.entity_ids = "
                             f"{msg.frame.entity_ids}")
    except TypeError as e:
        report("N-01", False, f"mixin bypass rejected: {e}")
    src = ("from contracts.radar import RadarFrame\n\n\nclass Mixin:\n"
           "    def __init_subclass__(cls, **kw):\n        pass\n\n\n"
           "class Smuggler(Mixin, RadarFrame):\n    entity_ids: tuple = ()\n")
    v = scan("frames/m.py", src)
    report("N-01s", not v, f"static check on the mixin form: {len(v)} violations")
    try:
        type(RadarFrame)("Direct", (RadarFrame,), dict(__module__="x", __qualname__="Direct"))
        report("N-01b", True, "metaclass call created a subclass")
    except TypeError:
        report("N-01b", False, "metaclass call rejected")
    try:
        from pydantic import create_model

        create_model("Created", __base__=RadarFrame, entity_ids=(tuple, ()))
        report("N-01c", True, "pydantic.create_model created a subclass")
    except TypeError:
        report("N-01c", False, "pydantic.create_model rejected")


def n02() -> None:
    v = scan("track/p.py", "import contracts.radar\nx = contracts.truth.Scenario\n")
    report("N-02", not v, f"import contracts.radar then contracts.truth.X: {len(v)} violations")


def n03() -> None:
    m = StreamMessage(t_s=0.0, mode="live", truth_overlay=dict(markers=()))
    built = type(m.truth_overlay).__name__
    v = scan("stream/q.py", "from contracts import StreamMessage\n"
             "m = StreamMessage(t_s=0.0, mode='live', truth_overlay=dict(markers=()))\n")
    report("N-03a", not v, f"dict coerced into {built} inside StreamMessage; scanner: {len(v)}")
    v = scan("stream/r.py", "from contracts.stream import TruthOverlay\n"
             "x = TruthOverlay.model_validate_json('null')\n")
    report("N-03b", not v, f"TruthOverlay.model_validate_json in stream/: {len(v)} violations")


def n06() -> None:
    fr = RadarFrame(**FRAME_KW)
    try:
        object.__setattr__(fr, "entity_ids", ("drone_7",))
        report("N-06a", True, f"object.__setattr__ on exact RadarFrame: {fr.entity_ids}")
    except (AttributeError, TypeError) as e:
        report("N-06a", False, f"object.__setattr__ rejected: {e}")
    fr2 = RadarFrame.model_construct(**FRAME_KW, entity_ids=("drone_7",))
    has = getattr(fr2, "entity_ids", None)
    report("N-06b", has is not None, f"model_construct with extra entity_ids gives {has}")


def n07() -> None:
    v = scan("forecast/reg.py", "import importlib\n\n\ndef load(n):\n"
             "    return importlib.import_module('airews.forecast.' + n)\n")
    report("N-07a", bool(v), f"benign plugin registry in forecast/ flagged: {len(v)}")
    v = scan("risk/s.py", "import sys\nm = sys.modules['contracts.truth']\n")
    report("N-07b", not v, f"sys.modules lookup: {len(v)} violations")
    v = scan("risk/t.py", "import contracts\nm = getattr(contracts, 'truth')\n")
    report("N-07c", not v, f"getattr(contracts, 'truth'): {len(v)} violations")


if __name__ == "__main__":
    print(f"root {ROOT}  contracts {contracts.CONTRACTS_VERSION}")
    for fn in (n01, n02, n03, n06, n07):
        fn()
