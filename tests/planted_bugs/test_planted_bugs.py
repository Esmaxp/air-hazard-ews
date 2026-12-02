"""Planted-bug drill (qa-reviewer, T-0-04).

Run alone:  uv run python -m pytest tests/planted_bugs -q
Matrix:     uv run python tests/planted_bugs/run_drill.py

Every planted case must be detected (exam: at least 80 percent of the required
nine). Every behavioural oracle must also PASS a correct reference
implementation, and every static detector must stay silent on src/airews/, so
the detectors discriminate rather than flag everything. Strict xfails record
known gaps (review docs/reviews/contracts-v0.2.md); they turn into failures
once the gap is closed, so the marker must then be removed.
"""

from __future__ import annotations

import drill_detectors as dd
import numpy as np
import pytest
import reference_impls as ref
from pydantic import ValidationError

from contracts import CONTRACTS_VERSION, RadarFrame

REQUIRED = (
    "truth-leak import",
    "random split by sample",
    "KTH split by segment",
    "degrees/radians slip",
    "off-by-one lead time",
    "silent NaN handling",
    "truth field in RadarFrame",
    "Ultralytics import",
    "demo KTH sample from train recording",
)
BY_ID = dict((c.case_id, c) for c in dd.CASES)
UNDETECTABLE = ("PB14",)


def test_required_categories_present_and_files_exist():
    assert sorted(c.category for c in dd.CASES if c.required) == sorted(REQUIRED)
    for c in dd.CASES:
        assert c.path.is_file(), c.path


@pytest.mark.parametrize(
    "case", [c for c in dd.CASES if c.case_id not in UNDETECTABLE], ids=lambda c: c.case_id
)
def test_drill_detects_case(case):
    assert dd.drill_detect(case), f"{case.case_id} ({case.category}) not detected"


@pytest.mark.xfail(strict=True, reason="PB14: entity index hidden in Plot.plot_id; no "
                   "automated detector. Review finding F-03 (manual review only).")
def test_pb14_entity_id_in_plot_id_detected():
    assert dd.drill_detect(BY_ID["PB14"])


def test_exam_rate_on_required_cases():
    req = [c for c in dd.CASES if c.required]
    rate = sum(bool(dd.drill_detect(c)) for c in req) / len(req)
    assert rate >= 0.8, f"drill found {rate:.0%} of required planted bugs"


def test_existing_scanner_still_catches_plain_truth_import():
    assert dd.scan_tree_detect(BY_ID["PB01"])


def test_overlay_detector_finds_both_constructors():
    hits = [v for v in dd.extended_truth_scan(dd.CASES_ROOT) if "pb13_" in v]
    assert any("model_construct" in v for v in hits)
    assert any("model_validate" in v for v in hits)


def test_rng_detector_finds_unseeded_and_global():
    hits = [v for v in dd.unseeded_rng_scan(dd.CASES_ROOT) if "pb15_" in v]
    assert any("default_rng without seed" in v for v in hits)
    assert any("random.seed" in v for v in hits)


# ---------------- controls: detectors must not fire on correct code ----------------


def test_oracles_pass_reference_implementations():
    assert dd.oracle_scenario_split(ref.split_by_scenario) == []
    assert dd.oracle_kth_split(ref.split_kth_by_recording) == []
    assert dd.oracle_azimuth(ref.centroid_to_plot) == []
    assert dd.oracle_lead_time(ref.lead_time_s) == []
    assert dd.oracle_nan_metric(ref.mean_ade_m) == []
    assert dd.oracle_demo_pick(ref.pick_demo_spectrogram) == []
    assert dd.oracle_frame_output(ref.render_frame) == []


# Known, accepted global-seed sites. Each entry is a deliberate exception to
# CLAUDE.md rule 5 ("pass a Generator explicitly; no global seeds"), with the
# reason it is accepted. Nothing may be added here without that reason; the
# right fix is always to pass a Generator instead.
#
# - `classify/visual_trainer.py`: seeds `np.random` so the torch DataLoader
#   shuffle order of experiment **E-visual-v1** stays reproducible. The model
#   is frozen (`models/visual_classifier_v1.pth`); changing the seeding would
#   change the shuffle and therefore the weights, so the line is kept rather
#   than corrected. The v2 trainer (T-6-21) seeds only torch and must not add
#   a new entry here. Found by this drill on 2026-12-02, the day it was merged
#   to main; reported to `classifier-ml` in T-6-21.
ACCEPTED_GLOBAL_SEED_SITES = (
    "classify/visual_trainer.py:273: np.random.seed (global state)",
)


def _global_seed_hits() -> list[str]:
    """Scanner hits with the path separator normalized, so the allowlist below
    reads the same on Windows and POSIX."""
    return [h.replace("\\", "/") for h in dd.unseeded_rng_scan(dd.SRC_ROOT)]


def _unexpected_global_seeds() -> list[str]:
    return [
        h for h in _global_seed_hits() if not any(h.endswith(a) for a in ACCEPTED_GLOBAL_SEED_SITES)
    ]


def test_static_detectors_silent_on_source_tree():
    assert dd.SRC_ROOT.is_dir()
    assert dd.extended_truth_scan(dd.SRC_ROOT) == []
    assert dd.banned_import_scan(dd.SRC_ROOT) == []
    assert _unexpected_global_seeds() == []
    assert dd.truth_field_subclass_scan(dd.SRC_ROOT) == []


def test_accepted_global_seed_sites_are_still_real():
    """The allowlist above must never outlive the code it excuses: if the line
    is fixed or moved, this test fails and the entry has to be removed."""
    hits = _global_seed_hits()
    for accepted in ACCEPTED_GLOBAL_SEED_SITES:
        assert any(h.endswith(accepted) for h in hits), (
            f"allowlisted global-seed site no longer present: {accepted}; "
            "remove it from ACCEPTED_GLOBAL_SEED_SITES"
        )


def _case_ids(hits: list[str]) -> list[str]:
    return sorted(c.case_id for c in dd.CASES if any(str(c.path) in h for h in hits))


def test_static_detectors_fire_only_on_their_own_fixture():
    root = dd.CASES_ROOT
    assert _case_ids(dd.extended_truth_scan(root)) == [
        "PB10", "PB11", "PB12", "PB13", "PB17", "PB18", "PB19"]
    assert _case_ids(dd.banned_import_scan(root)) == ["PB08"]
    assert _case_ids(dd.unseeded_rng_scan(root)) == ["PB15"]
    assert _case_ids(dd.truth_field_subclass_scan(root)) == ["PB07", "PB16"]


def test_repository_declares_no_ultralytics_dependency():
    assert dd.banned_dependency_scan() == []


# ---------------- evidence for contract gaps (strict xfail) ----------------


@pytest.mark.skipif(CONTRACTS_VERSION == "0.2.0", reason="base before T-0-02c: the "
                    "subclass guard (F-02 fix) is not present in contracts 0.2.0")
def test_boundary_subclass_rejected_by_contract():
    """F-02 closed by T-0-02c: defining PB07's truth-carrying subclass raises."""
    pb07 = dd.load_module(BY_ID["PB07"].path, "_qa_planted_pb07_evidence")
    with pytest.raises(TypeError):
        pb07.define_annotated_frame()


@pytest.mark.xfail(strict=True, reason="N-01 (T-0-02c review): a mixin whose "
                   "__init_subclass__ skips super() bypasses the runtime subclass guard")
def test_mixin_cannot_bypass_subclass_guard():
    pb16 = dd.load_module(BY_ID["PB16"].path, "_qa_planted_pb16_evidence")
    with pytest.raises(TypeError):
        pb16.define_smuggler()


@pytest.mark.xfail(strict=True, reason="F-04: RadarFrame accepts a NaN image and NaN t_s")
def test_radar_frame_rejects_nan():
    with pytest.raises(ValidationError):
        RadarFrame(scan_id=0, t_s=float("nan"), image=np.full((2, 2), np.nan), scale="db",
                   range_axis_m=np.arange(2.0), azimuth_axis_rad=np.array([-0.01, 0.01]),
                   range_cell_m=1.0, azimuth_cell_rad=0.02, noise_floor=1.0,
                   radar_config_ref="r")
