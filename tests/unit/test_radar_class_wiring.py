"""The class on the radar tab: where it may come from, and what it may not touch.

The load-bearing test here is `test_naming_targets_changes_no_alarm`. The tab's alarm rate was
measured on a class-agnostic chain (`experiments/E1-radar-5hz-fine`, 0.00 false alerts/h over
2.283 benign hours) and that number is printed on screen beside the alarm. If a class ever
reached the risk engine, the printed number would quietly stop describing the running system -
CLAUDE.md rule 7, and the pre-registration's own fence. So it is asserted, not intended.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from airews.eval.radar_live_source import (
    CLASS_MODEL_PATH,
    ClassModelError,
    LiveRadarConfig,
    LiveRadarSource,
    generator_physics_hash,
    load_class_model,
)

TICKS = 24  # enough scans for tracks to confirm, be named, and in some scenes to alarm


def _op_path(tmp_path: Path) -> Path:
    """A valid operating point in a temp dir.

    These tests must not read `configs/radar/demo_operating_point.json`: that file is a frozen
    artefact, and between a generator change and its re-freeze it is deliberately invalid (the
    source refuses it, ADR-011). A test of the classifier should fail for classifier reasons.
    """
    cfg = LiveRadarConfig()
    payload = {
        "experiment_id": "E1-class-wiring-test",
        "scan_hz": cfg.scan_hz,
        "scenario_set_id": cfg.scenarios.set_id,
        "scenario_set_hash": cfg.scenarios.config_hash(),
        "generator_physics_hash": generator_physics_hash(),
        "p_raise": 0.02,
        "p_clear": 0.012,
        "k_raise": {"advisory": 2, "caution": 2, "warning": 1},
        "tier_horizons_s": {"advisory": 60.0, "caution": 30.0, "warning": 10.0},
        "measured": {"false_alerts_per_hour": 0.0},
    }
    path = tmp_path / "demo_operating_point.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_model(path: Path, *, set_hash: str, min_observations: int = 2) -> Path:
    path.write_text(
        json.dumps(
            {
                "experiment_id": "E-test-class",
                "arm": "baseline",
                "min_observations": min_observations,
                "scenario_set_hash": set_hash,
                "measured": {"val_macro_f1": 0.5},
                "baseline_config": {},  # BaselineConfig defaults
            }
        ),
        encoding="utf-8",
    )
    return path


def _demo_set_hash() -> str:
    return LiveRadarConfig().scenarios.config_hash()


def test_no_file_means_no_class_and_the_tab_still_runs(tmp_path):
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=tmp_path / "absent.json",
    )
    assert src.class_model is None
    assert "sınıf-bağımsız" in src.class_note.lower() or "algılanmıyor" in src.class_note
    snap = src.snapshot(0.0)
    assert all(t.cls == "unknown" and t.class_source == "none" for t in snap.targets)
    # A missing class model must not be confused with a missing operating point: the alarm
    # machinery is untouched by it.
    assert src.alarms_enabled is True


def test_a_model_measured_on_another_geometry_is_refused(tmp_path):
    """Two features are geometric, so a classifier does not travel between scenario sets."""
    path = _write_model(tmp_path / "m.json", set_hash="0" * 64)
    with pytest.raises(ClassModelError, match="different scenario set"):
        LiveRadarSource(
            operating_point_path=_op_path(tmp_path),
            class_model_path=path,
        )


def test_an_incomplete_model_file_raises_instead_of_being_half_used(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"arm": "baseline"}), encoding="utf-8")
    with pytest.raises(ClassModelError, match="missing keys"):
        load_class_model(path)


def test_an_unknown_arm_raises(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps(
            {
                "experiment_id": "E",
                "arm": "transformer",
                "min_observations": 2,
                "scenario_set_hash": "x",
                "measured": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ClassModelError, match="unknown arm"):
        load_class_model(path)


def test_named_targets_carry_their_provenance_and_their_evidence(tmp_path):
    path = _write_model(tmp_path / "m.json", set_hash=_demo_set_hash())
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=path,
    )
    named = []
    for tick in range(TICKS):
        for t in src.snapshot(tick * src.scan_period_s).targets:
            if t.class_source != "none":
                named.append(t)
    assert named, "no target was ever named in 24 scans - the wiring is not reaching the table"
    for t in named:
        assert t.class_source == "kinematic"  # never "classifier" (reserved for micro-Doppler)
        # Four wire names since ADR-011; "manned" is gone and only appears in older
        # recordings, which the page still translates.
        assert t.cls in {"drone", "bird", "helicopter", "airplane"}
        assert t.class_confidence is not None and 0.0 <= t.class_confidence <= 1.0
        # A name with no stated evidence is exactly what this project does not display.
        assert t.class_n_obs is not None and t.class_n_obs >= 2


def test_a_target_is_not_named_before_the_gate_opens(tmp_path):
    """min_observations is honoured live, not only in the experiment."""
    path = _write_model(tmp_path / "m.json", set_hash=_demo_set_hash(), min_observations=99)
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=path,
    )
    for tick in range(TICKS):
        for t in src.snapshot(tick * src.scan_period_s).targets:
            assert t.cls == "unknown" and t.class_source == "none"
            assert t.class_confidence is None


def test_naming_targets_changes_no_alarm(tmp_path):
    """The class is a display. Same seeds, same scans: the alarm stream must be identical."""
    path = _write_model(tmp_path / "m.json", set_hash=_demo_set_hash())
    with_class = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=path,
    )
    without = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=tmp_path / "absent.json",
    )

    def alarm_rows(src):
        rows = []
        for tick in range(TICKS):
            for a in src.snapshot(tick * src.scan_period_s).alarms:
                d = asdict(a)
                # The name travels on the alarm for the record; everything that DECIDED it
                # must match. Dropping the two class fields is the whole point of the test.
                d.pop("cls"), d.pop("class_source")
                rows.append((tick, d))
        return rows

    a_with, a_without = alarm_rows(with_class), alarm_rows(without)
    assert a_with == a_without
    # And the kinematics on the target list must be untouched too, not just the alarms.
    assert [
        (t.no, round(t.range_m, 6), round(t.speed_mps, 6))
        for t in with_class.snapshot(TICKS * with_class.scan_period_s).targets
    ] == [
        (t.no, round(t.range_m, 6), round(t.speed_mps, 6))
        for t in without.snapshot(TICKS * without.scan_period_s).targets
    ]


@pytest.mark.skipif(not CLASS_MODEL_PATH.is_file(), reason="no class model is frozen")
def test_the_frozen_model_in_the_repository_fits_the_demo_geometry():
    """If a model is frozen here, the demo must be able to start with it."""
    src = LiveRadarSource()
    assert src.class_model is not None
    assert src.class_model["scenario_set_hash"] == _demo_set_hash()
    m = src.class_model["measured"]
    assert 0.0 <= m["val_macro_f1"] <= 1.0
    # The note the page prints must name the experiment, so no number is anonymous on screen.
    assert src.class_model["experiment_id"] in src.class_note or "macro-F1" in src.class_note


def test_a_model_frozen_against_another_generator_physics_table_is_refused(tmp_path):
    """The set hash does not cover `_CLASS_KINEMATICS`, so this field does.

    Without it, adding a helicopter class to the generator - or widening drone speed - would
    change every scenario while leaving `scenario_set_hash` equal, and the frozen classifier
    would go on being accepted over data it was never scored on.
    """
    import json as _json

    from airews.eval.radar_live_source import generator_physics_hash

    path = _write_model(tmp_path / "m.json", set_hash=_demo_set_hash())
    data = _json.loads(path.read_text(encoding="utf-8"))
    data["generator_physics_hash"] = "f" * 64
    path.write_text(_json.dumps(data), encoding="utf-8")
    with pytest.raises(ClassModelError, match="different generator"):
        LiveRadarSource(
            operating_point_path=_op_path(tmp_path),
            class_model_path=path,
        )

    # ... and the real table's hash is accepted.
    data["generator_physics_hash"] = generator_physics_hash()
    path.write_text(_json.dumps(data), encoding="utf-8")
    assert LiveRadarSource(
     operating_point_path=_op_path(tmp_path),
     class_model_path=path,
 ).class_model is not None


def test_a_model_frozen_before_the_physics_field_existed_still_loads(tmp_path):
    """Backward compatible on purpose: absent means unchecked, not invalid."""
    path = _write_model(tmp_path / "m.json", set_hash=_demo_set_hash())
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=path,
    )
    assert src.class_model is not None
    assert src.class_model.get("generator_physics_hash") is None


def _logreg_model_file(path: Path, *, set_hash: str) -> Path:
    """A frozen *learned* class model, as E-radar-class-v2's freezer writes one.

    The coefficients here are trivial (one class gets a positive intercept) because what this
    test checks is the **loading path**: until E-radar-class-v2 the `arm: "logreg"` branch of
    `_build_classifier` had never run outside its own unit test, so nothing proved the demo
    could serve a learned model at all. `FrozenLinearModel`'s numerical fidelity is pinned
    separately in `test_radar_online.py` against the real scikit-learn pipeline.
    """
    import json as _json

    from airews.classify.radar_kinematic import FEATURE_NAMES, RADAR_CLASSES

    n_cols = len(FEATURE_NAMES) + 1
    classes = list(RADAR_CLASSES)
    path.write_text(
        _json.dumps(
            {
                "experiment_id": "E-test-logreg",
                "arm": "logreg",
                "min_observations": 2,
                "scenario_set_hash": set_hash,
                "measured": {"val_macro_f1": 0.9},
                "classes": classes,
                "linear_model": {
                    "classes": classes,
                    "feature_names": list(FEATURE_NAMES),
                    "medians": [0.0] * n_cols,
                    "mean": [0.0] * n_cols,
                    "scale": [1.0] * n_cols,
                    "coef": [[0.0] * n_cols for _ in classes],
                    # drone wins every input: the point is that a learned arm LOADS and names.
                    "intercept": [5.0 if c == "drone" else 0.0 for c in classes],
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_a_frozen_learned_arm_loads_and_names_targets(tmp_path):
    path = _logreg_model_file(tmp_path / "m.json", set_hash=_demo_set_hash())
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp_path),
        class_model_path=path,
    )
    assert src.class_model["arm"] == "logreg"
    # The note names the arm in Turkish, not by its internal key: asserting "logreg" would
    # pass on the experiment id alone ("E-test-logreg"), which is how a test keeps passing
    # while the thing it checks has gone.
    assert "lojistik regresyon" in src.class_note
    assert "E-test-logreg" in src.class_note
    named = [
        t
        for tick in range(TICKS)
        for t in src.snapshot(tick * src.scan_period_s).targets
        if t.class_source != "none"
    ]
    assert named, "a learned arm must reach the target list, not just load"
    assert {t.cls for t in named} == {"drone"}  # the fabricated model says drone for everything
    assert all(t.class_confidence is not None and t.class_confidence > 0.9 for t in named)


def test_a_learned_arm_without_its_numbers_is_refused(tmp_path):
    """The v1 freezer refused to invent a pipeline; the loader must refuse a file missing one."""
    import json as _json

    path = _logreg_model_file(tmp_path / "m.json", set_hash=_demo_set_hash())
    data = _json.loads(path.read_text(encoding="utf-8"))
    del data["linear_model"]
    path.write_text(_json.dumps(data), encoding="utf-8")
    with pytest.raises(KeyError):
        LiveRadarSource(operating_point_path=_op_path(tmp_path), class_model_path=path)
