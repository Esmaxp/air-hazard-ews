"""The live Track P radar source: determinism, monotonic time, the alarm's frozen threshold,
and that nothing in the target list comes from truth.

These tests build their own operating-point file in `tmp_path` so they do not depend on the
committed one; one test checks the committed file separately.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from airews.eval.radar_live_source import (
    OPERATING_POINT_PATH,
    LiveRadarConfig,
    LiveRadarSource,
    OperatingPointError,
    generator_physics_hash,
    load_operating_point,
)
from airews.stream.radar_source import snapshot_to_wire

TIERS = {"advisory": 60.0, "caution": 30.0, "warning": 10.0}


# The experiment whose frozen point the demo ships with. This is pinned on PURPOSE, so that a
# file swapped in by accident fails loudly; changing it is a deliberate edit alongside a
# re-freeze. 2026-12-05: E1-radar-centre (2 Hz) -> E1-radar-5hz (rate change) ->
# E1-radar-5hz-fine (the finer grid, which recovered recall 0.619 -> 0.714 and median lead
# 8.6 -> 10.7 s at the same measured 0.00 false alerts/h).
# The run the committed operating point must come from. Updated deliberately, as a checkpoint:
# re-freezing from a different run is exactly the kind of change that should not pass unnoticed.
# 2026-12-05: E1-radar-5hz-fine -> E1-radar-heli (ADR-011 added a fourth entity class, so the
# three-class measurement no longer describes the generator) -> E1-radar-heli-fine (the same
# measurement on the fine threshold grid the incumbent had used, which recovered the 2.1 s of
# median lead the coarse grid had cost).
EXPECTED_OP_EXPERIMENT = "E1-radar-heli-fine"
# The data rate the demo runs at. Changing it is never a one-line edit: the hysteresis is
# counted in SCANS, so a new rate needs its own E1 run and a re-freeze, which the source's
# guard enforces. Pinned here so a casual change to the default fails a test rather than
# silently shipping an alarm nobody measured.
EXPECTED_SCAN_PERIOD_S = 0.2


def _op(cfg: LiveRadarConfig, p_raise: float = 0.02, **over) -> dict:
    op = {
        "experiment_id": "E1-radar-centre-test",
        # Recorded by default, so a fixture matches whatever rate the source runs at. A test
        # that wants the legacy "no scan_hz key" case removes it explicitly.
        "scan_hz": cfg.scan_hz,
        "scenario_set_id": cfg.scenarios.set_id,
        "scenario_set_hash": cfg.scenarios.config_hash(),
        "p_raise": p_raise,
        "p_clear": 0.6 * p_raise,
        "k_raise": {"advisory": 2, "caution": 2, "warning": 1},
        "tier_horizons_s": TIERS,
        "measured": {"false_alerts_per_hour": 0.0},
        # Required since ADR-011. The fixture records the hash of the generator it is running
        # against, so these tests pass on any generator; a test that wants the mismatch case
        # overrides it explicitly.
        "generator_physics_hash": generator_physics_hash(),
    }
    op.update(over)
    return op


def _write(tmp_path: Path, payload: dict) -> Path:
    p = Path(tmp_path) / "demo_operating_point.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def _source(tmp_path: Path, cfg: LiveRadarConfig | None = None, **op_over) -> LiveRadarSource:
    """A live source with a temp operating point and NO class model.

    The class model path is pinned at a file that does not exist on purpose: otherwise every
    test in this module would start behaving differently the moment somebody froze a classifier
    into `configs/radar/`, which is a config file, not a fixture. Naming is covered by
    `tests/unit/test_radar_class_wiring.py`, which supplies its own model.
    """
    cfg = cfg or LiveRadarConfig()
    return LiveRadarSource(
        cfg,
        _write(tmp_path, _op(cfg, **op_over)),
        class_model_path=tmp_path / "no_class_model.json",
    )


# ------------------------------------------------------------------ operating point guards


def test_a_missing_operating_point_is_a_loud_error_not_a_default(tmp_path):
    with pytest.raises(OperatingPointError) as exc:
        load_operating_point(tmp_path / "nope.json")
    assert "measured threshold" in str(exc.value)


def test_an_incomplete_operating_point_is_rejected(tmp_path):
    # The physics hash is checked first and has its own message (see the test below), so a
    # file missing other keys has to carry it to reach the "missing keys" branch.
    op = {"p_raise": 0.02, "generator_physics_hash": generator_physics_hash()}
    with pytest.raises(OperatingPointError, match="missing keys"):
        load_operating_point(_write(tmp_path, op))


def test_a_threshold_frozen_on_another_geometry_is_refused(tmp_path):
    cfg = LiveRadarConfig()
    bad = _op(cfg, scenario_set_hash="0" * 64, scenario_set_id="some-other-set")
    with pytest.raises(OperatingPointError, match="different scenario set"):
        LiveRadarSource(cfg, _write(tmp_path, bad), class_model_path=tmp_path / "none.json")


# ------------------------------------- the scan rate, which the geometry hash cannot cover


def test_a_threshold_frozen_at_another_scan_rate_is_refused(tmp_path):
    """The hole this closes: `scenario_set_hash` covers the geometry but NOT the scan rate,
    because `ScenarioSetConfig` has no `scan_hz`. Every hysteresis window in the pipeline is
    counted in SCANS (k_raise, m_clean, min_hold_scans, n_hits_to_confirm), so at another rate
    the same counts mean a different alarm - and until 2026-12-05 that passed silently."""
    cfg = LiveRadarConfig(scan_hz=5.0)
    frozen_at_2hz = _op(cfg, scan_hz=2.0)  # geometry matches, rate does not
    with pytest.raises(OperatingPointError, match="different scan rate") as exc:
        LiveRadarSource(
            cfg, _write(tmp_path, frozen_at_2hz), class_model_path=tmp_path / "none.json"
        )
    assert "file says 2.0 Hz" in str(exc.value) and "5.0 Hz" in str(exc.value)
    assert "counted in SCANS" in str(exc.value)


def test_a_file_without_a_scan_rate_is_assumed_to_be_the_2hz_run(tmp_path):
    """Files frozen before 2026-12-05 record no `scan_hz`. That is not "unknown, carry on":
    it is E1-radar-centre, whose final.json records config.scan_hz = 2.0."""
    at_2hz = LiveRadarConfig(scan_hz=2.0)
    legacy = _op(at_2hz)
    del legacy["scan_hz"]  # as every file frozen before 2026-12-05 looks
    src = LiveRadarSource(at_2hz, _write(tmp_path, legacy), class_model_path=tmp_path / "none.json")
    assert src.operating_point_scan_hz == 2.0

    at_5hz = LiveRadarConfig(scan_hz=5.0)
    legacy5 = _op(at_5hz)
    del legacy5["scan_hz"]
    with pytest.raises(OperatingPointError, match="records no scan_hz, so assumed 2.0 Hz"):
        LiveRadarSource(at_5hz, _write(tmp_path, legacy5), class_model_path=tmp_path / "none.json")


def test_a_matching_scan_rate_is_accepted_and_recorded(tmp_path):
    cfg = LiveRadarConfig(scan_hz=5.0)
    src = LiveRadarSource(
        cfg, _write(tmp_path, _op(cfg, scan_hz=5.0)), class_model_path=tmp_path / "none.json"
    )
    assert src.operating_point_scan_hz == 5.0
    assert src.scan_period_s == pytest.approx(0.2)


def test_the_committed_operating_point_matches_the_default_scan_rate():
    """Whatever rate the demo runs at, the shipped file must have been frozen at it."""
    op = load_operating_point(OPERATING_POINT_PATH)
    cfg = LiveRadarConfig()
    assert float(op.get("scan_hz", 2.0)) == cfg.scan_hz


def test_the_committed_operating_point_matches_the_default_geometry():
    """The file the demo actually ships with must belong to the set the demo runs."""
    op = load_operating_point(OPERATING_POINT_PATH)
    assert op["scenario_set_hash"] == LiveRadarConfig().scenarios.config_hash()
    assert op["experiment_id"] == EXPECTED_OP_EXPERIMENT
    assert op["measured"]["false_alerts_per_hour"] is not None
    assert op["class_aware"] is False, "Track P has no classifier; the alarm must say so"
    assert op["data_role"].startswith("validation")


def test_ws_radar_live_default_sends_the_zone_and_the_frozen_operating_point():
    """The default demo path, end to end: /ws/radar with no `source` must be the live chain."""
    from fastapi.testclient import TestClient

    from airews.stream import app as app_mod

    with TestClient(app_mod.app).websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "start", "max_ticks": 2, "realtime": False, "record": False})
        started = ws.receive_json()
        assert started["type"] == "started" and started["mode"] == "live"
        assert started["alarms_enabled"] is True and started["is_simulation"] is True
        assert started["grid"]["azimuth_min_deg"] == -180.0
        assert started["zone"] == {"center_e_m": 0.0, "center_n_m": 0.0, "radius_m": 60.0}
        assert started["operating_point"]["experiment_id"] == EXPECTED_OP_EXPERIMENT
        assert started["scan_period_s"] == EXPECTED_SCAN_PERIOD_S
        # This path reads the REAL config directory, so the note must match whatever is frozen
        # there: the class-agnostic wording when no classifier is frozen, and the classifier's
        # own measured score when one is. Either way the note is never silent about provenance.
        if started.get("class_model") is None:
            assert "sınıf-bağımsız" in started["class_note"]
        else:
            assert "macro-F1" in started["class_note"]
            assert started["class_model"]["arm"] in ("baseline", "logreg")
            assert 0.0 <= started["class_model"]["measured"]["val_macro_f1"] <= 1.0
        snaps = [ws.receive_json() for _ in range(2)]
        assert all(s["type"] == "snapshot" and s["mode"] == "live" for s in snaps)
        assert [s["t_s"] for s in snaps] == [0.0, EXPECTED_SCAN_PERIOD_S]
        assert all(isinstance(s["alarms"], list) for s in snaps)
        # The developer payload (~35 kB of stage heatmaps) rides the rate the throttle asks
        # for; since 2026-12-05 that is every scan, so the images show the scan the blips on
        # screen came from (owner request). The rate itself is pinned in
        # test_web_radar_geometry.py::test_the_developer_panel_now_runs_in_step_with_the_radar.
        from airews.stream.app import radar_dev_every

        every = radar_dev_every(EXPECTED_SCAN_PERIOD_S)
        for i, snap in enumerate(snaps):
            if i % every == 0:
                assert snap["developer"]["image_size"] == [360, 200], f"tick {i}"
                # Counts per stage, so the mask images can be read as numbers too.
                cells = snap["developer"]["cells"]
                assert cells["total"] == 360 * 200
                assert cells["cfar"] >= cells["opened"] >= 0
                # The per-plot rows the panel is built around (2026-12-06). Their contents are
                # pinned against the stage arrays in tests/unit/test_dev_cutouts.py; here the
                # point is that the WIRE carries them on the same payload as the images.
                dev = snap["developer"]
                assert dev["grid"]["n_range"] == 200 and dev["grid"]["n_azimuth"] == 360
                assert dev["cutout_cells"] == 21
                assert dev["eliminated_cfar_cells"] <= cells["cfar"]
                assert dev["n_plots_total"] >= len(dev["plot_rows"])
                for row in dev["plot_rows"]:
                    assert set(row["cutouts"]) == {"power", "cfar", "opened", "closed"}
                    assert row["label"].startswith("T")
            else:
                assert "developer" not in snap, f"tick {i} must be throttled"
        assert snaps[0]["developer"], "the first tick always carries it"
        assert ws.receive_json()["type"] == "ended"


def test_no_threshold_is_hard_coded_in_the_live_source():
    """Every tier number must come from the frozen file, so the module may not spell one."""
    src = Path(__file__).resolve().parents[2] / "src" / "airews" / "eval" / "radar_live_source.py"
    text = src.read_text(encoding="utf-8")
    for forbidden in ("p_raise=0.", "p_clear=0.", "p_raise = 0.", "p_clear = 0."):
        assert forbidden not in text, f"{forbidden!r} is a threshold typed into the source"


# --------------------------------------------------------------------------- the geometry


def test_the_grid_is_the_full_360_degrees_and_the_zone_sits_on_the_radar(tmp_path):
    src = _source(tmp_path)
    assert math.isclose(src.grid.azimuth_min_deg, -180.0, abs_tol=1e-9)
    assert math.isclose(src.grid.azimuth_max_deg, 180.0, abs_tol=1e-9)
    assert src.grid.range_max_m == 1000.0, "E1's grid, not the demo 450 m calibration"
    assert (src.zone.center_e_m, src.zone.center_n_m) == (0.0, 0.0)
    assert src.zone.radius_m == 60.0
    assert src.scan_period_s == EXPECTED_SCAN_PERIOD_S


# ------------------------------------------------------------------------- determinism


def test_the_same_seed_and_scene_give_the_same_blips_twice(tmp_path):
    cfg = LiveRadarConfig()
    a = _source(tmp_path / "a", cfg)
    b = _source(tmp_path / "b", cfg)
    # Step by the source's OWN period, and measure 3 seconds of chain rather than 6 scans:
    # confirmation is scan-counted, so a fixed scan count means a different wall-clock test
    # at a different rate.
    period = a.scan_period_s
    for k in range(round(3.0 / period) + 1):
        t = k * period
        sa, sb = a.snapshot(t), b.snapshot(t)
        assert sa == sb, f"scan {k} differs between two identical sources"
    assert a.snapshot(3.0).targets, "the chain must actually produce targets to compare"


def test_a_different_first_scene_index_gives_a_different_scene(tmp_path):
    cfg0 = LiveRadarConfig()
    cfg7 = LiveRadarConfig(first_scene_index=7)
    s0 = _source(tmp_path / "a", cfg0).snapshot(0.0)
    s7 = _source(tmp_path / "b", cfg7).snapshot(0.0)
    assert s0.scene_id != s7.scene_id
    assert s0.scene_id == "P2-radar-centre-v1-0000"
    assert s7.scene_id == "P2-radar-centre-v1-0007"


def test_session_time_must_not_go_backwards(tmp_path):
    src = _source(tmp_path)
    src.snapshot(0.0)
    src.snapshot(0.5)
    with pytest.raises(ValueError, match="must not go backwards"):
        src.snapshot(0.4)


def test_the_scene_rotates_so_targets_do_not_ping_pong_forever(tmp_path):
    """A new scenario every `duration_s`: a fresh bearing, family and target count."""
    cfg = LiveRadarConfig()
    src = _source(tmp_path, cfg)
    first = src.snapshot(0.0).scene_id
    same = src.snapshot(cfg.scenarios.duration_s - 0.5).scene_id
    nxt = src.snapshot(cfg.scenarios.duration_s).scene_id
    assert first == same != nxt
    assert nxt == "P2-radar-centre-v1-0001"


# --------------------------------------------------------------------------- truth firewall


def test_the_target_list_comes_from_tracks_and_carries_no_truth(tmp_path):
    src = _source(tmp_path)
    for k in range(round(3.0 / src.scan_period_s) + 1):
        snap = src.snapshot(k * src.scan_period_s)
    wire = snapshot_to_wire(src, snap)
    blob = json.dumps(wire)
    assert snap.targets, "expected the tracker to report something within 3 s of chain"
    assert "entity_id" not in blob and '"e0"' not in blob and '"e1"' not in blob
    # A name may now appear (E-radar-class-v1), and `_source` builds this fixture WITHOUT a
    # class model, so here nothing may claim to know what a target is. What must hold in both
    # worlds is that a name never comes from the scenario: the only permitted provenances are
    # "none" (no opinion) and "kinematic" (a classifier on tracker output). "scenario" would
    # mean truth reached the wire, which is what this test exists to prevent.
    assert {t.cls for t in snap.targets} == {"unknown"}
    assert {t.class_source for t in snap.targets} == {"none"}
    assert "scenario" not in {t.class_source for t in snap.targets}
    assert wire["alarms_enabled"] is True


def test_only_the_developer_view_shows_truth(tmp_path):
    src = _source(tmp_path)
    src.snapshot(0.0)
    dev = src.developer_view(0.0)
    assert dev is not None and "truth" in dev
    assert all({"cls", "range_m", "azimuth_deg"} == set(t) for t in dev["truth"])
    assert set(dev["images"]) == {"power_db", "cfar_mask", "opened", "closed"}
    assert dev["images"]["power_db"].startswith("data:image/jpeg;base64,")
    assert dev["images"]["cfar_mask"].startswith("data:image/png;base64,")
    assert dev["image_size"] == [360, 200], "grid resolution, scaled by the page not the server"


def test_the_developer_view_reports_the_scan_that_was_just_shown(tmp_path):
    """It must not re-render: a second render would show a different noise draw."""
    src = _source(tmp_path)
    src.snapshot(0.0)
    a = src.developer_view(0.0)
    b = src.developer_view(0.0)
    assert a == b


def test_no_developer_view_before_the_first_scan(tmp_path):
    assert _source(tmp_path).developer_view(0.0) is None


# -------------------------------------------------------------------------------- alarms


def test_tentative_tracks_are_never_forecast_or_alarmed(tmp_path):
    """Detection gates the alarm: only confirmed/coasting tracks reach the risk engine."""
    src = _source(tmp_path, p_raise=0.001)
    for k in range(10):
        snap = src.snapshot(k * 0.5)
        shown = {t.no for t in snap.targets}
        assert {a.target_no for a in snap.alarms} <= shown
        assert all(t.status in ("confirmed", "coasting") for t in snap.targets)


@pytest.mark.slow
def test_an_alarm_is_class_agnostic_and_says_so(tmp_path):
    """On an S4 (intrusion) scene the chain must raise, and the alarm must stay unnamed."""
    from airews.scenario.generate import generate_scenario

    base = LiveRadarConfig()
    scene = next(
        i
        for i in range(20)
        if generate_scenario(i, base.scenarios).spec.family == "S4"  # first intrusion scene
    )
    cfg = LiveRadarConfig(first_scene_index=scene)
    src = _source(tmp_path, cfg, p_raise=0.001)
    found = None
    for k in range(110):  # 55 s of a 60 s scene
        snap = src.snapshot(k * 0.5)
        if snap.alarms:
            found = snap
            break
    assert found is not None, f"S4 scene {scene} raised nothing in 55 s at p_raise 0.001"
    a = found.alarms[0]
    assert a.cls == "unknown" and a.class_source == "none"
    assert a.level in ("advisory", "caution", "warning")
    assert a.p_event >= 0.001
    assert a.range_m >= 0.0


def test_a_threshold_frozen_on_another_generator_is_refused(tmp_path):
    """ADR-011 added a fourth entity class, which changes every scenario while leaving
    `scenario_set_hash` equal: that hash covers the config dataclass, not the kinematics table.
    A false-alert rate measured on traffic without helicopters must not be printed beside an
    alarm raised over traffic with them."""
    path = _write(tmp_path, _op(LiveRadarConfig(), generator_physics_hash="0" * 64))
    with pytest.raises(OperatingPointError, match="different generator"):
        LiveRadarSource(LiveRadarConfig(), path, class_model_path=tmp_path / "none.json")


def test_a_threshold_frozen_before_the_field_existed_is_refused_with_its_reason(tmp_path):
    """Absent is not "unchecked" here, unlike the class model: a file with no such field was
    frozen before the field existed, i.e. on another generator."""
    op = _op(LiveRadarConfig())
    del op["generator_physics_hash"]
    with pytest.raises(OperatingPointError, match="frozen on a different generator"):
        load_operating_point(_write(tmp_path, op))
