"""Radar tab: the target-source adapter, the simulated scenario source and /ws/radar."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from airews.eval.radar_scenario_source import DEFAULT_SCENARIO, ScenarioRadarSource
from airews.stream import app as app_mod
from airews.stream.radar_source import RadarTargetSource, snapshot_to_wire

CLASSES = {"airplane", "helicopter", "drone", "bird", "unknown"}


def test_scenario_has_five_targets_covering_all_classes_stated_by_the_scenario():
    src = ScenarioRadarSource(DEFAULT_SCENARIO)
    targets = src.snapshot(0.0).targets
    assert [t.no for t in targets] == [1, 2, 3, 4, 5]
    assert {t.cls for t in targets} == CLASSES
    assert {t.class_source for t in targets} == {"scenario"}, "class must not look radar-detected"
    assert src.is_simulation is True


def test_targets_move_stay_in_the_grid_and_speed_matches_velocity():
    src = ScenarioRadarSource(DEFAULT_SCENARIO)
    g = src.grid
    first = {t.no: t for t in src.snapshot(0.0).targets}
    moved = 0
    for k in range(0, 1200):  # 120 s: several ping-pong reversals
        for t in src.snapshot(k / 10).targets:
            assert 0 < t.range_m <= g.range_max_m
            assert g.azimuth_min_deg <= t.azimuth_deg <= g.azimuth_max_deg
            assert math.isclose(math.hypot(t.vx_mps, t.vy_mps), t.speed_mps, rel_tol=1e-9)
            moved += abs(t.range_m - first[t.no].range_m) > 1.0
    assert moved > 0


def test_position_follows_the_scenario_json_motion():
    src = ScenarioRadarSource(DEFAULT_SCENARIO)
    # target 3 starts at waypoint a = (250 m, -10 deg) and heads to b = (400 m, +15 deg)
    t0 = {t.no: t for t in src.snapshot(0.0).targets}[3]
    assert math.isclose(t0.range_m, 250.0, abs_tol=1e-6)
    assert math.isclose(t0.azimuth_deg, -10.0, abs_tol=1e-6)
    t1 = {t.no: t for t in src.snapshot(5.0).targets}[3]
    assert t1.azimuth_deg > t0.azimuth_deg, "moves towards +15 deg"


def test_wire_snapshot_of_the_scripted_source_never_carries_alarms():
    """The tab raises alarms now (ADR-010 amendment), but only from the LIVE source.

    The scripted scenario source states its classes and perceives nothing, so it must
    declare `alarms_enabled` false and send an empty alarm list, never a populated one.
    """
    src = ScenarioRadarSource(DEFAULT_SCENARIO)
    wire = snapshot_to_wire(src, src.snapshot(1.0))
    assert wire["is_simulation"] is True and wire["alarms_enabled"] is False
    assert wire["alarms"] == []
    assert wire["mode"] == "live"
    assert {t["class_source"] for t in wire["targets"]} == {"scenario"}


def test_scenario_source_satisfies_the_adapter_interface():
    src: RadarTargetSource = ScenarioRadarSource(DEFAULT_SCENARIO)
    assert hasattr(src, "snapshot") and hasattr(src, "developer_view") and hasattr(src, "grid")


def test_developer_view_runs_the_cfar_chain_and_reports_which_targets_it_found():
    dev = ScenarioRadarSource(DEFAULT_SCENARIO).developer_view(10.0)
    assert dev is not None
    assert set(dev["images"]) == {"power_db", "cfar_mask", "opened", "closed"}
    assert all(v.startswith("data:image/png;base64,") for v in dev["images"].values())
    assert set(dev["found_by_chain"]) == {"1", "2", "3", "4", "5"}
    assert dev["found_by_chain"]["1"] is True, (
        "the strong aircraft target is within the chain's reach"
    )
    assert dev["found_by_chain"]["5"] is False, (
        "a drone-RCS target at ~490 m is beyond the documented limit"
    )


def test_ws_radar_streams_snapshots_and_states_it_is_a_simulation(monkeypatch):
    client = TestClient(app_mod.app)
    with client.websocket_connect("/ws/radar") as ws:
        ws.send_json(
            {
                "type": "start",
                "source": "scenario",
                "record": False,
                "max_ticks": 6,
                "realtime": False,
            }
        )
        started = ws.receive_json()
        assert started["type"] == "started" and started["is_simulation"] is True
        assert started["alarms_enabled"] is False and started["grid"]["range_max_m"] == 1000.0
        snaps = [ws.receive_json() for _ in range(6)]
        assert all(s["type"] == "snapshot" and s["alarms_enabled"] is False for s in snaps)
        assert [t["no"] for t in snaps[0]["targets"]] == [1, 2, 3, 4, 5]
        assert snaps[0].get("developer") and "developer" not in snaps[1], (
            "dev view only every 5th tick"
        )
        assert snaps[5]["developer"] is not None
        assert ws.receive_json()["type"] == "ended"


def test_the_adapter_factory_is_the_only_seam_to_swap(monkeypatch):
    class Fake:
        name = "fake real radar"
        is_simulation = False
        grid = ScenarioRadarSource(DEFAULT_SCENARIO).grid

        def snapshot(self, t_s):
            return ScenarioRadarSource(DEFAULT_SCENARIO).snapshot(t_s)

        def developer_view(self, t_s):
            return None

    monkeypatch.setattr(app_mod, "make_radar_source", lambda kind="live": Fake())
    with TestClient(app_mod.app).websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "start", "max_ticks": 1, "realtime": False, "record": False})
        assert ws.receive_json()["source_name"] == "fake real radar"
        snap = ws.receive_json()
        assert snap["is_simulation"] is False and snap["alarms_enabled"] is False
