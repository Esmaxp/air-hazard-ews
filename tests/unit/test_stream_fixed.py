"""Fixed-camera session and websocket: events, snapshots, false alarms, legacy off by default."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from airews.stream import app as app_mod
from airews.stream.fixed_session import FixedSession
from airews.stream.zone import ZonePolygon
from tests.unit._video_test_helpers import write_moving_blob_clip


class FakeDetector:
    experiment_id, config_hash, score_threshold = "fake", "0" * 64, 0.7

    def __init__(self, cls="drone"):
        self.cls = cls

    def detect(self, rgb):
        h, w = rgb.shape[:2]
        return [(w * 0.4, h * 0.4, w * 0.1, h * 0.1, self.cls, 0.9)]


def _clip(tmp_path: Path) -> Path:
    p = tmp_path / "c.mp4"
    write_moving_blob_clip(p, n_frames=60, width=160, height=120, moving=True, fps=10.0)
    return p


def _zone():
    return ZonePolygon(points_xy_px=((0.0, 0.0), (160.0, 0.0), (160.0, 120.0), (0.0, 120.0)))


def test_drone_in_zone_gives_uyari_then_alarm_with_snapshots(tmp_path):
    s = FixedSession(
        _clip(tmp_path),
        _zone(),
        realtime=False,
        detector=FakeDetector(),
        snapshot_root=tmp_path / "snap",
    )
    events = [e for m in s.run() for e in m["events_new"]]
    assert [e["level"] for e in events] == ["UYARI", "ALARM"]
    for e in events:
        assert (tmp_path / "snap" / e["snapshot"]).is_file()
    assert s.mark_false_alarm(events[-1]["event_id"]) and s.engine.events[-1].false_alarm


def test_bird_never_alarms_control_arm(tmp_path):
    s = FixedSession(
        _clip(tmp_path),
        _zone(),
        realtime=False,
        detector=FakeDetector("bird"),
        snapshot_root=tmp_path / "snap",
    )
    levels = {e["level"] for m in s.run() for e in m["events_new"]}
    assert levels == {"BİLGİ"}


def test_websocket_streams_events_and_the_page_is_the_fixed_ui(tmp_path, monkeypatch):
    clip = _clip(tmp_path)
    monkeypatch.setattr(
        app_mod,
        "FixedSession",
        lambda path, zone, realtime: FixedSession(
            path, zone, realtime=False, detector=FakeDetector(), snapshot_root=tmp_path / "snap"
        ),
    )
    client = TestClient(app_mod.app)
    assert "fixed.js" in client.get("/").text
    assert "app.js" in client.get("/legacy.html").text, "the old UI is kept, off the default page"
    with client.websocket_connect("/ws/fixed") as ws:
        ws.send_json(
            {
                "type": "start",
                "video_path": str(clip),
                "zone_polygon_xy": [[0, 0], [160, 0], [160, 120], [0, 120]],
            }
        )
        levels, started = [], False
        while True:
            m = ws.receive_json()
            started |= m["type"] == "started"
            if m["type"] == "frame":
                levels += [e["level"] for e in m["events_new"]]
            if m["type"] == "ended":
                break
    assert started and levels == ["UYARI", "ALARM"]


def test_event_log_is_written_to_disk_with_the_false_alarm_mark(tmp_path):
    import json

    s = FixedSession(
        _clip(tmp_path),
        _zone(),
        realtime=False,
        detector=FakeDetector(),
        snapshot_root=tmp_path / "snap",
    )
    events = [e for m in s.run() for e in m["events_new"]]
    assert s.mark_false_alarm(events[-1]["event_id"])
    assert not s.mark_false_alarm(999), "an unknown id must not be logged"
    lines = [json.loads(x) for x in s.log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["record"] for r in lines] == ["session", "event", "event", "false_alarm"]
    ev = lines[2]
    assert ev["level"] == "ALARM" and ev["class"] == "drone" and ev["track_id"] == 1
    assert {"t_s", "confidence", "snapshot", "in_zone"} <= ev.keys()
    assert (tmp_path / "snap" / ev["snapshot"]).is_file()
    assert lines[0]["warning_config"]["alarm_dwell_s"] == 1.0
    assert lines[3]["event_id"] == ev["event_id"]
