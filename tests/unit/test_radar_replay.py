"""Session recording and replay: the same recording must play back identically every time,
and a replay must be visibly a replay (SC6's replay half, ADR-010 amendment)."""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from airews.stream import app as app_mod
from airews.stream.radar_replay import (
    RadarRecorder,
    ReplayError,
    list_sessions,
    read_meta,
    replay_messages,
    session_dir,
)


def _record(root, n: int = 5, meta: dict | None = None) -> str:
    rec = RadarRecorder(meta or {"source_name": "test", "scenario_set_id": "S"}, root=root)
    try:
        rec.write({"type": "started", "mode": "live", "grid": {"range_max_m": 1000.0}})
        for k in range(n):
            rec.write(
                {
                    "type": "snapshot",
                    "mode": "live",
                    "t_s": k * 0.5,
                    "targets": [{"no": k, "range_m": 100.0 + k}],
                    "alarms": [],
                }
            )
    finally:
        rec.close()
    return rec.session_id


def _stream_hash(msgs) -> str:
    h = hashlib.sha256()
    for m in msgs:
        h.update(json.dumps(m, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def test_two_playbacks_of_one_recording_are_message_identical(tmp_path):
    sid = _record(tmp_path)
    a = _stream_hash(replay_messages(sid, root=tmp_path))
    b = _stream_hash(replay_messages(sid, root=tmp_path))
    assert a == b
    assert len(list(replay_messages(sid, root=tmp_path))) == 6


def test_replay_relabels_the_stream_so_it_cannot_pass_for_live(tmp_path):
    sid = _record(tmp_path)
    msgs = list(replay_messages(sid, root=tmp_path))
    assert {m["mode"] for m in msgs} == {"replay"}
    assert all(m["replay_session_id"] == sid for m in msgs)


def test_the_recording_records_what_produced_it(tmp_path):
    meta_in = {"source_name": "live", "scenario_set_id": "P2", "git_commit": "c"}
    sid = _record(tmp_path, meta=meta_in)
    meta = read_meta(sid, root=tmp_path)
    assert meta["session_id"] == sid
    assert meta["n_messages"] == 6 and meta["git_commit"] == "c"


def test_sessions_are_listed_newest_first_with_their_size(tmp_path):
    first = _record(tmp_path, n=2)
    (tmp_path / "20990101-000000").mkdir()  # a crashed session: listed, not hidden
    rows = list_sessions(root=tmp_path)
    ids = [r["session_id"] for r in rows]
    assert ids[0] == "20990101-000000", "newest first"
    assert first in ids
    crashed = next(r for r in rows if r["session_id"] == "20990101-000000")
    assert crashed["messages"] == 0 and crashed["size_mb"] == 0.0
    good = next(r for r in rows if r["session_id"] == first)
    assert good["messages"] == 3


def test_a_session_id_may_not_escape_the_session_folder(tmp_path):
    for bad in ("../secrets", "..", "a/b", "", "20261205"):
        with pytest.raises(ReplayError):
            session_dir(bad, root=tmp_path)


def test_an_unknown_session_is_an_error_not_an_empty_stream(tmp_path):
    with pytest.raises(ReplayError, match="no such session"):
        list(replay_messages("20261205-120000", root=tmp_path))


def test_ws_radar_plays_a_recorded_session_back(tmp_path, monkeypatch):
    """Replay must not touch the live chain at all: it is the fallback when that chain
    fails, so it may not import the simulator, the tracker or the operating-point file."""
    import airews.stream.radar_replay as rr

    monkeypatch.setattr(rr, "SESSION_ROOT", tmp_path)
    sid = _record(tmp_path, n=3)
    with TestClient(app_mod.app).websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "start", "replay": sid, "realtime": False})
        msgs = [ws.receive_json() for _ in range(4)]
        assert msgs[0]["type"] == "started" and msgs[0]["mode"] == "replay"
        assert [m["t_s"] for m in msgs[1:]] == [0.0, 0.5, 1.0]
        assert all(m["mode"] == "replay" for m in msgs)
        assert ws.receive_json()["type"] == "ended"


def test_ws_radar_reports_an_unknown_replay_session_as_an_error(tmp_path, monkeypatch):
    import airews.stream.radar_replay as rr

    monkeypatch.setattr(rr, "SESSION_ROOT", tmp_path)
    with TestClient(app_mod.app).websocket_connect("/ws/radar") as ws:
        ws.send_json({"type": "start", "replay": "20261205-999999", "realtime": False})
        msg = ws.receive_json()
        assert msg["type"] == "error" and "no such session" in msg["message"]


def test_api_sessions_lists_recordings(tmp_path, monkeypatch):
    import airews.stream.radar_replay as rr

    monkeypatch.setattr(rr, "SESSION_ROOT", tmp_path)
    sid = _record(tmp_path, n=1)
    body = TestClient(app_mod.app).get("/api/sessions").json()
    assert [s["session_id"] for s in body["sessions"]] == [sid]
