"""Operator marks: what is stored, and that a test clip's label can never tune a threshold.

The point of these tests is CLAUDE.md rule 11. Marking is a label-collection feature (owner
decision 2026-12-05), so the enforceable property is: every mark is written, and the export
puts test-role and unrecorded-role marks in a bucket nothing may tune on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airews.eval import video_roles
from airews.stream import app as app_mod
from airews.stream.marks import (
    TRUE_CLASSES,
    VERDICTS,
    Mark,
    MarkError,
    MarkLog,
    read_marks,
    reduce_marks,
    session_header,
)

MARKS_TO_LABELS = (
    Path(__file__).resolve().parents[2] / "experiments" / "E-marks" / "marks_to_labels.py"
)


# ----------------------------------------------------------------------- the mark itself


def test_a_mark_needs_something_to_point_at():
    with pytest.raises(MarkError, match="needs event_id"):
        Mark(verdict="correct")
    with pytest.raises(MarkError, match="needs t_s"):
        Mark(verdict="missed")
    Mark(verdict="missed", t_s=4.0)  # a noticed miss is keyed by time, not by an event
    Mark(verdict="correct", event_id=3)


def test_unknown_verdicts_and_classes_are_refused():
    with pytest.raises(MarkError, match="unknown verdict"):
        Mark(verdict="probably", event_id=1)  # type: ignore[arg-type]
    with pytest.raises(MarkError, match="unknown true_class"):
        Mark(verdict="correct", event_id=1, true_class="ufo")
    assert "cloud" in TRUE_CLASSES and "nothing" in TRUE_CLASSES
    assert set(VERDICTS) == {"correct", "wrong_class", "false_alarm", "missed"}


def test_the_log_is_append_only_and_keeps_both_judgements(tmp_path):
    log = MarkLog(tmp_path, session_header(
        session_id="s1", video="x.mp4", model="m", score_threshold=0.5, warning_config={}
    ))
    log.write(Mark(verdict="correct", event_id=1))
    log.write(Mark(verdict="false_alarm", event_id=1, true_class="cloud"))
    records = list(read_marks(log.path))
    assert records[0]["record"] == "marks_header"
    marks = [r for r in records if r["record"] == "mark"]
    assert [m["verdict"] for m in marks] == ["correct", "false_alarm"], "both lines stay on disk"
    reduced = reduce_marks(records)
    assert len(reduced) == 1 and reduced[0]["verdict"] == "false_alarm", "the later mark wins"


def test_every_missed_mark_is_its_own_observation(tmp_path):
    log = MarkLog(tmp_path, {})
    log.write(Mark(verdict="missed", t_s=1.0))
    log.write(Mark(verdict="missed", t_s=9.0))
    assert len(reduce_marks(read_marks(log.path))) == 2


# ------------------------------------------------------------------- the role, and rule 11


def test_the_header_stamps_the_clip_role_so_a_mark_carries_its_own_policy():
    h = session_header(
        session_id="s",
        video="data/video/178999-861022061.mp4",  # video_set.md row 4, role test
        model="m",
        score_threshold=0.5,
        warning_config={},
    )
    assert h["clip_role"] == "test"
    assert h["usable_for_tuning"] is False
    assert "rule 11" in h["role_why"]
    assert h["marks_are_labels_only"] is True
    assert "never measure recall" in h["limits"]


def test_a_known_validation_clip_is_usable():
    h = session_header(
        session_id="s",
        video="data/video/4446375-uhd_3840_2160_25fps.mp4",  # row 10, role dev
        model="m",
        score_threshold=0.5,
        warning_config={},
    )
    assert h["clip_role"] == "dev" and h["usable_for_tuning"] is True


def test_an_unrecorded_clip_is_quarantined_not_assumed_safe():
    r = video_roles.resolve_role("data/uploads/whatever-the-owner-just-dragged-in.mp4")
    assert r.role == "unrecorded"
    assert r.usable_for_tuning is False, "a clip nobody wrote down may be test data"


def test_conflicting_records_resolve_to_the_strictest_claim():
    """video_set.md rows 17-18 say `dev`; visual_split_v1.json says `train`, and the card's own
    text agrees with the manifest. The strict reading must win, never the alphabetical one."""
    r = video_roles.resolve_role("6772135-uhd_3840_2160_30fps.mp4")
    assert r.conflict is True and r.role == "train" and r.seen_in_training is True
    assert len(r.matched_in) == 2 and "records disagree" in r.why


def test_a_test_role_always_beats_anything_else(monkeypatch):
    monkeypatch.setattr(video_roles, "_records", lambda: ({"c.mp4": "train"}, {"c.mp4": "test"}))
    r = video_roles.resolve_role("c.mp4")
    assert r.role == "test" and r.usable_for_tuning is False


def test_the_role_report_does_not_claim_anything_about_unrecorded_clips():
    rep = video_roles.role_report()
    assert "unrecorded" not in rep["by_role"], "a zero there would be an unprovable claim"
    assert rep["by_role"]["test"] > 0 and rep["n_recorded"] > 100


# ------------------------------------------------------------------------ the export tool


def _write_session(root: Path, session: str, video: str, marks: list[Mark]) -> None:
    log = MarkLog(
        root / session,
        session_header(
            session_id=session, video=video, model="m", score_threshold=0.5, warning_config={}
        ),
    )
    for m in marks:
        log.write(m)


def test_the_export_quarantines_test_and_unrecorded_marks(tmp_path):
    import subprocess

    snaps = tmp_path / "snapshots"
    _write_session(
        snaps,
        "20261205-000001",
        "data/video/4446375-uhd_3840_2160_25fps.mp4",  # dev
        [Mark("correct", event_id=1), Mark("false_alarm", event_id=2, true_class="cloud")],
    )
    _write_session(
        snaps,
        "20261205-000002",
        "data/video/178999-861022061.mp4",  # test
        [Mark("false_alarm", event_id=1, true_class="cloud")],
    )
    _write_session(
        snaps, "20261205-000003", "data/uploads/mystery.mp4", [Mark("correct", event_id=1)]
    )
    _write_session(
        snaps,
        "20261205-000004",
        "V_AIRPLANE_001.mp4",  # train
        [Mark("correct", event_id=1), Mark("missed", t_s=2.0, true_class="drone")],
    )
    out = tmp_path / "labels.json"
    r = subprocess.run(
        [sys.executable, str(MARKS_TO_LABELS), "--snapshots", str(snaps), "--out", str(out)],
        capture_output=True,
        text=True,
        check=True,
        cwd=MARKS_TO_LABELS.parents[2],
    )
    data = json.loads(out.read_text(encoding="utf-8"))

    usable = data["buckets"]["usable"]
    assert usable["summary"]["n_marks"] == 2
    # one `correct` and one real false alarm (true_class cloud, so not a class error)
    assert usable["summary"]["detection_precision"] == 0.5
    assert usable["summary"]["class_precision"] == 1.0
    assert set(usable["by_clip"]) == {"data/video/4446375-uhd_3840_2160_25fps.mp4"}

    quarantined = data["buckets"]["quarantined"]
    assert quarantined["summary"]["n_marks"] == 2, "the test clip AND the unrecorded one"
    assert {m["clip_role"] for m in quarantined["marks"]} == {"test", "unrecorded"}
    assert "rule 11" in quarantined["policy"]

    training = data["buckets"]["seen_in_training"]
    assert training["summary"]["n_marks"] == 2
    assert training["summary"]["noticed_misses"] == 1
    assert "optimistic" in training["policy"]

    # The one number marks cannot support must stay absent everywhere.
    for b in data["buckets"].values():
        assert b["summary"]["false_alerts_per_hour"] is None
    assert data["totals"]["false_alerts_per_hour"] is None
    assert "optimistic" in data["totals"]["why_no_rate"]
    assert "no rate computed, by design" in r.stdout


def test_the_export_writes_no_threshold_and_touches_no_config():
    """It may produce labels and counts; choosing a threshold is a separate, pre-registered step."""
    text = MARKS_TO_LABELS.read_text(encoding="utf-8")
    # It names the config it must NOT write, in its own docstring, so the boundary is readable.
    assert "configs/radar/demo_operating_point.json" in text
    # ...and the only file it writes is its --out argument.
    assert text.count("write_text(") == 1
    assert "p_raise" not in text, "choosing a threshold is a separate, pre-registered step"


# ----------------------------------------------------------------------------- the API


def test_the_vocabulary_endpoint_says_marks_are_labels_only():
    body = TestClient(app_mod.app).get("/api/marks/vocabulary").json()
    assert body["labels_only"] is True
    assert set(body["verdicts"]) == set(VERDICTS)
    assert "drone" in body["true_classes"] and "cloud" in body["true_classes"]


def test_the_role_endpoint_warns_before_a_session_starts():
    c = TestClient(app_mod.app)
    test_clip = c.get("/api/clip/role", params={"path": "data/video/178999-861022061.mp4"}).json()
    assert test_clip["role"] == "test" and test_clip["usable_for_tuning"] is False
    dev_clip = c.get(
        "/api/clip/role", params={"path": "data/video/4446375-uhd_3840_2160_25fps.mp4"}
    ).json()
    assert dev_clip["role"] == "dev" and dev_clip["usable_for_tuning"] is True


# ------------------------------------------- marking after the clip has ended (the live bug)


def test_a_mark_lands_when_no_session_object_exists(tmp_path):
    """The regression this endpoint exists for: the clips are 6-30 s, so by the time the
    operator has judged an event the stream has ended. Marking must not need a live session."""
    from airews.stream.marks import append_mark_for_session

    sdir = tmp_path / "20261205-131415"
    sdir.mkdir(parents=True)
    (sdir / "events.jsonl").write_text(
        json.dumps(
            {
                "record": "session",
                "session_id": "20261205-131415",
                "video": "data/video/4446375-uhd_3840_2160_25fps.mp4",
                "model": "E-detector-v3",
                "score_threshold": 0.7,
                "warning_config": {"vote_frames": 15},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rec = append_mark_for_session("20261205-131415", Mark("false_alarm", event_id=2), tmp_path)
    assert rec["verdict"] == "false_alarm"
    assert rec["clip_role"] == "dev" and rec["usable_for_tuning"] is True
    header = next(read_marks(sdir / "marks.jsonl"))
    assert header["record"] == "marks_header"
    assert header["model"] == "E-detector-v3" and header["score_threshold"] == 0.7


def test_a_mark_cannot_name_a_folder_outside_the_snapshot_root(tmp_path):
    from airews.stream.marks import append_mark_for_session

    for bad in ("../../etc", "20261205-131415/..", "nope", ""):
        with pytest.raises(MarkError, match="not a session id"):
            append_mark_for_session(bad, Mark("correct", event_id=1), tmp_path)
    with pytest.raises(MarkError, match="no such session"):
        append_mark_for_session("20261205-999999", Mark("correct", event_id=1), tmp_path)


def test_the_http_endpoint_stores_a_mark_for_a_finished_session(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "SNAPSHOT_ROOT", tmp_path)
    sdir = tmp_path / "20261205-121212"
    sdir.mkdir(parents=True)
    (sdir / "events.jsonl").write_text(
        json.dumps({"record": "session", "video": "data/video/178999-861022061.mp4"}) + "\n",
        encoding="utf-8",
    )
    c = TestClient(app_mod.app)
    ok = c.post(
        "/api/marks",
        json={
            "session_id": "20261205-121212",
            "verdict": "false_alarm",
            "event_id": 1,
            "true_class": "cloud",
        },
    )
    assert ok.status_code == 200 and ok.json()["stored"] is True
    # ...and it is honest about what the mark may do: this clip is test data.
    assert ok.json()["clip_role"] == "test" and ok.json()["usable_for_tuning"] is False

    bad = c.post("/api/marks", json={"session_id": "20261205-121212", "verdict": "maybe"})
    assert bad.status_code == 400 and bad.json()["stored"] is False
    assert "unknown verdict" in bad.json()["message"]


def test_the_stored_mark_reports_how_many_are_now_in_the_file(tmp_path):
    """The owner's actual question was "did it even register?". The answer is a count read
    back from disk, which the page shows."""
    from airews.stream.marks import append_mark_for_session

    sdir = tmp_path / "20261205-140000"
    sdir.mkdir(parents=True)
    (sdir / "events.jsonl").write_text(
        json.dumps({"record": "session", "video": "V_AIRPLANE_001.mp4"}) + "\n", encoding="utf-8"
    )
    first = append_mark_for_session("20261205-140000", Mark("correct", event_id=1), tmp_path)
    second = append_mark_for_session("20261205-140000", Mark("missed", t_s=3.0), tmp_path)
    assert first["marks_in_file"] == 1 and second["marks_in_file"] == 2


def test_the_demo_page_is_never_served_from_the_browser_cache():
    """A fix that does not reach the browser is not a fix: on 2026-12-05 the marks were
    repaired and the owner still saw the old behaviour, because `index.html` was cached and
    so the browser never saw the new `?v=` on the script tag."""
    c = TestClient(app_mod.app)
    for path in ("/", "/fixed.js", "/index.html"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "no-store" in r.headers.get("cache-control", ""), path


# ------------------- "wrong class" is not "false alarm" (forced by the owner's first 15 marks)


def test_a_wrong_class_mark_must_carry_the_right_name():
    Mark("wrong_class", event_id=1, true_class="drone")
    with pytest.raises(MarkError, match="needs true_class"):
        Mark("wrong_class", event_id=1)  # "not this" trains nothing


def test_old_marks_are_re_read_not_rewritten(tmp_path):
    """Before 2026-12-05 the panel offered only correct/false_alarm, so "it IS a drone, you
    called it an airplane" had to be stored as a false alarm with a true class. Counting those
    as false positives would push a future threshold UP and suppress real drones."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("m2l", MARKS_TO_LABELS)
    m2l = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m2l)

    # a detector class as the truth => the object was real, the name was wrong
    assert m2l.effective_verdict({"verdict": "false_alarm", "true_class": "drone"}) == "wrong_class"
    # ...and these stay real false positives
    for tc in ("cloud", "other", "nothing", None):
        assert m2l.effective_verdict({"verdict": "false_alarm", "true_class": tc}) == "false_alarm"
    for v in ("correct", "missed", "wrong_class"):
        assert m2l.effective_verdict({"verdict": v, "true_class": "drone"}) == v

    rows = [
        {"verdict": "correct", "true_class": None, "video": "a", "effective_verdict": "correct"},
        {
            "verdict": "false_alarm",
            "true_class": "drone",
            "video": "a",
            "effective_verdict": "wrong_class",
        },
        {
            "verdict": "false_alarm",
            "true_class": "cloud",
            "video": "a",
            "effective_verdict": "false_alarm",
        },
    ]
    s = m2l.summarise(rows)
    assert s["detection_precision"] == pytest.approx(2 / 3), "two of three had a real object"
    assert s["class_precision"] == pytest.approx(1 / 2), "one of those two got the right name"
    assert s["n_wrong_class"] == 1 and s["wrong_class_pairs"] == {"drone": 1}
    # the stored verdict is kept beside the read one, so the rule is auditable
    assert s["verdicts_as_stored"] == {"correct": 1, "false_alarm": 2}
    assert s["false_alerts_per_hour"] is None
