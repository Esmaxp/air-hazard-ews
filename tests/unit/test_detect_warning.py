"""Fixed-camera warning engine: merge, 15-frame vote, zone dwell, once-per-track events."""

from __future__ import annotations

from airews.detect.warning import UNKNOWN, Det, WarningConfig, WarningEngine, merge_boxes
from airews.stream.zone import ZonePolygon

ZONE = ZonePolygon(points_xy_px=((0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)))


def _det(x=50.0, y=50.0, **scores):
    return Det((x, y, 20.0, 20.0), scores)


def _run(eng, frames, dt=0.1, start=0.0):
    out = []
    for i, dets in enumerate(frames):
        out += eng.update(dets, start + i * dt, i)
    return out


def test_overlapping_parts_merge_into_one_object_with_per_class_scores():
    raw = [
        (10, 10, 20, 20, "drone", 0.9),
        (15, 12, 20, 20, "bird", 0.8),
        (300, 300, 10, 10, "bird", 0.7),
    ]
    objs = merge_boxes(raw, 0.5)
    assert len(objs) == 2
    first = next(o for o in objs if o.box[0] < 100)
    assert first.scores == {"drone": 0.9, "bird": 0.8}
    assert first.box == (10, 10, 25, 22)


def test_vote_is_confidence_weighted_not_a_head_count():
    eng = WarningEngine(None, WarningConfig(unknown_below=0.0))
    # 3 weak 'bird' frames vs 2 strong 'drone' frames: weight wins over count
    frames = [[_det(bird=0.3)]] * 3 + [[_det(drone=0.95)]] * 2
    _run(eng, frames)
    cls, conf = eng.tracks[1].vote(0.0)
    assert cls == "drone" and abs(conf - (0.95 * 2) / 5) < 1e-9


def test_weak_vote_is_unknown_and_unknown_never_alarms():
    eng = WarningEngine(ZONE)
    ev = _run(eng, [[_det(drone=0.35)]] * 30)
    assert eng.tracks[1].vote(0.5)[0] == UNKNOWN
    assert {e.level for e in ev} == {"UYARI"}


def test_drone_in_zone_escalates_bilgi_uyari_alarm_once_each():
    eng = WarningEngine(ZONE)
    ev = _run(eng, [[_det(drone=0.9)]] * 30)  # 3.0 s in the zone
    assert [e.level for e in ev] == ["UYARI", "ALARM"]
    alarm = ev[-1]
    assert alarm.t_s >= 1.0 and alarm.cls == "drone" and alarm.track_id == 1
    assert len(_run(eng, [[_det(drone=0.9)]] * 20, start=3.0)) == 0, "no repeat for the same track"


def test_alarm_needs_one_second_of_dwell_control_arm():
    eng = WarningEngine(ZONE)
    assert "ALARM" not in {e.level for e in _run(eng, [[_det(drone=0.9)]] * 9)}  # 0.8 s
    eng2 = WarningEngine(ZONE)
    assert "ALARM" in {e.level for e in _run(eng2, [[_det(drone=0.9)]] * 12)}  # 1.1 s


def test_bird_in_zone_and_drone_outside_zone_are_info_only():
    eng = WarningEngine(ZONE)
    assert {e.level for e in _run(eng, [[_det(bird=0.9)]] * 30)} == {"BILGI"}
    eng2 = WarningEngine(ZONE)
    assert {e.level for e in _run(eng2, [[_det(x=500.0, drone=0.9)]] * 30)} == {"BILGI"}


def test_single_frame_blip_never_confirms():
    eng = WarningEngine(ZONE)
    assert _run(eng, [[_det(drone=0.9)], [], [], []]) == []


def test_false_alarm_flag_marks_the_event():
    eng = WarningEngine(ZONE)
    ev = _run(eng, [[_det(drone=0.9)]] * 30)
    assert eng.mark_false_alarm(ev[-1].event_id) and eng.events[-1].false_alarm
    assert not eng.mark_false_alarm(999)
