from __future__ import annotations

import pytest

from airews.video.config import TrackerConfig
from airews.video.tracking import PixelTracker
from airews.video.trajectory import build_trajectories
from contracts import VideoDetection


def _det(frame_idx: int, t_s: float, cx: float, cy: float, visual_class=None, conf=None):
    return VideoDetection(
        frame_idx=frame_idx,
        t_s=t_s,
        bbox_xywh_px=(cx - 2, cy - 2, 4, 4),
        centroid_xy_px=(cx, cy),
        area_px=16.0,
        confidence=0.9,
        method_id="test",
        visual_class=visual_class,
        visual_class_confidence=conf,
    )


def test_track_confirms_and_has_correct_velocity_sign():
    cfg = TrackerConfig(min_hits_to_confirm=3, max_association_distance_px=50)
    tracker = PixelTracker(cfg)
    tracks = []
    for i in range(6):
        det = _det(i, float(i), 10.0 + i * 5.0, 10.0, visual_class="drone", conf=0.8)
        tracks = tracker.update((det,), float(i))

    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.status == "confirmed"
    vx, _vy = tr.velocity_px_s
    assert vx > 0  # moving in +x, matches the detections above
    assert tr.visual_class == "drone"
    assert tr.visual_class_confidence == pytest.approx(0.8)  # a mean, so allow float drift


def test_track_drops_after_too_many_misses():
    cfg = TrackerConfig(
        min_hits_to_confirm=2, max_misses_before_drop=3, min_displacement_to_confirm_px=0.0
    )
    tracker = PixelTracker(cfg)
    tracker.update((_det(0, 0.0, 20.0, 20.0),), 0.0)
    tracker.update((_det(1, 1.0, 25.0, 20.0),), 1.0)
    tracks = tracker.update((_det(2, 2.0, 30.0, 20.0),), 2.0)
    assert len(tracks) == 1 and tracks[0].status == "confirmed"

    # No detections for enough frames: the track must be dropped, not kept forever.
    for t in range(3, 10):
        tracks = tracker.update((), float(t))
    assert tracks == []


def test_build_trajectories_only_includes_confirmed_or_coasting():
    cfg = TrackerConfig(min_hits_to_confirm=10)  # never confirms in this short test
    tracker = PixelTracker(cfg)
    tracks = tracker.update((_det(0, 0.0, 10.0, 10.0),), 0.0)
    assert tracks[0].status == "tentative"
    assert build_trajectories(tracks) == ()
    assert len(build_trajectories(tracks, include_tentative=True)) == 1


def test_trajectory_positions_and_timestamps_grow_with_observations():
    cfg = TrackerConfig(min_hits_to_confirm=2, min_displacement_to_confirm_px=0.0)
    tracker = PixelTracker(cfg)
    tracks = []
    for i in range(4):
        tracks = tracker.update((_det(i, float(i), 10.0 + i * 2.0, 10.0),), float(i))
    traj = build_trajectories(tracks)[0]
    assert len(traj.positions_px) == 4
    assert len(traj.timestamps_s) == 4
    assert traj.timestamps_s == (0.0, 1.0, 2.0, 3.0)


_MOVE_CFG = TrackerConfig(min_hits_to_confirm=3, min_displacement_to_confirm_px=20.0)


def test_motion_only_track_that_stays_in_place_is_not_confirmed():
    """ADR-007: change that stays in place (an evolving cloud top) is not a
    moving object, however many frames it persists."""
    tracker = PixelTracker(_MOVE_CFG)
    for i in range(8):
        tracks = tracker.update((_det(i, float(i), 100.0 + (i % 2), 50.0),), float(i))
    assert tracks[0].status == "tentative"
    assert build_trajectories(tracks) == ()


def test_motion_only_track_confirms_once_it_has_moved_far_enough():
    tracker = PixelTracker(_MOVE_CFG)
    statuses = []
    for i in range(6):
        tracks = tracker.update((_det(i, float(i), 100.0 + i * 6.0, 50.0),), float(i))
        statuses.append(tracks[0].status)
    # 3 hits reached at frame 2 (moved 12 px): still tentative; 24 px at frame 4.
    assert statuses[2] == "tentative"
    assert statuses[4] == "confirmed"


def test_static_track_with_appearance_hit_is_confirmed():
    """A chase-camera target is static in the image but real (ADR-007)."""
    tracker = PixelTracker(_MOVE_CFG)
    for i in range(4):
        det = _det(i, float(i), 100.0, 50.0).model_copy(update={"method_id": "appearance-coco-x"})
        tracks = tracker.update((det,), float(i))
    assert tracks[0].status == "confirmed"


def _vote(track_classes):
    """Run one object through the tracker, one (class, confidence) per frame."""
    cfg = TrackerConfig(min_hits_to_confirm=1, min_displacement_to_confirm_px=0.0)
    tracker = PixelTracker(cfg)
    tracks = []
    for i, (cls, conf) in enumerate(track_classes):
        tracks = tracker.update(
            (_det(i, float(i), 10.0 + i * 2.0, 10.0, visual_class=cls, conf=conf),), float(i)
        )
    return tracks[0]


def test_class_vote_is_confidence_weighted_not_a_head_count():
    # 3 weak `bird` frames outnumber 2 strong `airplane` frames, but carry less evidence.
    tr = _vote([("bird", 0.55)] * 3 + [("airplane", 0.95)] * 2)
    assert tr.visual_class == "airplane"
    assert tr.visual_class_confidence == pytest.approx(0.95)


def test_class_vote_tie_breaks_deterministically_not_by_first_seen():
    first_bird = _vote([("bird", 0.8), ("airplane", 0.8)])
    first_plane = _vote([("airplane", 0.8), ("bird", 0.8)])
    assert first_bird.visual_class == first_plane.visual_class == "airplane"


def test_abstaining_frames_add_no_evidence():
    tr = _vote([("airplane", 0.9), (None, None), (None, None), (None, None)])
    assert tr.visual_class == "airplane"
    assert tr.visual_class_confidence == pytest.approx(0.9)


def _moving_track(tracker, method_id_for, n=6):
    """One object moving 6 px/frame. `method_id_for(i)` picks each frame's detector."""
    tracks = []
    for i in range(n):
        det = VideoDetection(
            frame_idx=i,
            t_s=float(i),
            bbox_xywh_px=(10.0 + i * 6 - 2, 8.0, 4, 4),
            centroid_xy_px=(10.0 + i * 6, 10.0),
            area_px=16.0,
            confidence=0.9,
            method_id=method_id_for(i),
        )
        tracks = tracker.update((det,), float(i))
    return tracks[0]


_GATED = TrackerConfig(
    min_hits_to_confirm=3,
    min_displacement_to_confirm_px=20.0,
    max_association_distance_px=50,
    require_appearance_confirmation=True,
)


def test_gate_motion_only_track_that_clearly_moves_stays_tentative():
    """Control + claim in one: the same motion track confirms with the gate off."""
    ungated = TrackerConfig(
        min_hits_to_confirm=3, min_displacement_to_confirm_px=20.0, max_association_distance_px=50
    )
    assert _moving_track(PixelTracker(ungated), lambda i: "mog2").status == "confirmed"
    gated = _moving_track(PixelTracker(_GATED), lambda i: "mog2")
    assert gated.status == "tentative"
    assert gated.hits >= 3 and gated.displacement_px >= 20.0  # it met every old criterion


def test_gate_one_appearance_match_confirms_the_track():
    tr = _moving_track(PixelTracker(_GATED), lambda i: "appearance-coco-test" if i == 3 else "mog2")
    assert tr.has_appearance_hit
    assert tr.status == "confirmed"


def test_gate_does_not_confirm_before_enough_hits_even_with_appearance():
    tr = _moving_track(PixelTracker(_GATED), lambda i: "appearance-coco-test", n=2)
    assert tr.has_appearance_hit and tr.hits == 2
    assert tr.status == "tentative"  # min_hits_to_confirm still applies
