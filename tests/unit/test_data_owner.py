"""The owner-clip detector cache: split buckets, the duplicate audit, and the index shape.

The audit exists because this project has already been bitten twice by near-duplicate material
crossing a split boundary (KTH 104/105; AOD-4 capture sessions). These tests prove the refusal
path actually refuses - a guard that is never exercised is not a guard.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from airews.data.owner_labels import Box, FrameLabel, append_frame_label
from airews.detect import data_owner
from airews.detect.data_owner import (
    DHASH_SIDE,
    NEAR_DUPLICATE_BITS,
    OwnerCacheError,
    build_owner_cache,
    collect_labels,
    dhash,
    hamming,
)
from airews.stream.video_source import VideoSource

A_TRAIN_CLIP = "data/uploads/kar_s_k2.mp4"  # unrecorded -> detector train
A_DEV_CLIP = "data/uploads/4446375-uhd_3840_2160_25fps.mp4"  # video-set dev -> detector train
A_TEST_CLIP = "data/uploads/296334_medium.mp4"  # video-set test -> heldout, never trains

# `data/` is git-ignored, so these clips exist only on the owner's machine. Without them every
# test in this module fails with `video file not found`: a missing-data condition, not a defect.
pytestmark = pytest.mark.skipif(
    not all(Path(c).exists() for c in (A_TRAIN_CLIP, A_TEST_CLIP, "data/uploads/kar_s_k4.mp4")),
    reason="owner clips under data/uploads are git-ignored and absent",
)


def _label(tmp_path, clip, frame_idx, cls="drone"):
    with VideoSource(clip) as src:
        _rgb, landed = src.frame_at(frame_idx)
    append_frame_label(
        FrameLabel(clip=clip, frame_idx=landed, resolution_wh=VideoSource(clip).info.resolution_wh,
                   boxes=(Box(x=10, y=10, w=40, h=30, cls=cls),)),
        root=tmp_path,
    )
    return landed


# -------------------------------------------------------------------------- the hash itself


def test_the_hash_separates_duplicates_from_different_blue_sky_scenes():
    """Pins the measurement that chose it. An average hash FAILS this: it puts two different
    blue-sky scenes at 25/256 and two frames of the same clip at 20/256, overlapping ranges."""
    with VideoSource(A_TRAIN_CLIP) as src:
        a, _ = src.frame_at(70)
    h0 = dhash(a)
    bits = DHASH_SIDE * DHASH_SIDE

    # duplicate transforms a reused shot would actually undergo
    rescaled = cv2.resize(cv2.resize(a, (640, 360)), (a.shape[1], a.shape[0]))
    _ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 40])
    recompressed = cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)
    brighter = np.clip(a.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    for name, img in (("same", a), ("rescaled", rescaled), ("q40", recompressed),
                      ("brighter", brighter)):
        d = hamming(h0, dhash(img))
        assert d <= NEAR_DUPLICATE_BITS, f"{name} should be caught as a duplicate ({d}/{bits})"

    # a genuinely different clip, also mostly blue sky - the case an average hash confuses
    with VideoSource("data/uploads/kar_s_k4.mp4") as src:
        other, _ = src.frame_at(70)
    d = hamming(h0, dhash(other))
    assert d > NEAR_DUPLICATE_BITS, f"different sky scenes must not collide ({d}/{bits})"
    assert d >= 18, "the measured margin was 9 vs 18; a regression here weakens the audit"


# ------------------------------------------------------------------------- buckets and shape


def test_a_test_clip_goes_to_heldout_and_never_to_train(tmp_path, monkeypatch):
    monkeypatch.setattr(data_owner, "_test_clip_hashes", lambda stride=15: [])
    _label(tmp_path, A_TRAIN_CLIP, 70)
    _label(tmp_path, A_TEST_CLIP, 40, cls="airplane")
    s = build_owner_cache(label_root=tmp_path, out_dir=tmp_path / "cache")
    assert s["splits"]["train"]["clips"] == ["kar_s_k2.mp4"]
    assert s["splits"]["heldout"]["clips"] == ["296334_medium.mp4"]
    assert s["splits"]["val"]["n_frames"] == 0


def test_the_val_list_moves_a_clip_by_basename(tmp_path, monkeypatch):
    monkeypatch.setattr(data_owner, "_test_clip_hashes", lambda stride=15: [])
    _label(tmp_path, A_TRAIN_CLIP, 70)
    _label(tmp_path, A_DEV_CLIP, 30)
    s = build_owner_cache(
        label_root=tmp_path, out_dir=tmp_path / "cache",
        val_clips=frozenset({"4446375-uhd_3840_2160_25fps.mp4"}),
    )
    assert s["splits"]["train"]["clips"] == ["kar_s_k2.mp4"]
    assert s["splits"]["val"]["clips"] == ["4446375-uhd_3840_2160_25fps.mp4"]


def test_the_index_record_matches_the_other_two_sources(tmp_path, monkeypatch):
    """`trainer.py` concatenates lists from three builders; a differing key breaks it."""
    monkeypatch.setattr(data_owner, "_test_clip_hashes", lambda stride=15: [])
    idx = _label(tmp_path, A_TRAIN_CLIP, 70)
    out = tmp_path / "cache"
    build_owner_cache(label_root=tmp_path, out_dir=out)
    rec = json.loads((out / "index_owner_train.json").read_text(encoding="utf-8"))["frames"][0]
    assert set(rec) >= {"path", "video_id", "frame_idx", "label", "distance_bin", "boxes"}
    assert rec["frame_idx"] == idx and rec["label"] == "drone"
    assert rec["boxes"] == [[10.0, 10.0, 40.0, 30.0, "drone"]]
    assert (out / rec["path"]).is_file(), "the JPEG the record points at must exist"


def test_an_empty_frame_can_be_kept_or_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(data_owner, "_test_clip_hashes", lambda stride=15: [])
    append_frame_label(
        FrameLabel(clip=A_TRAIN_CLIP, frame_idx=12, resolution_wh=(1024, 576), boxes=()),
        root=tmp_path,
    )
    kept = build_owner_cache(label_root=tmp_path, out_dir=tmp_path / "a")
    assert kept["splits"]["train"]["n_frames"] == 1
    with pytest.raises(OwnerCacheError, match="no labels"):
        build_owner_cache(label_root=tmp_path / "empty", out_dir=tmp_path / "b")
    dropped = build_owner_cache(
        label_root=tmp_path, out_dir=tmp_path / "c", include_empty=False
    )
    assert dropped["splits"]["train"]["n_frames"] == 0


# ------------------------------------------------------------------------------- the refusal


def _hashes_of(clip, frame_idx):
    with VideoSource(clip) as src:
        rgb, _ = src.frame_at(frame_idx)
    return [("a_test_clip.mp4", frame_idx, dhash(rgb))]


def test_a_training_frame_that_duplicates_a_test_clip_refuses_to_write(tmp_path, monkeypatch):
    idx = _label(tmp_path, A_TRAIN_CLIP, 70)
    monkeypatch.setattr(
        data_owner, "_test_clip_hashes", lambda stride=15: _hashes_of(A_TRAIN_CLIP, idx)
    )
    out = tmp_path / "cache"
    with pytest.raises(OwnerCacheError, match="duplicate audit") as exc:
        build_owner_cache(label_root=tmp_path, out_dir=out)
    assert "Nothing was written" in str(exc.value)
    assert not (out / "index_owner_train.json").exists()
    assert not list((out / "owner").glob("*.jpg")), "no JPEG may be left behind either"


def test_accepting_the_finding_writes_the_cache_and_records_the_leak(tmp_path, monkeypatch):
    """Quarantine-not-delete, the same shape as KTH recording 3: the finding is kept in the
    index so a reader of the experiment can see exactly what was accepted."""
    idx = _label(tmp_path, A_TRAIN_CLIP, 70)
    monkeypatch.setattr(
        data_owner, "_test_clip_hashes", lambda stride=15: _hashes_of(A_TRAIN_CLIP, idx)
    )
    out = tmp_path / "cache"
    s = build_owner_cache(label_root=tmp_path, out_dir=out, accept_findings=True)
    assert s["audit_accepted"] is True and len(s["audit_findings"]) == 1
    f = s["audit_findings"][0]
    assert f["train_clip"] == "kar_s_k2.mp4" and f["distance_bits"] == 0
    stored = json.loads((out / "index_owner_train.json").read_text(encoding="utf-8"))
    assert stored["audit"]["audit_findings"] == s["audit_findings"]
    assert stored["audit"]["audit_hash"] == f"dhash{DHASH_SIDE}x{DHASH_SIDE}"


def test_a_heldout_frame_is_not_audited_against_the_test_clips(tmp_path, monkeypatch):
    """A `test` clip matching a `test` clip is not a leak - it is the same data by design."""
    idx = _label(tmp_path, A_TEST_CLIP, 40)
    monkeypatch.setattr(
        data_owner, "_test_clip_hashes", lambda stride=15: _hashes_of(A_TEST_CLIP, idx)
    )
    s = build_owner_cache(label_root=tmp_path, out_dir=tmp_path / "cache")
    assert s["audit_findings"] == []
    assert s["splits"]["heldout"]["n_frames"] == 1


def test_skipping_the_audit_is_recorded_in_the_index(tmp_path):
    _label(tmp_path, A_TRAIN_CLIP, 70)
    out = tmp_path / "cache"
    s = build_owner_cache(label_root=tmp_path, out_dir=out, audit=False)
    assert s["audit_ran"] is False
    stored = json.loads((out / "index_owner_train.json").read_text(encoding="utf-8"))
    assert stored["audit"]["audit_ran"] is False


# ------------------------------------------------------------------------------ label reading


def test_a_relabelled_frame_reaches_the_cache_once_with_the_latest_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr(data_owner, "_test_clip_hashes", lambda stride=15: [])
    for cls in ("bird", "airplane", "helicopter"):
        append_frame_label(
            FrameLabel(clip=A_TRAIN_CLIP, frame_idx=70, resolution_wh=(1024, 576),
                       boxes=(Box(x=5, y=5, w=20, h=20, cls=cls),)),
            root=tmp_path,
        )
    assert len(collect_labels(tmp_path)[A_TRAIN_CLIP]) == 1
    s = build_owner_cache(label_root=tmp_path, out_dir=tmp_path / "cache")
    assert s["splits"]["train"]["n_frames"] == 1
    rec = json.loads(
        (tmp_path / "cache" / "index_owner_train.json").read_text(encoding="utf-8")
    )["frames"][0]
    assert rec["label"] == "helicopter", "the latest human judgement wins"
