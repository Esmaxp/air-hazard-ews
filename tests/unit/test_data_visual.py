"""Tests for the Halmstad loader and the visual-classifier split manifest (T-5-03).

Tests that need the local data (not in git) skip unless `AIREWS_DATA_ROOT` (or
`<repo>/data`) holds `halmstad_drone/` and `video/`. Tests that decode video
also skip without OpenCV.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from airews.data.halmstad import Box, square_crop_window
from airews.data.visual_manifest import (
    BACKGROUND,
    MANIFEST_PATH,
    SPLITS,
    assert_no_video_overlap,
    assign_splits,
    load_manifest,
)

LABELS = {"airplane", "helicopter", "drone", "bird", BACKGROUND}


def _data_root():
    from airews.data.visual_dataset import resolve_data_root

    try:
        root = resolve_data_root()
    except FileNotFoundError:
        return None
    return root if (root / "halmstad_drone").is_dir() else None


needs_data = pytest.mark.skipif(_data_root() is None, reason="local data not available")


# ------------------------------------------------------------- committed manifest
def test_manifest_no_video_in_two_splits():
    entries = load_manifest()  # load_manifest itself asserts no overlap
    by_split = {s: {e.video_id for e in entries if e.split == s} for s in SPLITS}
    assert not by_split["train"] & by_split["val"]
    assert not by_split["train"] & by_split["test"]
    assert not by_split["val"] & by_split["test"]
    assert sum(len(v) for v in by_split.values()) == len(entries)
    # one file -> one id (catches the same video listed under two names)
    assert len({e.relpath for e in entries}) == len(entries)


def test_manifest_every_split_has_every_label():
    entries = load_manifest()
    for s in SPLITS:
        assert {e.label for e in entries if e.split == s} == LABELS, s


def test_manifest_counts_match_entries():
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = load_manifest()
    assert data["split_unit"] == "video"
    for s in SPLITS:
        for lab, c in data["counts"][s].items():
            sel = [e for e in entries if e.split == s and e.label == lab]
            assert c["videos"] == len(sel)
            assert c["frames"] == sum(e.n_frames for e in sel)
            assert c["boxes"] == sum(e.n_boxes for e in sel)
    halm = [e for e in entries if e.source == "halmstad"]
    assert len(halm) == 285
    assert sum(1 for e in halm if e.internet_source) == 49


def test_overlap_check_catches_leak():
    entries = load_manifest()
    other = "test" if entries[0].split != "test" else "train"
    leaked = entries + [replace(entries[0], split=other)]
    with pytest.raises(AssertionError, match="appears twice"):
        assert_no_video_overlap(leaked)
    renamed = entries + [replace(entries[0], video_id="other_id")]
    with pytest.raises(AssertionError, match="listed under two ids"):
        assert_no_video_overlap(renamed)


# ------------------------------------------------------------------ split logic
def test_assign_splits_deterministic_and_stratified():
    strata = {f"c{k}": [f"c{k}_v{i:02d}" for i in range(20)] for k in range(3)}
    a = assign_splits(strata, np.random.default_rng(7))
    b = assign_splits({k: list(reversed(v)) for k, v in strata.items()},
                      np.random.default_rng(7))
    assert a == b  # input order does not matter
    for k, units in strata.items():
        got = [a[u] for u in units]
        assert got.count("val") == 3 and got.count("test") == 3 and got.count("train") == 14, k


def test_assign_splits_small_stratum_gets_val_and_test():
    a = assign_splits({"s": ["a", "b", "c"]}, np.random.default_rng(0))
    assert sorted(a.values()) == ["test", "train", "val"]


# --------------------------------------------------------------------- cropping
def test_square_crop_window_inside_frame():
    for box in [Box("drone", 0, 0, 10, 10), Box("bird", 630, 500, 9, 11),
                Box("airplane", 100, 100, 400, 300)]:
        x, y, w, h = square_crop_window(box, (640, 512))
        assert 0 <= x and 0 <= y and x + w <= 640 and y + h <= 512
        assert w == h and w >= 32
    # box centre lies in the crop
    b = Box("drone", 300, 200, 20, 10)
    x, y, w, h = square_crop_window(b, (640, 512))
    assert x <= 310 <= x + w and y <= 205 <= y + h


# ---------------------------------------------------------------- real data
@needs_data
def test_read_labels_known_file():
    from airews.data.halmstad import EXTRACTED_DIRNAME, read_labels

    p = (_data_root() / "halmstad_drone" / "extracted" / EXTRACTED_DIRNAME / "Data"
         / "Video_V" / "V_AIRPLANE_001_LABELS.mat")
    lab = read_labels(p)
    assert lab.n_frames == 327
    first = lab.frames[0]
    assert len(first) == 1 and first[0].visual_class == "airplane"
    # MATLAB [313 205 36 24] (1-based) -> 0-based top-left
    assert (first[0].x, first[0].y, first[0].w, first[0].h) == (312.0, 204.0, 36.0, 24.0)


@needs_data
def test_build_manifest_reproduces_committed():
    from airews.data.visual_manifest import build_manifest

    committed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rebuilt = json.loads(json.dumps(build_manifest(_data_root(), committed["seed"])))
    assert rebuilt == committed


@needs_data
def test_iter_split_samples_smoke():
    pytest.importorskip("cv2")
    from airews.data.visual_dataset import iter_split_samples

    seen = set()
    for i, s in enumerate(iter_split_samples("val", np.random.default_rng(1), frame_step=50)):
        assert s.image.dtype == np.uint8 and s.image.ndim == 3 and s.image.shape[2] == 3
        assert s.image.shape[0] > 0 and s.image.shape[1] > 0
        assert s.label in LABELS
        seen.add(s.label)
        if i > 4000:
            break
    assert seen == LABELS
