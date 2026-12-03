"""Detector metrics: matching rules, confusion bookkeeping, and video-level split hygiene."""

from __future__ import annotations

import math

from airews.data.visual_manifest import load_manifest
from airews.detect import metrics as M


def _frame(video, boxes, bin_="CLOSE"):
    return {"video_id": video, "distance_bin": bin_, "boxes": boxes}


def test_iou_identical_disjoint_and_half():
    assert M.iou_xywh((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert M.iou_xywh((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert math.isclose(M.iou_xywh((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)


def test_match_is_greedy_by_score_and_one_to_one():
    gts = [(0, 0, 10, 10, "drone")]
    preds = [(0, 0, 10, 10, "drone", 0.6), (1, 0, 10, 10, "drone", 0.9)]
    pairs, ghosts, misses = M.match_frame(gts, preds)
    assert pairs == [(0, 1)], "the higher-scoring box takes the ground truth"
    assert ghosts == [0] and misses == []


def test_wrong_class_is_confusion_not_ghost_and_missing_is_none_column():
    frames = [_frame("v1", [(0, 0, 10, 10, "bird"), (50, 50, 10, 10, "drone")])]
    preds = [[(0, 0, 10, 10, "airplane", 0.9)]]
    conf, per_video, _ = M.evaluate(frames, preds, 0.5)
    assert conf[("bird", "airplane")] == 1
    assert conf[("drone", M.NONE)] == 1
    assert conf.get((M.NONE, "airplane"), 0) == 0
    assert sum(per_video["v1"].values()) == 2


def test_score_threshold_filters_before_matching_and_makes_ghosts():
    frames = [_frame("v1", [])]
    preds = [[(0, 0, 5, 5, "drone", 0.4), (9, 9, 5, 5, "drone", 0.8)]]
    assert M.evaluate(frames, preds, 0.5)[0][(M.NONE, "drone")] == 1
    assert M.evaluate(frames, preds, 0.3)[0][(M.NONE, "drone")] == 2


def test_prf_values_and_nan_when_class_never_predicted():
    conf = {("drone", "drone"): 8, ("drone", M.NONE): 2, (M.NONE, "drone"): 2}
    s = M.prf(conf)["drone"]
    assert s["precision"] == 0.8 and s["recall"] == 0.8 and math.isclose(s["f1"], 0.8)
    assert math.isnan(M.prf(conf)["bird"]["precision"]) and M.prf(conf)["bird"]["f1"] == 0.0
    assert math.isclose(M.macro_f1(conf), 0.8 / 4)


def test_halmstad_splits_are_disjoint_by_video():
    by_split: dict[str, set[str]] = {}
    for e in load_manifest():
        if e.source == "halmstad":
            by_split.setdefault(e.split, set()).add(e.video_id)
    assert {"train", "val", "test"} <= set(by_split)
    assert not by_split["train"] & by_split["val"]
    assert not by_split["train"] & by_split["test"]
    assert not by_split["val"] & by_split["test"]
