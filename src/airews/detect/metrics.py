"""Detection metrics at a fixed score threshold: P/R/F1 per class, confusion, by distance bin.

Matching (per frame): greedy by descending score, a prediction matches the unmatched
ground-truth box with the highest IoU >= `iou_thr`, regardless of class. A matched pair
with different classes is a CONFUSION (counts as a miss for the true class and a false
positive for the predicted class); an unmatched prediction is a ghost box (no-object
column); an unmatched ground-truth box is a miss. Bootstrap unit is the VIDEO (rule 6).

Assumptions: [A] iou_thr = 0.5 (the same threshold the dataset paper reports with).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from airews.detect.data import CLASSES

NONE = "none"  # confusion-matrix label for 'no GT' (rows) / 'no prediction' (cols)


def iou_xywh(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_frame(gts, preds, iou_thr: float = 0.5):
    """gts: [(x,y,w,h,cls)], preds: [(x,y,w,h,cls,score)] -> (pairs, ghost_idx, miss_idx)."""
    used: set[int] = set()
    pairs, ghosts = [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][5]):
        best, best_iou = -1, iou_thr
        for gi, g in enumerate(gts):
            if gi in used:
                continue
            v = iou_xywh(g[:4], preds[pi][:4])
            if v >= best_iou:
                best, best_iou = gi, v
        if best >= 0:
            used.add(best)
            pairs.append((best, pi))
        else:
            ghosts.append(pi)
    misses = [gi for gi in range(len(gts)) if gi not in used]
    return pairs, ghosts, misses


def evaluate(
    frames: list[dict], preds_by_frame: list[list], score_thr: float, iou_thr: float = 0.5
):
    """Return counts: confusion[(gt, pred)] and per-video-bin tallies at `score_thr`."""
    conf: dict[tuple[str, str], int] = defaultdict(int)
    per_video: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))
    ghosts_per_video: dict[str, int] = defaultdict(int)
    bin_of: dict[str, str] = {}
    for fr, preds in zip(frames, preds_by_frame, strict=True):
        keep = [p for p in preds if p[5] >= score_thr]
        gts = fr["boxes"]
        pairs, ghosts, misses = match_frame(gts, keep, iou_thr)
        v = fr["video_id"]
        bin_of[v] = fr["distance_bin"] or "n/a"
        for gi, pi in pairs:
            key = (gts[gi][4], keep[pi][4])
            conf[key] += 1
            per_video[v][key] += 1
        for gi in misses:
            conf[(gts[gi][4], NONE)] += 1
            per_video[v][(gts[gi][4], NONE)] += 1
        for pi in ghosts:
            conf[(NONE, keep[pi][4])] += 1
            per_video[v][(NONE, keep[pi][4])] += 1
            ghosts_per_video[v] += 1
    return conf, per_video, bin_of


def prf(conf: dict[tuple[str, str], int]) -> dict[str, dict[str, float]]:
    out = {}
    for c in CLASSES:
        tp = conf.get((c, c), 0)
        fn = sum(n for (g, p), n in conf.items() if g == c and p != c)
        fp = sum(n for (g, p), n in conf.items() if p == c and g != c)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return out


def macro_f1(conf) -> float:
    return float(np.mean([v["f1"] for v in prf(conf).values()]))


def confusion_table(conf) -> dict[str, dict[str, int]]:
    rows = (*CLASSES, NONE)
    return {g: {p: int(conf.get((g, p), 0)) for p in (*CLASSES, NONE)} for g in rows}
