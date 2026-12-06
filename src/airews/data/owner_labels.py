"""Hand-drawn detector boxes on the owner's own clips: the durable store, and its split rule.

**Why this exists.** 31 operator marks (2026-12-05) said the detector names drones wrongly:
16 wrong-class marks, 14 of them a drone called `bird` / `airplane` / `helicopter`. Reading the
full per-class softmax on a `dev` clip settled what kind of problem that is - `airplane 0.945`
against `drone 0.135`, consistently second but 3-7x behind. The model is confidently wrong, not
uncertain, so no threshold, abstention margin or re-ranking rule can recover it. Only training
data can. This module is the collection end of that: hand-drawn boxes on the owner's footage,
in the same shape the detector's own cache already uses.

**Two records, deliberately separate.**

1. The human labels, here: one append-only JSONL per clip under `data/labels/owner/`. Durable,
   reviewable, and never regenerated.
2. The detector cache (JPEG frames + `index_*.json`), which `scripts/build_owner_index.py`
   *derives* from (1). Regenerable, throwaway, and the thing training reads.

Keeping them apart means a cache rebuild can never lose a human judgement, and a labelling
mistake can be corrected without re-decoding anything.

**The split rule, and what it costs** (CLAUDE.md rule 6: split by clip, never by frame - the
AOD-4 capture-session leakage, ~17% of drone validation support sharing a near-identical
sibling with training, is the lesson not to repeat).

A clip already has a role in `docs/data_cards/video_set.md` / `visual_split_v1.json`, resolved
by `airews.eval.video_roles`. Those roles were assigned for **SC8 behaviour checks**, not for
training a detector, so this module defines a second, explicit `detector_role` with one hard
constraint:

    a clip whose video-set role is `test` can NEVER be a detector-training clip.

Otherwise SC8's held-out set would be contaminated by the very model it is meant to judge.
The remaining pool (video-set `dev` / `train` / `val`, plus clips with no row at all) is split
**by clip** into detector `train` and `val`.

The cost, stated rather than buried: a `dev` clip moved into detector-training **stops being a
validation clip** for anything else. That includes `4446375`, the close-range quadcopter clip
this whole effort is named after - once it trains, no number measured on it is an estimate. The
honest held-out evidence for "did the drone confusion improve" is therefore the video-set
`test` clips, scored exactly once, which is why the constraint above is absolute.

Assumptions:
- [A] Boxes are in **source-frame pixels** of the clip, origin top-left, `(x, y, w, h)`. The
  labelling page scales to whatever it displays and converts back before posting; the store
  only accepts source pixels and validates them against the clip's real resolution.
- [A] A frame with no object is a legitimate label (`boxes: []`) and is kept: empty sky is
  exactly the benign footage the project records as missing. `scripts/build_owner_index.py`
  decides whether to emit such frames for training.
- [A] Provenance of the owner's uploads is **not established** for the three `kar_s_k*.mp4`
  clips. Under the 2026-12-02 owner decision this is local course use only, so nothing derived
  from them may be published; `docs/data_cards/owner_clips.md` records that as unresolved
  rather than guessing a licence.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from airews.detect.data import CLASSES
from airews.eval.video_roles import resolve_role

REPO_ROOT = Path(__file__).resolve().parents[3]
LABEL_ROOT = REPO_ROOT / "data" / "labels" / "owner"

DetectorRole = Literal["train", "val", "excluded"]

# Video-set roles a clip may hold and still be usable for detector training. `test` is absent
# on purpose and a test asserts that.
TRAINABLE_VIDEO_ROLES = ("dev", "train", "val", "unrecorded")


class LabelError(ValueError):
    """A box or a frame label that cannot be stored as given."""


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    cls: str

    def __post_init__(self) -> None:
        if self.cls not in CLASSES:
            raise LabelError(f"unknown class {self.cls!r}; use one of {CLASSES}")
        if self.w < 2.0 or self.h < 2.0:
            # torchvision's box head divides by width/height; a degenerate box crashes training.
            # `data_aod4.py` filters these out at index time - better to refuse them at the source.
            raise LabelError(f"box is degenerate ({self.w}x{self.h}); needs w and h >= 2 px")
        if self.x < 0 or self.y < 0:
            raise LabelError(f"box starts outside the frame at ({self.x}, {self.y})")

    def as_list(self) -> list[Any]:
        """The detector cache's own box shape: [x, y, w, h, visual_class]."""
        return [float(self.x), float(self.y), float(self.w), float(self.h), self.cls]


@dataclass(frozen=True)
class FrameLabel:
    clip: str  # repo-relative path of the source clip
    frame_idx: int
    boxes: tuple[Box, ...]
    resolution_wh: tuple[int, int]

    def __post_init__(self) -> None:
        if self.frame_idx < 0:
            raise LabelError(f"frame_idx must be >= 0, got {self.frame_idx}")
        w, h = self.resolution_wh
        if w <= 0 or h <= 0:
            raise LabelError(f"invalid resolution {self.resolution_wh}")
        for b in self.boxes:
            if b.x + b.w > w + 1.0 or b.y + b.h > h + 1.0:
                raise LabelError(
                    f"box {b.as_list()} leaves a {w}x{h} frame; boxes are in SOURCE pixels"
                )


def clip_key(clip: str | Path) -> str:
    """One label file per clip, named from its basename (which `video_roles` also keys on)."""
    # Split on BOTH separators: a Windows path must key the same on Linux CI, where `Path` does
    # not treat a backslash as a separator.
    name = str(clip).replace("\\", "/").rsplit("/", 1)[-1]
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)
    return safe.rsplit(".", 1)[0] or "clip"


def label_path(clip: str | Path, root: Path | None = None) -> Path:
    return (root or LABEL_ROOT) / f"{clip_key(clip)}.jsonl"


def detector_role(clip: str | Path, val_clips: frozenset[str] = frozenset()) -> DetectorRole:
    """`train`, `val` or `excluded` for one clip, from its video-set role plus the val list.

    `excluded` means a video-set `test` clip: it may be *labelled* (the labels are useful as
    held-out evidence) but it never trains anything.
    """
    role = resolve_role(clip).role
    if role not in TRAINABLE_VIDEO_ROLES:
        return "excluded"
    return "val" if Path(str(clip)).name in val_clips else "train"


def append_frame_label(
    label: FrameLabel, *, root: Path | None = None, note: str | None = None
) -> dict[str, Any]:
    """Append one frame's labels. Later lines for the same frame supersede earlier ones."""
    vr = resolve_role(label.clip)
    record: dict[str, Any] = {
        "record": "frame",
        "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "clip": str(label.clip),
        "clip_basename": Path(str(label.clip)).name,
        "frame_idx": label.frame_idx,
        "resolution_wh": list(label.resolution_wh),
        "boxes": [b.as_list() for b in label.boxes],
        "n_boxes": len(label.boxes),
        # The video-set role is stamped at label time AND re-resolved at build time, the same
        # belt-and-braces `marks_to_labels.py` uses: a card row may appear later.
        "video_role": vr.role,
        "video_role_why": vr.why,
        "note": note,
    }
    p = label_path(label.clip, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return record


def read_frame_labels(clip: str | Path, root: Path | None = None) -> Iterator[dict[str, Any]]:
    p = label_path(clip, root)
    if not p.is_file():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def reduce_frame_labels(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Latest line per frame wins; every line stays on disk. Sorted by frame index."""
    latest: dict[int, dict[str, Any]] = {}
    for r in records:
        if r.get("record") == "frame":
            latest[int(r["frame_idx"])] = r
    return [latest[k] for k in sorted(latest)]


def labelled_clips(root: Path | None = None) -> list[str]:
    """Clip paths that have at least one stored frame, newest file first."""
    d = root or LABEL_ROOT
    if not d.is_dir():
        return []
    out: list[tuple[float, str]] = []
    for p in d.glob("*.jsonl"):
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
        clips = {r["clip"] for r in recs if r.get("record") == "frame"}
        for c in clips:
            out.append((p.stat().st_mtime, c))
    return [c for _mt, c in sorted(out, reverse=True)]


def progress(clip: str | Path, root: Path | None = None) -> dict[str, Any]:
    """What has been labelled on one clip, for the page and for an export's honesty section."""
    frames = reduce_frame_labels(list(read_frame_labels(clip, root)))
    boxes = [b for f in frames for b in f["boxes"]]
    per_class: dict[str, int] = {}
    for b in boxes:
        per_class[b[4]] = per_class.get(b[4], 0) + 1
    vr = resolve_role(clip)
    return {
        "clip": str(clip),
        "n_frames_labelled": len(frames),
        "n_empty_frames": sum(1 for f in frames if not f["boxes"]),
        "n_boxes": len(boxes),
        "boxes_per_class": per_class,
        "frame_indices": [f["frame_idx"] for f in frames],
        "video_role": vr.role,
        "video_role_why": vr.why,
        "detector_role_if_trained": detector_role(clip),
        "trainable": vr.role in TRAINABLE_VIDEO_ROLES,
        "trainable_why": (
            "video-set role is `test`: it may be labelled as held-out evidence, but it can "
            "never train anything (CLAUDE.md rule 11)"
            if vr.role == "test"
            else f"video-set role is `{vr.role}`, which may train the detector - note that a "
            "clip moved into training stops being a validation clip for anything else"
        ),
    }
