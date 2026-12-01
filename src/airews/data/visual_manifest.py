"""Split manifest for the RGB visual classifier (ADR-005 s3, s5; task T-5-03).

The split unit is the **video** (never the frame): consecutive frames of one
video are near-duplicates, so a frame-level split would leak (CLAUDE.md rule 6).

Sources:
- Halmstad drone dataset v1.0.0, visible videos only (`Data/Video_V`, 285 videos,
  classes airplane/bird/drone/helicopter). See `docs/data_cards/halmstad_drone.md`.
- `data/video/` cloud clips from `docs/data_cards/video_set.md` (rows 17-20) as
  the "background" (rejection) class. Their split follows that card's dev/test
  column: dev clips go to train/val, test clips go to test, so the clips that
  T-5-07 treats as test stay unseen by training.

Assumptions:
- [A] Split fractions train/val/test = 0.70/0.15/0.15 per stratum, stratum =
  (class, distance bin from `Video_dataset_description.xlsx`), seed 20261201.
  Within a stratum with n >= 3 videos, val and test get at least one video each.
- [A] Halmstad videos are treated as independent units. Several videos may come
  from the same flight session (the dataset gives no session id), so a split by
  video can still be optimistic; this is recorded as an open issue in the card.
- [A] 49 visible videos (11 airplane, 38 helicopter) are marked in the xlsx as
  taken from a YouTube channel; they are kept and flagged
  (`internet_source`), so a consumer can exclude them.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from airews.data.halmstad import (
    DATASET_VERSION,
    EXTRACTED_DIRNAME,
    HALMSTAD_CLASS_MAP,
    ZIP_MD5,
    read_labels,
)

MANIFEST_VERSION = "visual_split_v1"
DEFAULT_SEED = 20261201
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = ("train", "val", "test")
BACKGROUND = "background"
MANIFEST_PATH = Path(__file__).with_name("manifests") / f"{MANIFEST_VERSION}.json"

# docs/data_cards/video_set.md rows 17-20 (cloud), SHA256 verified 2026-12-01 (T-5-03).
# The card's dev/test column decides the split; the two dev clips are split one
# to train, one to val, so val has a background clip too.
CLOUD_CLIPS: tuple[tuple[str, str, str], ...] = (
    ("6772135-uhd_3840_2160_30fps.mp4",
     "501527fff70a26666db87ab65223ed4566df1ed81c5c5c9f8cad2c84b8f13a9f", "train"),
    ("9011099-hd_1080_1920_30fps.mp4",
     "a76e13095a41d7925dd33662124cf313b8d5b91305cbe464a5e28ea5c01b5f58", "val"),
    ("4562019-hd_1080_1920_30fps.mp4",
     "13ea7c7003f9c64cfb0fba365bc56f9e65d74469351c545a79a3c6cb088acc46", "test"),
    ("15322657-hd_1080_1920_30fps.mp4",
     "72c70ffc67ba5fb26b880be13339bb9dd9b252d67d4e44603a4402daec5cefb9", "test"),
)


@dataclass(frozen=True)
class ManifestEntry:
    video_id: str  # split key (unique across sources)
    source: str  # "halmstad" | "video_set"
    relpath: str  # posix path relative to the data root (data/)
    labels_relpath: str | None
    label: str  # VisualClass or "background"
    split: str
    stratum: str
    distance_bin: str | None
    internet_source: str | None
    n_frames: int
    n_boxes: int
    sha256: str | None = None


# --------------------------------------------------------------------------- xlsx
def _read_xlsx_rows(path: Path) -> list[list[str]]:
    """Minimal stdlib reader for the first sheet of an .xlsx (strings and numbers)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str]] = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        cells: dict[int, str] = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r", "A")).group(0)  # type: ignore[union-attr]
            ci = 0
            for ch in col:
                ci = ci * 26 + (ord(ch) - 64)
            v = c.find("m:v", ns)
            text = "" if v is None or v.text is None else v.text
            if c.get("t") == "s" and text:
                text = shared[int(text)]
            elif c.get("t") == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            cells[ci - 1] = text
        if cells:
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    return rows


def read_halmstad_description(xlsx_path: Path) -> dict[str, dict[str, str | None]]:
    """Map visible video id (e.g. "V_DRONE_005") -> distance bin and internet source."""
    rows = _read_xlsx_rows(xlsx_path)
    header = [h.strip().upper() for h in rows[0]]
    i_sensor, i_class, i_num = header.index("SENSOR"), header.index("CLASS"), header.index("NUMBER")
    i_dist = next(i for i, h in enumerate(header) if h.startswith("DISTANCE"))
    i_src = next(i for i, h in enumerate(header) if "SOURCE" in h)
    out: dict[str, dict[str, str | None]] = {}
    for r in rows[1:]:
        r = r + [""] * (len(header) - len(r))
        if r[i_sensor].strip() != "V":
            continue
        vid = f"V_{r[i_class].strip().upper()}_{int(float(r[i_num])):03d}"
        extra = r[i_src].strip()
        out[vid] = {
            "distance_bin": r[i_dist].strip().upper() or None,
            "internet_source": extra if extra.lower().startswith("http") else None,
            "drone_type": extra if extra and not extra.lower().startswith("http") else None,
        }
    return out


# ------------------------------------------------------------------------- split
def assign_splits(
    strata: dict[str, list[str]], rng: np.random.Generator
) -> dict[str, str]:
    """Assign each unit (video id) of each stratum to train/val/test.

    Deterministic given `rng`. Units are sorted before shuffling so the result
    does not depend on input order.
    """
    out: dict[str, str] = {}
    for key in sorted(strata):
        units = sorted(strata[key])
        rng.shuffle(units)
        n = len(units)
        n_val = int(round(SPLIT_FRACTIONS["val"] * n))
        n_test = int(round(SPLIT_FRACTIONS["test"] * n))
        if n >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for i, u in enumerate(units):
            out[u] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return out


def assert_no_video_overlap(entries: list[ManifestEntry]) -> None:
    """Raise AssertionError if any video id is listed twice or in two splits."""
    seen: dict[str, str] = {}
    paths: dict[str, str] = {}
    for e in entries:
        assert e.split in SPLITS, f"{e.video_id}: unknown split {e.split!r}"
        assert e.video_id not in seen, (
            f"video {e.video_id} appears twice (splits {seen[e.video_id]} and {e.split})"
        )
        assert e.relpath not in paths, (
            f"file {e.relpath} listed under two ids ({paths[e.relpath]}, {e.video_id})"
        )
        seen[e.video_id] = e.split
        paths[e.relpath] = e.video_id


# ----------------------------------------------------------------------- builder
def build_manifest(data_root: Path, seed: int = DEFAULT_SEED) -> dict:
    """Build the manifest from the local data (reads labels; does not decode video).

    `n_frames` for Halmstad = number of LabelData rows, which equals the decoded
    frame count for all 285 visible videos [V T-5-03]. For cloud clips it is the
    decoded frame count measured in T-5-03 (OpenCV), stored in `CLOUD_FRAME_COUNTS`.
    """
    hroot = data_root / "halmstad_drone" / "extracted" / EXTRACTED_DIRNAME
    vdir = hroot / "Data" / "Video_V"
    desc = read_halmstad_description(hroot / "Data" / "Video_dataset_description.xlsx")

    halm: dict[str, dict] = {}
    for mp4 in sorted(vdir.glob("V_*.mp4")):
        vid = mp4.stem
        raw_cls = vid.split("_")[1]
        if raw_cls not in HALMSTAD_CLASS_MAP:
            raise ValueError(f"unexpected class in file name {mp4.name}")
        if vid not in desc:
            raise ValueError(f"{vid} missing from Video_dataset_description.xlsx")
        labels = read_labels(mp4.with_name(f"{vid}_LABELS.mat"))
        cls = HALMSTAD_CLASS_MAP[raw_cls]
        foreign = {b.visual_class for f in labels.frames for b in f} - {cls}
        if foreign:
            raise ValueError(f"{vid}: boxes of other classes {sorted(foreign)}")
        halm[vid] = {
            "cls": cls,
            "relpath": mp4.relative_to(data_root).as_posix(),
            "labels_relpath": mp4.with_name(f"{vid}_LABELS.mat").relative_to(data_root).as_posix(),
            "n_frames": labels.n_frames,
            "n_boxes": sum(len(f) for f in labels.frames),
            **desc[vid],
        }

    strata: dict[str, list[str]] = {}
    for vid, h in halm.items():
        strata.setdefault(f"{h['cls']}|{h['distance_bin']}", []).append(vid)
    split_of = assign_splits(strata, np.random.default_rng(seed))

    entries = [
        ManifestEntry(
            video_id=vid, source="halmstad", relpath=h["relpath"],
            labels_relpath=h["labels_relpath"], label=h["cls"], split=split_of[vid],
            stratum=f"{h['cls']}|{h['distance_bin']}", distance_bin=h["distance_bin"],
            internet_source=h["internet_source"], n_frames=h["n_frames"],
            n_boxes=h["n_boxes"],
        )
        for vid, h in sorted(halm.items())
    ]
    for fname, sha, split in CLOUD_CLIPS:
        entries.append(ManifestEntry(
            video_id=f"pexels_{fname.split('-')[0]}", source="video_set",
            relpath=f"video/{fname}", labels_relpath=None, label=BACKGROUND, split=split,
            stratum=f"{BACKGROUND}|video_set", distance_bin=None, internet_source=None,
            n_frames=CLOUD_FRAME_COUNTS[fname], n_boxes=0, sha256=sha,
        ))
    assert_no_video_overlap(entries)
    return {
        "manifest_version": MANIFEST_VERSION,
        "task": "T-5-03",
        "seed": seed,
        "split_fractions": SPLIT_FRACTIONS,
        "split_unit": "video",
        "sources": {
            "halmstad": {"version": DATASET_VERSION, "zip_md5": ZIP_MD5,
                         "subset": "Data/Video_V (visible only)"},
            "video_set": {"card": "docs/data_cards/video_set.md", "rows": "17-20 (cloud)"},
        },
        "counts": summarize(entries),
        "entries": [asdict(e) for e in entries],
    }


# Decoded frame counts of the cloud clips (OpenCV 5.0.0, 2026-12-01, T-5-03).
CLOUD_FRAME_COUNTS = {
    "6772135-uhd_3840_2160_30fps.mp4": 454,
    "9011099-hd_1080_1920_30fps.mp4": 456,
    "4562019-hd_1080_1920_30fps.mp4": 395,
    "15322657-hd_1080_1920_30fps.mp4": 1766,
}


def summarize(entries: list[ManifestEntry]) -> dict[str, dict[str, dict[str, int]]]:
    """Per split, per label: videos, frames, boxes (= crops at frame_step 1)."""
    out: dict[str, dict[str, dict[str, int]]] = {s: {} for s in SPLITS}
    for e in entries:
        d = out[e.split].setdefault(e.label, {"videos": 0, "frames": 0, "boxes": 0})
        d["videos"] += 1
        d["frames"] += e.n_frames
        d["boxes"] += e.n_boxes
    return out


# ------------------------------------------------------------------------ reading
def load_manifest(path: str | Path | None = None) -> list[ManifestEntry]:
    """Load the committed manifest and check the no-overlap invariant."""
    p = Path(path) if path is not None else MANIFEST_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    entries = [ManifestEntry(**e) for e in data["entries"]]
    assert_no_video_overlap(entries)
    return entries


def main() -> None:  # pragma: no cover - CLI
    import argparse

    ap = argparse.ArgumentParser(description="Build the visual-classifier split manifest.")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=MANIFEST_PATH)
    a = ap.parse_args()
    m = build_manifest(a.data_root, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(m["counts"], indent=1))


if __name__ == "__main__":  # pragma: no cover
    main()
