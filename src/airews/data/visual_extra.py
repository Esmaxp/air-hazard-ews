"""Extra training crops for the RGB visual classifier: AOD-4 (task T-6-20).

Dataset: "AOD 4: Dataset for Air Borne Object Detection", Soni, Shah, Joshi,
Mendeley Data v1, DOI 10.17632/cd5z895tr2.1, licence CC BY 4.0. Companion paper:
Soni et al., "Introducing AOD 4: A dataset for air borne object detection",
*Data in Brief* 56:110801 (2024). `docs/data_cards/aod4.md` holds the verified
licence wording, the checksums and the third-party-provenance caveat.

Why: the classifier trained on Halmstad alone (one camera, small distant
targets) labels real birds "helicopter". AOD-4 adds the same four classes from
many cameras, ranges and lighting conditions.

This module yields the **same** `VisualSample` crops as
`airews.data.visual_dataset`, with the same crop geometry
(`airews.data.halmstad.square_crop_window`, square side max(32, 1.5 x box)), so
a trainer can concatenate both sources.

Assumptions:
- [A] The archive is read **in place** (`data/visual_extra/aod4/AOD_4.zip`), never
  extracted, so the checksum in the data card keeps describing exactly what is
  loaded. Images are decoded from the zip bytes with OpenCV (lazy import).
- [A] Labels come from the PASCAL VOC XML export (the archive ships COCO, YOLO
  and TFRecord exports of the same boxes). VOC corners (xmin, ymin, xmax, ymax)
  are converted to 0-based (x, y, w, h) and clipped to the image.
- [A] Split unit = **source group**, never the image. AOD-4 was built by cutting
  videos into frames plus adding still photos, and Roboflow augmentation copied
  single photos up to 7 times, so an image-level split leaks. Verified in
  T-6-20: 281 source images occur in more than one of the authors' own
  train/valid/test folders, so **the authors' split is not used** - it is only
  recorded as provenance (`author_split`).
- [A] Group key (`source_group`): the file stem without Roboflow's
  `_jpg.rf.<hex>` suffix and without the trailing frame counter of the three
  sequence families below; still photos keep their full stem (one photo = one
  group), with a trailing `-<1-2 digits>` augmentation-copy marker removed.
- [A] Source families are recognised from the stem: `antiuav`
  (`YYYYMMDD_HHMMSS_<cam>_<seq>_<frame>`), `youtube8m` (`yt-<video id>-<frame>`),
  `halmstad_like` (`V_<CLASS>_<id>_<frame>`), `stock_photo`
  (`pexels-...` / `...-unsplash`), else `other`.
- [V] **AOD-4 re-exports Halmstad frames.** 4,942 images carry Halmstad's
  visible-video naming (`V_<CLASS>_<AAA><G>_<FFF>`); all of them obey the
  Halmstad video-numbering rule (`halmstad_video_id`), and they map to 185 of
  the 285 Halmstad visible videos, of which 29 are in our frozen **test** split
  and 28 in **val**. Three filters are therefore on by default
  (`is_excluded`): the family itself is off (`DEFAULT_FAMILIES`), any image
  tracing to a Halmstad val/test (or unresolvable) video is dropped even when
  the family is switched on, and any image whose stem carries a
  `docs/data_cards/video_set.md` clip id is dropped (0 in the pinned archive,
  checked). Switching a filter off is only allowed for an experiment that
  reports no Halmstad or SC8 validation/test number (CLAUDE.md rules 6, 11).
- [A] Groups are stratified by (source family, dominant class) and split 70/15/15 with
  `airews.data.visual_manifest.assign_splits` (seed `DEFAULT_SEED`), i.e. the
  same routine, fractions and seed as the Halmstad manifest.
- [A] Images whose annotation has no object (the paper's "null" images) are
  skipped. They are not used as background crops: this project's background
  class means "sky/cloud without a target" and the null images are not verified
  to be sky.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from airews.data.halmstad import Box, VisualSample, square_crop_window
from airews.data.visual_manifest import DEFAULT_SEED, SPLIT_FRACTIONS, SPLITS, assign_splits
from contracts._base import VisualClass

# --------------------------------------------------------------------- identity
AOD4_RELDIR = "visual_extra/aod4"
AOD4_ZIP_NAME = "AOD_4.zip"
AOD4_VERSION = "v1"  # Mendeley Data 10.17632/cd5z895tr2.1, published 2024-06-11
AOD4_ZIP_SIZE = 1_921_835_727  # bytes [V 2026-12-01, Mendeley file API and local file]
AOD4_ZIP_SHA256 = "fac56b9c0494312bcd4c63dfefcbcd8ed07ab55d4b00584131c0b55273d24518"
AOD4_DOWNLOAD_URL = (
    "https://data.mendeley.com/public-files/datasets/cd5z895tr2/files/"
    "fb36418a-ca4d-4628-8e42-c6e5b2575ac2/file_downloaded"
)

MANIFEST_VERSION = "visual_extra_aod4_split_v1"
MANIFEST_PATH = Path(__file__).with_name("manifests") / f"{MANIFEST_VERSION}.json"

VOC_DIR_MARKER = "pascal voc annotation format"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

#: AOD-4 VOC class names (lower-cased) -> project `VisualClass`.
AOD4_CLASS_MAP: dict[str, VisualClass] = {
    "airplane": "airplane",
    "aeroplane": "airplane",
    "plane": "airplane",
    "helicopter": "helicopter",
    "drone": "drone",
    "uav": "drone",
    "bird": "bird",
}
CLASSES: tuple[VisualClass, ...] = ("airplane", "bird", "drone", "helicopter")

ALL_FAMILIES: tuple[str, ...] = (
    "antiuav", "youtube8m", "halmstad_like", "stock_photo", "other"
)
#: Default: everything except the Halmstad re-exports (see module [A]).
DEFAULT_FAMILIES: tuple[str, ...] = tuple(f for f in ALL_FAMILIES if f != "halmstad_like")

_RF_SUFFIX = re.compile(r"_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_EXT_TAIL = re.compile(r"_(?:jpg|jpeg|png)$", re.IGNORECASE)
_FRAME_TAIL = re.compile(r"[_\-]\d{1,6}$")
_COPY_TAIL = re.compile(r"-\d{1,2}$")
_ANTIUAV = re.compile(r"^\d{8}_\d{6}_")
_HALMSTAD_LIKE = re.compile(r"^V_(?:AIRPLANE|BIRD|DRONE|HELICOPTER)_\d", re.IGNORECASE)
_DIGIT_RUN = re.compile(r"\d+")

# --- Halmstad provenance -----------------------------------------------------
# Number of Halmstad **visible** videos per class and the offset of each class in
# the concatenation airplane -> bird -> drone -> helicopter (= 285 videos), from
# docs/data_cards/halmstad_drone.md [V]. AOD-4 stems of the `halmstad_like`
# family are `V_<CLASS>_<AAA><G>_<FFF>` with AAA the class-local video number and
# G = offset(class) + AAA; all 4,942 such stems obey this rule [V T-6-20].
HALMSTAD_VIDEO_COUNTS: dict[str, int] = {
    "AIRPLANE": 59, "BIRD": 51, "DRONE": 114, "HELICOPTER": 61,
}
HALMSTAD_GLOBAL_OFFSET: dict[str, int] = {
    "AIRPLANE": 0, "BIRD": 59, "DRONE": 110, "HELICOPTER": 224,
}
_HALMSTAD_STEM = re.compile(r"^V_(AIRPLANE|BIRD|DRONE|HELICOPTER)_(\d{3})(\d+)_(\d{1,4})$")
#: Halmstad split marker for a `halmstad_like` image whose video cannot be resolved.
HALMSTAD_SPLIT_UNKNOWN = "unknown"
#: Halmstad splits whose videos must never contribute AOD-4 training crops.
PROTECTED_HALMSTAD_SPLITS: frozenset[str] = frozenset({"val", "test", HALMSTAD_SPLIT_UNKNOWN})

# --- video_set provenance ----------------------------------------------------
#: Pexels / Pixabay ids of every clip in docs/data_cards/video_set.md (rows 1-20).
#: The `test` rows are the SC8 test clips; the dev rows are already training or
#: validation data. An AOD-4 image whose stem contains one of these ids would
#: duplicate one of our own clips, so it is excluded by default.
VIDEO_SET_TEST_CLIP_IDS: frozenset[str] = frozenset({
    "28873692", "178999", "10406882", "854359", "4078248", "29268886",  # rows 2,4,7,8,11,12
    "9239761", "138891", "4562019", "15322657",  # rows 15,16,19,20
})
VIDEO_SET_DEV_CLIP_IDS: frozenset[str] = frozenset({
    "31913417", "9623271", "11989125", "8723067", "33096381", "4446375",
    "4457089", "8995529", "6772135", "9011099",
})
VIDEO_SET_CLIP_IDS: frozenset[str] = VIDEO_SET_TEST_CLIP_IDS | VIDEO_SET_DEV_CLIP_IDS


class Aod4FormatError(RuntimeError):
    """The archive does not have the expected AOD-4 layout."""


@dataclass(frozen=True)
class Aod4Image:
    """One annotated AOD-4 image inside the archive."""

    image_id: str  # file stem (unique inside the archive)
    group: str  # split key: source sequence or single photo
    family: str  # one of ALL_FAMILIES
    image_name: str  # member name inside the zip
    xml_name: str  # member name inside the zip
    author_split: str  # the authors' own folder: train | valid | test (provenance only)
    frame_wh: tuple[int, int]
    boxes: tuple[Box, ...]
    halmstad_video_id: str | None = None  # e.g. "V_DRONE_101" for halmstad_like images
    halmstad_split: str | None = None  # that video's split in visual_split_v1
    video_set_clip_id: str | None = None  # a clip id of docs/data_cards/video_set.md


# ------------------------------------------------------------------ zip access
def aod4_zip_path(data_root: str | Path | None = None) -> Path:
    """Path of the pinned AOD-4 archive under the data root."""
    from airews.data.visual_dataset import resolve_data_root

    return resolve_data_root(data_root) / AOD4_RELDIR / AOD4_ZIP_NAME


def file_sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    """SHA256 of a file (to check the archive against the data card)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=4)
def _open_zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def open_aod4(data_root: str | Path | None = None) -> zipfile.ZipFile:
    """Open the AOD-4 archive read-only (cached per path)."""
    p = aod4_zip_path(data_root)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} not found; fetch it with "
            "`python -m airews.data.visual_extra --download` (see docs/data_cards/aod4.md)"
        )
    return _open_zip(str(p))


# ------------------------------------------------------------- names and groups
def source_family(stem: str) -> str:
    """Which upstream source a file stem comes from (see module [A])."""
    base = _EXT_TAIL.sub("", _RF_SUFFIX.sub("", stem))
    if base.startswith("yt-"):
        return "youtube8m"
    if _ANTIUAV.match(base):
        return "antiuav"
    if _HALMSTAD_LIKE.match(base):
        return "halmstad_like"
    low = base.lower()
    if low.startswith("pexels") or "unsplash" in low:
        return "stock_photo"
    return "other"


def source_group(stem: str) -> str:
    """Split key of one image: its source sequence (or the single photo).

    `20190925_101846_1_1_000_jpg.rf.497f3eb5...` -> `20190925_101846_1_1`
    `yt-0BFf4YWpzHM-0357_jpg.rf.<hex>`           -> `yt-0BFf4YWpzHM`
    `V_AIRPLANE_0011_073_png_jpg.rf.<hex>`       -> `V_AIRPLANE_0011`
    `pexels-brett-sayles-6850336_jpg.rf.<hex>`   -> `pexels-brett-sayles-6850336`
    """
    base = _EXT_TAIL.sub("", _RF_SUFFIX.sub("", stem)).strip("-_. ")
    if not base:
        return stem
    if source_family(stem) in {"antiuav", "youtube8m", "halmstad_like"}:
        stripped = _FRAME_TAIL.sub("", base)
        return stripped if re.search(r"[A-Za-z0-9]", stripped) else base
    # Still photos: drop an augmentation-copy marker such as "...-unsplash-1"
    # or "pexels-luis-zheji-2184212-1" (but never a photo id like "-2184212").
    m = _COPY_TAIL.search(base)
    if m:
        head = base[: m.start()]
        if head.lower().endswith("unsplash") or re.search(r"\d{4}$", head):
            return head
    return base


def halmstad_video_id(stem: str) -> str | None:
    """The Halmstad visible video an AOD-4 stem came from, or None.

    Returns a Halmstad `video_id` as used by `visual_split_v1`
    (e.g. `V_DRONE_101`). Returns None for stems of other families; returns
    None **also** for a `halmstad_like` stem that does not obey the numbering
    rule, in which case the caller must treat the image as unresolved and
    exclude it (fail closed), see `halmstad_provenance`.
    """
    base = _EXT_TAIL.sub("", _RF_SUFFIX.sub("", stem))
    m = _HALMSTAD_STEM.match(base)
    if m is None:
        return None
    cls, local, glob = m.group(1), int(m.group(2)), int(m.group(3))
    if not 1 <= local <= HALMSTAD_VIDEO_COUNTS[cls]:
        return None
    if glob != HALMSTAD_GLOBAL_OFFSET[cls] + local:
        return None
    return f"V_{cls}_{local:03d}"


@lru_cache(maxsize=1)
def halmstad_split_of_video() -> dict[str, str]:
    """video_id -> split of the frozen Halmstad manifest (`visual_split_v1`)."""
    from airews.data.visual_manifest import load_manifest as load_halmstad_manifest

    return {
        e.video_id: e.split for e in load_halmstad_manifest() if e.source == "halmstad"
    }


def halmstad_provenance(stem: str, family: str) -> tuple[str | None, str | None]:
    """(halmstad_video_id, halmstad_split) of one AOD-4 stem.

    For a `halmstad_like` stem the split comes from the frozen Halmstad
    manifest; an unresolvable stem gets `HALMSTAD_SPLIT_UNKNOWN` so that the
    default filter drops it. Other families get (None, None).
    """
    if family != "halmstad_like":
        return None, None
    vid = halmstad_video_id(stem)
    if vid is None:
        return None, HALMSTAD_SPLIT_UNKNOWN
    return vid, halmstad_split_of_video().get(vid, HALMSTAD_SPLIT_UNKNOWN)


def video_set_clip_id(stem: str) -> str | None:
    """The `video_set.md` clip id an AOD-4 stem refers to, or None.

    Stock-photo stems carry the platform id as a digit run
    (`pexels-10906153`, `pexels-brett-sayles-6850336`), so a digit run equal to
    one of our clip ids means the image may be a frame of one of our own clips.
    Roboflow's hex suffix is stripped first, so hex digits cannot cause a false
    match.
    """
    base = _EXT_TAIL.sub("", _RF_SUFFIX.sub("", stem))
    for run in _DIGIT_RUN.findall(base):
        if run in VIDEO_SET_CLIP_IDS:
            return run
    return None


# ------------------------------------------------------------------ VOC parsing
def parse_voc(data: bytes, *, where: str) -> tuple[tuple[Box, ...], tuple[int, int]]:
    """Parse one PASCAL VOC annotation: boxes (0-based x, y, w, h) and (width, height).

    An unknown class name raises `Aod4FormatError` (never silently relabelled).
    """
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise Aod4FormatError(f"{where}: invalid XML ({exc})") from exc
    size = root.find("size")
    if size is None:
        raise Aod4FormatError(f"{where}: annotation without <size>")
    try:
        fw = int(float(size.findtext("width", "")))
        fh = int(float(size.findtext("height", "")))
    except ValueError as exc:
        raise Aod4FormatError(f"{where}: bad <size> ({exc})") from exc
    if fw <= 0 or fh <= 0:
        raise Aod4FormatError(f"{where}: bad frame size {fw}x{fh}")
    boxes: list[Box] = []
    for obj in root.findall("object"):
        raw = (obj.findtext("name") or "").strip().lower()
        if raw not in AOD4_CLASS_MAP:
            raise Aod4FormatError(f"{where}: unknown class name {raw!r}")
        bnd = obj.find("bndbox")
        if bnd is None:
            raise Aod4FormatError(f"{where}: object without <bndbox>")
        try:
            x1, x2 = sorted((float(bnd.findtext("xmin", "")), float(bnd.findtext("xmax", ""))))
            y1, y2 = sorted((float(bnd.findtext("ymin", "")), float(bnd.findtext("ymax", ""))))
        except ValueError as exc:
            raise Aod4FormatError(f"{where}: non-numeric box ({exc})") from exc
        x1, y1 = max(x1, 0.0), max(y1, 0.0)
        x2, y2 = min(x2, float(fw)), min(y2, float(fh))
        if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
            continue  # degenerate or fully clipped box
        boxes.append(Box(AOD4_CLASS_MAP[raw], x1, y1, x2 - x1, y2 - y1))
    return tuple(boxes), (fw, fh)


# ---------------------------------------------------------------- archive index
def _author_split(name: str) -> str:
    """The authors' own folder a member sits in (provenance only, never a split)."""
    for part in name.split("/"):
        low = part.lower()
        if low in {"train", "valid", "validation", "val", "test"}:
            return "valid" if low in {"validation", "val"} else low
    return "unknown"


def index_archive(zf: zipfile.ZipFile) -> list[Aod4Image]:
    """Pair every PASCAL VOC annotation with its image by stem and read its boxes.

    Images are matched by stem anywhere outside the annotation folders, so the
    exact image-folder layout is not hard-coded.
    """
    xmls: dict[str, str] = {}
    images: dict[str, str] = {}
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        low = name.lower()
        stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if VOC_DIR_MARKER in low and low.endswith(".xml"):
            xmls.setdefault(stem, name)
        elif low.endswith(IMAGE_SUFFIXES) and "annotation" not in low:
            images.setdefault(stem, name)
    if not xmls:
        raise Aod4FormatError(f"no '{VOC_DIR_MARKER}' XML members in the archive")
    if not images:
        raise Aod4FormatError("no image members in the archive")

    out: list[Aod4Image] = []
    missing = 0
    for stem in sorted(xmls):
        image_name = images.get(stem)
        if image_name is None:
            missing += 1
            continue
        xml_name = xmls[stem]
        boxes, wh = parse_voc(zf.read(xml_name), where=xml_name)
        if not boxes:
            continue  # "null" image [A]
        family = source_family(stem)
        hal_vid, hal_split = halmstad_provenance(stem, family)
        out.append(
            Aod4Image(
                image_id=stem,
                group=source_group(stem),
                family=family,
                image_name=image_name,
                xml_name=xml_name,
                author_split=_author_split(xml_name),
                frame_wh=wh,
                boxes=boxes,
                halmstad_video_id=hal_vid,
                halmstad_split=hal_split,
                video_set_clip_id=video_set_clip_id(stem),
            )
        )
    if missing > len(xmls) // 20:
        raise Aod4FormatError(
            f"{missing} of {len(xmls)} annotations have no matching image; "
            "this is not the pinned archive layout"
        )
    return out


@lru_cache(maxsize=2)
def _index_cached(zip_path: str) -> tuple[Aod4Image, ...]:
    return tuple(index_archive(_open_zip(zip_path)))


def load_index(data_root: str | Path | None = None) -> tuple[Aod4Image, ...]:
    """Index of the local archive (cached per zip path)."""
    open_aod4(data_root)  # existence check and clear error message
    return _index_cached(str(aod4_zip_path(data_root)))


# ----------------------------------------------------------------------- splits
def assert_no_group_overlap(
    split_of: dict[str, str], entries: Sequence[Aod4Image]
) -> None:
    """Raise AssertionError if the split is not a clean partition by source group.

    Checks, in this order: every split name is known; every indexed image has a
    group in the manifest; no image id is listed twice; no zip member is used
    under two groups (which would put one source image in two splits); the group
    sets of the three splits are pairwise disjoint.
    """
    for g, s in split_of.items():
        assert s in SPLITS, f"group {g}: unknown split {s!r}"
    groups_of_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    seen_ids: set[str] = set()
    group_of_member: dict[str, str] = {}
    for e in entries:
        assert e.group in split_of, f"image {e.image_id}: group {e.group!r} not in the manifest"
        groups_of_split[split_of[e.group]].add(e.group)
        assert e.image_id not in seen_ids, f"image {e.image_id} listed twice"
        seen_ids.add(e.image_id)
        prev = group_of_member.setdefault(e.image_name, e.group)
        assert prev == e.group, (
            f"zip member {e.image_name} is used by groups {prev} and {e.group} "
            f"(splits {split_of[prev]} and {split_of[e.group]})"
        )
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                shared = groups_of_split[a] & groups_of_split[b]
                assert not shared, f"groups in both {a} and {b}: {sorted(shared)[:5]}"


def _dominant_class(labels: Counter) -> str:
    return sorted(labels.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def build_manifest(data_root: str | Path | None = None, seed: int = DEFAULT_SEED) -> dict:
    """Index the archive, split its source groups and summarise the result."""
    entries = load_index(data_root)

    labels_of_group: dict[str, Counter] = {}
    family_of_group: dict[str, str] = {}
    for e in entries:
        labels_of_group.setdefault(e.group, Counter()).update(
            b.visual_class for b in e.boxes
        )
        family_of_group[e.group] = e.family
    # Stratify by (family, dominant class) so every split sees every source family.
    strata: dict[str, list[str]] = {}
    for g, labels in labels_of_group.items():
        strata.setdefault(f"{family_of_group[g]}|{_dominant_class(labels)}", []).append(g)
    split_of = assign_splits(strata, np.random.default_rng(seed))
    assert_no_group_overlap(split_of, entries)

    images_per_group = Counter(e.group for e in entries)
    groups = {
        g: {
            "split": split_of[g],
            "family": family_of_group[g],
            "n_images": images_per_group[g],
            "boxes": {c: labels_of_group[g][c] for c in CLASSES if labels_of_group[g][c]},
        }
        for g in sorted(split_of)
    }
    return {
        "manifest_version": MANIFEST_VERSION,
        "task": "T-6-20",
        "source": {
            "name": "AOD-4",
            "doi": "10.17632/cd5z895tr2.1",
            "version": AOD4_VERSION,
            "licence": "CC BY 4.0",
            "zip_name": AOD4_ZIP_NAME,
            "zip_size_bytes": AOD4_ZIP_SIZE,
            "zip_sha256": AOD4_ZIP_SHA256,
            "card": "docs/data_cards/aod4.md",
        },
        "seed": seed,
        "split_fractions": SPLIT_FRACTIONS,
        "split_unit": "source_group",
        "stratified_by": "family|dominant_class",
        "default_families": list(DEFAULT_FAMILIES),
        "excluded_by_default": [
            "family halmstad_like",
            "any image tracing to a Halmstad val/test video",
            "any image carrying a video_set.md clip id",
        ],
        "n_annotated_images": len(entries),
        "counts": split_counts(split_of, entries),
        "counts_loader_defaults": split_counts(
            split_of, entries, families=DEFAULT_FAMILIES, apply_guards=True
        ),
        "provenance": provenance_summary(entries),
        "groups": groups,
    }


def split_counts(
    split_of: dict[str, str],
    entries: Sequence[Aod4Image],
    *,
    families: Sequence[str] = ALL_FAMILIES,
    apply_guards: bool = False,
) -> dict[str, dict[str, int]]:
    """Per split: groups, images and crops (= boxes) per class.

    With `apply_guards` the Halmstad val/test and `video_set` filters of
    `is_excluded` are applied too, so the numbers equal what
    `iter_split_samples` yields with its defaults.
    """
    out = {
        s: {"groups": 0, "images": 0, **{c: 0 for c in CLASSES}}
        for s in SPLITS
    }
    seen_groups: dict[str, set[str]] = {s: set() for s in SPLITS}
    for e in entries:
        if is_excluded(
            e,
            families=families,
            exclude_halmstad_valtest=apply_guards,
            exclude_video_set_clips=apply_guards,
        ):
            continue
        s = split_of[e.group]
        seen_groups[s].add(e.group)
        out[s]["images"] += 1
        for b in e.boxes:
            out[s][b.visual_class] += 1
    for s in SPLITS:
        out[s]["groups"] = len(seen_groups[s])
    return out


def provenance_summary(entries: Sequence[Aod4Image]) -> dict:
    """What the archive re-exports from data we already use (T-6-20 finding)."""
    hal = [e for e in entries if e.family == "halmstad_like"]
    by_split = Counter(e.halmstad_split or "n/a" for e in hal)
    videos_by_split: dict[str, set[str]] = {}
    for e in hal:
        videos_by_split.setdefault(e.halmstad_split or "n/a", set()).add(
            e.halmstad_video_id or "unresolved"
        )
    return {
        "halmstad_like_images": len(hal),
        "halmstad_like_images_by_halmstad_split": dict(sorted(by_split.items())),
        "halmstad_videos_referenced": {
            k: len(v) for k, v in sorted(videos_by_split.items())
        },
        "excluded_halmstad_valtest_images": sum(
            1 for e in hal if e.halmstad_split in PROTECTED_HALMSTAD_SPLITS
        ),
        "video_set_clip_matches": dict(
            sorted(Counter(
                e.video_set_clip_id for e in entries if e.video_set_clip_id
            ).items())
        ),
    }


def load_manifest(path: str | Path | None = None) -> dict:
    """Load the committed split manifest (group -> split, family, counts)."""
    p = Path(path) if path is not None else MANIFEST_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"{p}: manifest version {data.get('manifest_version')!r} not supported")
    return data


def split_map(manifest: dict | None = None) -> dict[str, str]:
    """group -> split from a manifest (the committed one by default)."""
    m = manifest if manifest is not None else load_manifest()
    return {g: info["split"] for g, info in m["groups"].items()}


# ---------------------------------------------------------------------- samples
def _decode(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    import cv2  # lazy, as in airews.data.halmstad

    buf = np.frombuffer(zf.read(name), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise Aod4FormatError(f"cannot decode image {name}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def is_excluded(
    entry: Aod4Image,
    *,
    families: Sequence[str] = DEFAULT_FAMILIES,
    exclude_halmstad_valtest: bool = True,
    exclude_video_set_clips: bool = True,
) -> str | None:
    """Why this image must not be used, or None if it may be used.

    Three independent guards, in order:
    1. source family not requested;
    2. the image traces to a Halmstad video in our **val** or **test** split
       (or to an unresolvable Halmstad video) - using it would train on the
       frozen Halmstad validation/test recordings (CLAUDE.md rules 6, 11);
    3. the image's stem carries the id of a clip in `docs/data_cards/video_set.md`
       (our SC8 test clips and the cloud train/val clips).
    """
    if entry.family not in set(families):
        return f"family:{entry.family}"
    if exclude_halmstad_valtest and entry.halmstad_split in PROTECTED_HALMSTAD_SPLITS:
        return f"halmstad_{entry.halmstad_split}:{entry.halmstad_video_id}"
    if exclude_video_set_clips and entry.video_set_clip_id is not None:
        return f"video_set_clip:{entry.video_set_clip_id}"
    return None


def iter_split_samples(
    split: str,
    *,
    data_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    families: Sequence[str] = DEFAULT_FAMILIES,
    exclude_halmstad_valtest: bool = True,
    exclude_video_set_clips: bool = True,
    context: float = 1.5,
    min_side_px: int = 32,
    max_images_per_group: int | None = None,
) -> Iterator[VisualSample]:
    """Yield one `VisualSample` crop per labelled box of one AOD-4 split.

    The crop geometry is `square_crop_window` with the training defaults, i.e.
    identical to `airews.data.visual_dataset.iter_split_samples`. `video_id`
    carries the source group (the split key) and `frame_idx` the index of the
    image inside its group, in manifest order.

    Three filters are on by default (see `is_excluded`): `families` excludes the
    `halmstad_like` re-exports, `exclude_halmstad_valtest` drops any image that
    traces to a Halmstad val/test video even when that family is switched on,
    and `exclude_video_set_clips` drops any image whose stem carries a
    `video_set.md` clip id. Switch them off only for a deliberate experiment
    that reports no Halmstad or SC8 validation/test number.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    unknown = set(families) - set(ALL_FAMILIES)
    if unknown:
        raise ValueError(f"unknown source families {sorted(unknown)}")
    entries = load_index(data_root)
    manifest = load_manifest(manifest_path)
    split_of = split_map(manifest)
    assert_no_group_overlap(split_of, entries)
    zf = open_aod4(data_root)
    index_in_group: Counter = Counter()
    for e in entries:
        if split_of[e.group] != split:
            continue
        if is_excluded(
            e,
            families=families,
            exclude_halmstad_valtest=exclude_halmstad_valtest,
            exclude_video_set_clips=exclude_video_set_clips,
        ):
            continue
        idx = index_in_group[e.group]
        if max_images_per_group is not None and idx >= max_images_per_group:
            continue
        index_in_group[e.group] = idx + 1
        img = _decode(zf, e.image_name)
        ih, iw = img.shape[:2]
        if (iw, ih) != e.frame_wh:
            raise Aod4FormatError(
                f"{e.image_name}: image is {iw}x{ih} but its annotation says "
                f"{e.frame_wh[0]}x{e.frame_wh[1]}"
            )
        for box in e.boxes:
            x, y, w, h = square_crop_window(
                box, (iw, ih), context=context, min_side_px=min_side_px
            )
            if w <= 0 or h <= 0:
                continue
            yield VisualSample(
                image=np.ascontiguousarray(img[y : y + h, x : x + w]),
                label=box.visual_class,
                video_id=e.group,
                frame_idx=idx,
                crop_xywh_px=(x, y, w, h),
            )


# -------------------------------------------------------------------------- CLI
def download(  # pragma: no cover - network
    data_root: str | Path | None = None, *, force: bool = False
) -> Path:
    """Fetch the pinned AOD-4 archive into the data root and verify its sha256."""
    import urllib.request

    dest = aod4_zip_path(data_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        print(f"{dest} exists; checking sha256")
    else:
        print(f"downloading {AOD4_DOWNLOAD_URL} -> {dest}")
        with urllib.request.urlopen(AOD4_DOWNLOAD_URL, timeout=120) as r, open(dest, "wb") as fh:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                fh.write(block)
    size, got = dest.stat().st_size, file_sha256(dest)
    if size != AOD4_ZIP_SIZE or got != AOD4_ZIP_SHA256:
        raise SystemExit(
            f"checksum/size mismatch for {dest}: {size} B, sha256 {got}; "
            f"expected {AOD4_ZIP_SIZE} B, sha256 {AOD4_ZIP_SHA256}"
        )
    print(f"ok: {size} B, sha256 {got}")
    return dest


def main() -> None:  # pragma: no cover - CLI
    import argparse

    ap = argparse.ArgumentParser(
        description="Download / check AOD-4 and (re)build its source-group split manifest."
    )
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--download", action="store_true", help="fetch the archive (1.9 GB)")
    ap.add_argument("--check-sha256", action="store_true", help="verify the local archive")
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=MANIFEST_PATH)
    a = ap.parse_args()

    if a.download:
        download(a.data_root)
    elif a.check_sha256:
        got = file_sha256(aod4_zip_path(a.data_root))
        print(f"sha256 {got} {'ok' if got == AOD4_ZIP_SHA256 else 'MISMATCH'}")
        if got != AOD4_ZIP_SHA256:
            raise SystemExit(1)
    if a.build_manifest:
        m = build_manifest(a.data_root, a.seed)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"counts_loader_defaults": m["counts_loader_defaults"],
                          "counts_all": m["counts"],
                          "provenance": m["provenance"],
                          "n_annotated_images": m["n_annotated_images"],
                          "groups": len(m["groups"])}, indent=1))


if __name__ == "__main__":  # pragma: no cover
    main()
