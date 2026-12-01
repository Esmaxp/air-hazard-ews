"""Tests for the AOD-4 extra-training-data loader (T-6-20).

Most tests build a tiny synthetic archive in the same layout as the real one, so
they run without the 1.9 GB download. Tests marked `needs_archive` skip unless
the pinned archive is present under the data root.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from airews.data.halmstad import square_crop_window
from airews.data.visual_extra import (
    ALL_FAMILIES,
    AOD4_RELDIR,
    AOD4_ZIP_NAME,
    AOD4_ZIP_SIZE,
    DEFAULT_FAMILIES,
    HALMSTAD_GLOBAL_OFFSET,
    MANIFEST_VERSION,
    PROTECTED_HALMSTAD_SPLITS,
    VIDEO_SET_TEST_CLIP_IDS,
    Aod4FormatError,
    aod4_zip_path,
    assert_no_group_overlap,
    build_manifest,
    halmstad_provenance,
    halmstad_split_of_video,
    halmstad_video_id,
    index_archive,
    is_excluded,
    iter_split_samples,
    load_index,
    load_manifest,
    parse_voc,
    source_family,
    source_group,
    split_map,
    video_set_clip_id,
)
from airews.data.visual_manifest import SPLITS

CLASSES = ("airplane", "bird", "drone", "helicopter")

VOC_TEMPLATE = """<annotation>
 <folder></folder>
 <filename>{fname}</filename>
 <source><database>roboflow.com</database></source>
 <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
 <segmented>0</segmented>
 {objects}
</annotation>
"""
OBJ_TEMPLATE = """<object><name>{cls}</name><pose>Unspecified</pose>
 <truncated>0</truncated><difficult>0</difficult><occluded>0</occluded>
 <bndbox><xmin>{x1}</xmin><xmax>{x2}</xmax><ymin>{y1}</ymin><ymax>{y2}</ymax></bndbox>
 </object>"""


def _voc(fname: str, boxes: list[tuple[str, int, int, int, int]], wh=(128, 96)) -> bytes:
    objects = "\n".join(
        OBJ_TEMPLATE.format(cls=c, x1=x1, y1=y1, x2=x2, y2=y2) for c, x1, y1, x2, y2 in boxes
    )
    return VOC_TEMPLATE.format(fname=fname, w=wh[0], h=wh[1], objects=objects).encode()


def _halmstad_stem(video_id: str, frame: int) -> str:
    """Build an AOD-4 `halmstad_like` stem for a Halmstad video id (inverse rule)."""
    _, cls, num = video_id.split("_")
    local = int(num)
    glob = HALMSTAD_GLOBAL_OFFSET[cls] + local
    return f"V_{cls}_{local:03d}{glob}_{frame:03d}_png"


def _halmstad_video_per_split() -> dict[str, str]:
    """One Halmstad video id per split of the frozen Halmstad manifest."""
    out: dict[str, str] = {}
    for vid, split in sorted(halmstad_split_of_video().items()):
        out.setdefault(split, vid)
    return out


def _synthetic_archive(tmp_path: Path, *, seed: int = 3) -> Path:
    """A miniature AOD-4-shaped archive: 4 families, several groups per class.

    It deliberately plants the two contamination cases of the real archive:
    `halmstad_like` frames of Halmstad train/val/test videos (plus one stem that
    violates the numbering rule) and a stock photo named after a `video_set`
    test clip.
    """
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(seed)
    zip_path = tmp_path / AOD4_RELDIR / AOD4_ZIP_NAME
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    stems: list[tuple[str, str, list[tuple[str, int, int, int, int]]]] = []
    # sequence families: 4 groups x 4 frames per class
    for cls, prefix in zip(CLASSES, ("yt-AAAA", "yt-BBBB", "20190925_101846_1", "yt-CCCC"),
                           strict=True):
        for g in range(4):
            for f in range(4):
                stem = (f"{prefix}_{g}_{f:03d}" if prefix.startswith("2019")
                        else f"{prefix}{g}-{f:04d}")
                stems.append(("train" if g < 2 else "valid", stem,
                              [(cls, 10 + f, 12, 30 + f, 40)]))
    # still photos: one group each, some with two boxes of different classes
    for i in range(12):
        cls = CLASSES[i % 4]
        other = CLASSES[(i + 1) % 4]
        boxes = [(cls, 5, 5, 25, 30)]
        if i % 3 == 0:
            boxes.append((other, 60, 40, 100, 90))
        stems.append(("test", f"pexels-photographer-{700000 + i}", boxes))
    # an image without objects ("null")
    stems.append(("train", "pexels-photographer-999999", []))
    # planted contamination: Halmstad re-exports, 3 frames per split
    for split, vid in _halmstad_video_per_split().items():
        cls = vid.split("_")[1].lower()
        label = "airplane" if cls == "airplane" else cls
        for f in range(3):
            stems.append(("train", _halmstad_stem(vid, 10 + f),
                          [(label, 8, 8, 40, 44)]))
        assert split  # one group per Halmstad split
    # a halmstad_like stem that violates the numbering rule (unresolvable)
    stems.append(("train", "V_DRONE_999777_012_png", [("drone", 8, 8, 40, 44)]))
    # planted contamination: a stock photo named after video_set test clip 15
    stems.append(("train", "pexels-taryn-elliott-9239761", [("bird", 6, 6, 36, 38)]))

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, stem, boxes in stems:
            fname = f"{stem}_jpg.rf.{rng.integers(0, 16**12):012x}"
            zf.writestr(
                f"AOD 4/Annotations/PASCAL VOC Annotation format/{folder}/{fname}.xml",
                _voc(f"{fname}.jpg", boxes),
            )
            img = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", img)
            assert ok
            zf.writestr(f"AOD 4/Images/{folder}/{fname}.jpg", buf.tobytes())
    return zip_path


# ------------------------------------------------------------------- name rules
def test_source_family_and_group():
    cases = {
        "20190925_101846_1_1_000_jpg.rf.497f3eb5": ("antiuav", "20190925_101846_1_1"),
        "yt-0BFf4YWpzHM-0357_jpg.rf.abc123": ("youtube8m", "yt-0BFf4YWpzHM"),
        "V_AIRPLANE_0011_073_png_jpg.rf.deadbeef": ("halmstad_like", "V_AIRPLANE_0011"),
        "V_DRONE_101211_151_png_jpg.rf.deadbeef": ("halmstad_like", "V_DRONE_101211"),
        "pexels-10906153_jpg.rf.ff00": ("stock_photo", "pexels-10906153"),
        "zach-key-8jGk4a0CrvM-unsplash_jpg.rf.ff00":
            ("stock_photo", "zach-key-8jGk4a0CrvM-unsplash"),
    }
    for stem, (fam, group) in cases.items():
        assert source_family(stem) == fam, stem
        assert source_group(stem) == group, stem


def test_augmentation_copies_share_a_group():
    """Roboflow copies of one photo must not end up in two groups (-> two splits)."""
    a = source_group("nathan-dumlao-UDCwbaKhPCQ-unsplash_jpg.rf.aa11")
    b = source_group("nathan-dumlao-UDCwbaKhPCQ-unsplash-1-_jpg.rf.bb22")
    assert a == b
    c = source_group("pexels-luis-zheji-2184212_jpg.rf.cc33")
    d = source_group("pexels-luis-zheji-2184212-1-_jpg.rf.dd44")
    assert c == d
    # a photo id is never mistaken for a copy marker
    assert source_group("pexels-10906153_jpg.rf.ee55") == "pexels-10906153"


def test_group_never_empty():
    assert source_group("-_jpg.rf.ff00")
    assert source_group("yt-0001_jpg.rf.ff00")


def test_halmstad_like_excluded_by_default():
    assert "halmstad_like" in ALL_FAMILIES
    assert "halmstad_like" not in DEFAULT_FAMILIES


# ----------------------------------------------------- Halmstad / video_set guards
def test_halmstad_video_id_follows_the_numbering_rule():
    # real examples from the archive [V T-6-20]
    assert halmstad_video_id("V_AIRPLANE_0011_073_png_jpg.rf.deadbeef") == "V_AIRPLANE_001"
    assert halmstad_video_id("V_DRONE_101211_151_png_jpg.rf.deadbeef") == "V_DRONE_101"
    assert halmstad_video_id("V_HELICOPTER_005229_017_png_jpg.rf.dead") == "V_HELICOPTER_005"
    # wrong global index, impossible video number, other families
    assert halmstad_video_id("V_DRONE_101999_151_png_jpg.rf.dead") is None
    assert halmstad_video_id("V_AIRPLANE_09999_073_png_jpg.rf.dead") is None
    assert halmstad_video_id("yt-0BFf4YWpzHM-0357_jpg.rf.abc") is None


def test_halmstad_provenance_resolves_the_frozen_split():
    splits = halmstad_split_of_video()
    assert len(splits) == 285
    vid, split = next(iter(sorted(splits.items())))
    stem = _halmstad_stem(vid, 12)
    assert halmstad_provenance(stem, "halmstad_like") == (vid, split)
    # an unresolvable halmstad_like stem fails closed
    assert halmstad_provenance("V_DRONE_999777_012_png", "halmstad_like")[1] == "unknown"
    assert "unknown" in PROTECTED_HALMSTAD_SPLITS
    # other families carry no Halmstad provenance
    assert halmstad_provenance("pexels-10906153", "stock_photo") == (None, None)


def test_video_set_clip_id_detects_our_clips_only():
    assert video_set_clip_id("pexels-taryn-elliott-9239761") == "9239761"
    assert video_set_clip_id("pexels-10906153") is None
    assert video_set_clip_id("yt-0BFf4YWpzHM-0357") is None
    # a Roboflow hex suffix must not create a false match
    clip = sorted(VIDEO_SET_TEST_CLIP_IDS)[0]
    assert video_set_clip_id(f"some-photo_jpg.rf.aa{clip}bb") is None


def test_is_excluded_reports_each_guard(tmp_path):
    _synthetic_archive(tmp_path)
    entries = load_index(tmp_path)
    by_reason: dict[str, int] = {}
    for e in entries:
        why = is_excluded(e, families=ALL_FAMILIES)
        if why:
            by_reason[why.split(":")[0]] = by_reason.get(why.split(":")[0], 0) + 1
    assert by_reason.get("halmstad_val", 0) >= 3
    assert by_reason.get("halmstad_test", 0) >= 3
    assert by_reason.get("halmstad_unknown", 0) >= 1
    assert by_reason.get("video_set_clip", 0) >= 1
    # family filter reported separately
    fam = [is_excluded(e) for e in entries if e.family == "halmstad_like"]
    assert all(w and w.startswith("family") for w in fam)


def test_no_crop_comes_from_a_halmstad_valtest_video(tmp_path):
    """The guard that keeps AOD-4 out of our frozen Halmstad val/test recordings."""
    pytest.importorskip("cv2")
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=7)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m), encoding="utf-8")

    entries = load_index(tmp_path)
    protected_groups = {
        e.group for e in entries if e.halmstad_split in PROTECTED_HALMSTAD_SPLITS
    }
    train_groups = {
        e.group for e in entries if e.halmstad_split == "train"
    }
    assert protected_groups and train_groups, "the fixture must plant both cases"

    # default loader: not a single crop from a protected group, in any split
    for split in SPLITS:
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath):
            assert s.video_id not in protected_groups
            assert s.video_id not in train_groups  # family off by default

    # family on, guard on: Halmstad *train* videos may appear, val/test never
    seen = {
        s.video_id
        for split in SPLITS
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=ALL_FAMILIES)
    }
    assert not seen & protected_groups
    assert seen & train_groups

    # guard off: the protected groups do come back, i.e. the test is not vacuous
    seen_off = {
        s.video_id
        for split in SPLITS
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=ALL_FAMILIES,
                                    exclude_halmstad_valtest=False)
    }
    assert seen_off & protected_groups


def test_video_set_clip_images_are_excluded(tmp_path):
    pytest.importorskip("cv2")
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=7)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m), encoding="utf-8")
    entries = load_index(tmp_path)
    planted = {e.group for e in entries if e.video_set_clip_id}
    assert planted, "the fixture must plant a video_set clip name"
    for split in SPLITS:
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=ALL_FAMILIES):
            assert s.video_id not in planted
    back = {
        s.video_id
        for split in SPLITS
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=ALL_FAMILIES,
                                    exclude_video_set_clips=False)
    }
    assert back & planted


# ------------------------------------------------------------------ VOC parsing
def test_parse_voc_converts_corners_to_xywh():
    # the real AOD-4 annotations are 1024 x 1024 and store xmin/xmax/ymin/ymax
    boxes, wh = parse_voc(
        _voc("a.jpg", [("drone", 355, 515, 468, 630)], wh=(1024, 1024)), where="a.xml"
    )
    assert wh == (1024, 1024)
    (b,) = boxes
    assert b.visual_class == "drone"
    assert (b.x, b.y, b.w, b.h) == (355.0, 515.0, 113.0, 115.0)


def test_parse_voc_clips_and_drops_degenerate_boxes():
    boxes, _ = parse_voc(
        _voc("a.jpg", [("bird", -20, -10, 40, 30), ("bird", 200, 10, 200, 30)]),
        where="a.xml",
    )
    assert len(boxes) == 1
    assert (boxes[0].x, boxes[0].y) == (0.0, 0.0)


def test_parse_voc_rejects_unknown_class():
    with pytest.raises(Aod4FormatError, match="unknown class"):
        parse_voc(_voc("a.jpg", [("kite", 1, 1, 10, 10)]), where="a.xml")


def test_parse_voc_rejects_broken_xml():
    with pytest.raises(Aod4FormatError, match="invalid XML"):
        parse_voc(b"<annotation>", where="a.xml")


# --------------------------------------------------------- synthetic archive
def test_index_archive_pairs_and_skips_null_images(tmp_path):
    from airews.data.visual_extra import open_aod4

    _synthetic_archive(tmp_path)
    entries = index_archive(open_aod4(tmp_path))
    assert entries, "no entries indexed"
    assert all(e.boxes for e in entries)  # "null" image skipped
    assert {e.family for e in entries} == {
        "youtube8m", "antiuav", "stock_photo", "halmstad_like"
    }
    assert all(e.author_split in {"train", "valid", "test"} for e in entries)
    assert len({e.image_id for e in entries}) == len(entries)


def test_build_manifest_splits_by_group_and_is_deterministic(tmp_path):
    _synthetic_archive(tmp_path)
    m1 = build_manifest(tmp_path, seed=11)
    m2 = build_manifest(tmp_path, seed=11)
    assert m1 == m2
    assert m1["split_unit"] == "source_group"
    groups = m1["groups"]
    # every image of a group is in exactly one split
    by_split = {s: {g for g, i in groups.items() if i["split"] == s} for s in SPLITS}
    assert sum(len(v) for v in by_split.values()) == len(groups)
    assert not by_split["train"] & by_split["val"]
    assert not by_split["train"] & by_split["test"]
    assert not by_split["val"] & by_split["test"]
    # counts add up
    total_images = sum(c["images"] for c in m1["counts"].values())
    assert total_images == m1["n_annotated_images"]
    for s in SPLITS:
        assert m1["counts"][s]["groups"] == len(by_split[s])


def test_overlap_check_catches_a_leak(tmp_path):
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=5)
    from airews.data.visual_extra import load_index

    entries = list(load_index(tmp_path))
    split_of = split_map(m)
    assert_no_group_overlap(split_of, entries)  # clean

    # a group missing from the manifest
    with pytest.raises(AssertionError, match="not in the manifest"):
        assert_no_group_overlap(
            {k: v for k, v in split_of.items() if k != entries[0].group}, entries
        )
    # the same image listed twice
    with pytest.raises(AssertionError, match="listed twice"):
        assert_no_group_overlap(split_of, [entries[0], entries[0]])
    # the real leak path: one zip member reachable through two groups, and the
    # two groups are in different splits
    other_group = next(e.group for e in entries if split_of[e.group] != split_of[entries[0].group])
    duplicate = replace(entries[0], image_id="copy_of_" + entries[0].image_id,
                        group=other_group)
    with pytest.raises(AssertionError, match="is used by groups"):
        assert_no_group_overlap(split_of, [*entries, duplicate])
    # an unknown split name
    with pytest.raises(AssertionError, match="unknown split"):
        assert_no_group_overlap({**split_of, entries[0].group: "holdout"}, entries)


def test_iter_split_samples_crops_match_the_training_geometry(tmp_path):
    pytest.importorskip("cv2")
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=7)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m), encoding="utf-8")

    seen: dict[str, int] = {}
    groups_per_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    for split in SPLITS:
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=ALL_FAMILIES):
            assert s.image.dtype == np.uint8 and s.image.ndim == 3 and s.image.shape[2] == 3
            assert s.label in CLASSES
            x, y, w, h = s.crop_xywh_px
            assert s.image.shape[:2] == (h, w)
            assert w >= 32 and h >= 32 and w == h or min(w, h) > 0
            seen[s.label] = seen.get(s.label, 0) + 1
            groups_per_split[split].add(s.video_id)
    assert set(seen) == set(CLASSES)
    # no source group appears in two splits
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not groups_per_split[a] & groups_per_split[b]
    # crop count equals the number of boxes the guards let through
    expected = sum(
        len(e.boxes)
        for e in load_index(tmp_path)
        if not is_excluded(e, families=ALL_FAMILIES)
    )
    assert sum(seen.values()) == expected
    # and the manifest's "all families, no guards" count is the larger number
    assert sum(m["counts"][s][c] for s in SPLITS for c in CLASSES) > expected


def test_iter_split_samples_geometry_equals_square_crop_window(tmp_path):
    pytest.importorskip("cv2")
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=7)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m), encoding="utf-8")
    from airews.data.visual_extra import load_index

    windows: dict[tuple[str, str], set[tuple[int, int, int, int]]] = {}
    for e in load_index(tmp_path):
        for b in e.boxes:
            windows.setdefault((e.group, b.visual_class), set()).add(
                square_crop_window(b, e.frame_wh)
            )
    checked = 0
    for s in iter_split_samples("train", data_root=tmp_path, manifest_path=mpath,
                                families=ALL_FAMILIES):
        assert s.crop_xywh_px in windows[(s.video_id, s.label)]
        checked += 1
    assert checked > 0


def test_iter_split_samples_rejects_bad_arguments(tmp_path):
    _synthetic_archive(tmp_path)
    with pytest.raises(ValueError, match="split must be one of"):
        next(iter_split_samples("trainval", data_root=tmp_path))
    with pytest.raises(ValueError, match="unknown source families"):
        next(iter_split_samples("train", data_root=tmp_path, families=("kth",)))


def test_families_filter_changes_nothing_but_the_families(tmp_path):
    pytest.importorskip("cv2")
    _synthetic_archive(tmp_path)
    m = build_manifest(tmp_path, seed=7)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m), encoding="utf-8")
    only_yt = {
        s.video_id
        for split in SPLITS
        for s in iter_split_samples(split, data_root=tmp_path, manifest_path=mpath,
                                    families=("youtube8m",))
    }
    assert only_yt and all(g.startswith("yt-") for g in only_yt)


# ------------------------------------------------------------ committed manifest
def test_committed_manifest_is_consistent():
    m = load_manifest()
    assert m["manifest_version"] == MANIFEST_VERSION
    assert m["split_unit"] == "source_group"
    assert m["source"]["licence"] == "CC BY 4.0"
    assert m["source"]["zip_sha256"]
    assert any("halmstad_like" in rule for rule in m["excluded_by_default"])
    assert any("val/test" in rule for rule in m["excluded_by_default"])
    assert any("video_set" in rule for rule in m["excluded_by_default"])
    groups = m["groups"]
    assert len(groups) > 100
    for g, info in groups.items():
        assert info["split"] in SPLITS, g
        assert info["family"] in ALL_FAMILIES, g
        assert info["n_images"] >= 1, g
    # the per-split summary matches the per-group entries
    for s in SPLITS:
        assert m["counts"][s]["groups"] == sum(1 for i in groups.values() if i["split"] == s)
        assert m["counts"][s]["images"] == sum(
            i["n_images"] for i in groups.values() if i["split"] == s
        )
        for c in CLASSES:
            assert m["counts"][s][c] == sum(
                i["boxes"].get(c, 0) for i in groups.values() if i["split"] == s
            )
    # the loader-default counts leave out the Halmstad re-exports (and anything
    # the other two guards drop, so they can only be smaller)
    for s in SPLITS:
        without_halmstad = sum(
            i["n_images"] for i in groups.values()
            if i["split"] == s and i["family"] != "halmstad_like"
        )
        assert m["counts_loader_defaults"][s]["images"] <= without_halmstad
        assert m["counts_loader_defaults"][s]["images"] < m["counts"][s]["images"]


def test_committed_manifest_records_the_contamination_it_excludes():
    p = load_manifest()["provenance"]
    # the archive does re-export Halmstad frames, including val/test videos
    assert p["halmstad_like_images"] > 0
    assert p["excluded_halmstad_valtest_images"] > 0
    assert p["halmstad_like_images_by_halmstad_split"].get("test", 0) > 0
    assert p["halmstad_like_images_by_halmstad_split"].get("val", 0) > 0
    assert p["halmstad_videos_referenced"]
    # and it contains no image named after one of our video_set clips
    assert p["video_set_clip_matches"] == {}


def test_committed_manifest_every_split_has_every_class():
    m = load_manifest()
    for s in SPLITS:
        for c in CLASSES:
            assert m["counts_loader_defaults"][s][c] > 0, (s, c)


# ----------------------------------------------------------------- real archive
def _archive_present() -> bool:
    try:
        return aod4_zip_path().is_file()
    except FileNotFoundError:
        return False


needs_archive = pytest.mark.skipif(
    not _archive_present(), reason="AOD-4 archive not downloaded"
)


@needs_archive
def test_archive_size_matches_the_data_card():
    assert aod4_zip_path().stat().st_size == AOD4_ZIP_SIZE


@needs_archive
def test_committed_manifest_matches_the_local_archive():
    m = load_manifest()
    entries = load_index()
    assert len(entries) == m["n_annotated_images"]
    assert_no_group_overlap(split_map(m), entries)
    assert {e.group for e in entries} == set(m["groups"])


@needs_archive
def test_rebuilding_the_manifest_reproduces_the_committed_file():
    committed = load_manifest()
    rebuilt = json.loads(json.dumps(build_manifest(seed=committed["seed"])))
    assert rebuilt == committed


@needs_archive
def test_real_archive_halmstad_rule_holds_for_every_stem():
    """Every `halmstad_like` stem of the pinned archive resolves to a real video."""
    hal = [e for e in load_index() if e.family == "halmstad_like"]
    assert hal
    assert all(e.halmstad_video_id is not None for e in hal)
    known = halmstad_split_of_video()
    assert all(e.halmstad_video_id in known for e in hal)
    assert all(e.halmstad_split in {"train", "val", "test"} for e in hal)


@needs_archive
def test_real_archive_yields_nothing_from_halmstad_valtest_or_our_clips():
    """What the loader would use must contain no val/test Halmstad frame."""
    for families in (DEFAULT_FAMILIES, ALL_FAMILIES):
        used = [e for e in load_index() if not is_excluded(e, families=families)]
        assert used
        assert not [e for e in used if e.halmstad_split in PROTECTED_HALMSTAD_SPLITS]
        assert not [e for e in used if e.video_set_clip_id is not None]
    # the guard is not vacuous on the real archive either
    dropped = [
        e for e in load_index()
        if e.halmstad_split in PROTECTED_HALMSTAD_SPLITS
    ]
    assert len(dropped) > 100


@needs_archive
def test_real_crops_are_loadable():
    pytest.importorskip("cv2")
    n = 0
    labels = set()
    for s in iter_split_samples("val", max_images_per_group=1):
        assert s.image.size > 0 and s.image.dtype == np.uint8
        labels.add(s.label)
        n += 1
        if n >= 40:
            break
    assert n == 40 and labels
