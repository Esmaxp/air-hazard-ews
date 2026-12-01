"""Combined crop source for the v2 visual classifier (task T-6-21).

Two labelled sources are concatenated per split name (train with train, val
with val):

* **Halmstad** visible videos + the `video_set.md` cloud clips, through
  `airews.data.visual_dataset.iter_split_samples` (split unit = video,
  manifest `visual_split_v1`).
* **AOD-4**, through `airews.data.visual_extra.iter_split_samples` (split unit
  = source group, manifest `visual_extra_aod4_split_v1`).

Both yield `VisualSample` with identical `square_crop_window` geometry, so one
`CropItem` list can hold both (see `docs/handoffs/T-6-20.md`).

Decoding all crops of both sources takes minutes, so this module writes a
**crop cache**: every crop resized once to `CACHE_SIDE_PX` and appended to a
flat uint8 `.bin`, with labels/sources/groups in a sidecar JSON. Training then
memory-maps the `.bin` instead of re-decoding two archives per run.

Assumptions:
- [A] Cache side `CACHE_SIDE_PX` = 128 px. Crops are resized to a square with
  `cv2.INTER_AREA` when shrinking and `cv2.INTER_LINEAR` when growing. The
  training input size (<= 128) is produced from the cache, not from the
  original crop, so every run (and every ablation) sees exactly the same
  pixels. Median AOD-4 crop side is 159-177 px and Halmstad crops are
  smaller still, so the cache loses little detail.
- [A] Halmstad `frame_step` is a config knob and defaults to 10, the value the
  v1 model (`E-visual-v1`) was trained on. Keeping it fixed makes "old vs new"
  a comparison of *added AOD-4 data + recipe*, not of Halmstad frame density.
- [A] The only stochastic part of the data is the position and size of the
  `background` crops; `split_seed` derives their seed deterministically from
  `(seed, split)`, so a rebuilt cache is byte-identical given the same seed,
  frame step and archives.
- [A] The AOD-4 contamination guards of `airews.data.visual_extra` are never
  switched off here unless the caller passes `contaminated=True`, which exists
  only to *measure* contamination and taints the run id (T-6-20 open issue 2).

Contamination guard (CLAUDE.md rules 6 and 11, T-6-20 findings):
`build_crop_cache` refuses to run with the AOD-4 `halmstad_like` family or with
the Halmstad val/test and `video_set` filters disabled, unless `contaminated`
is set explicitly; and `assert_no_source_group_overlap` re-checks, from the two
committed manifests alone, that no source group appears in two splits and that
no AOD-4 group traces to a Halmstad val/test video.
"""

from __future__ import annotations

import json
import logging
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from airews.classify.visual_trainer import CropItem

logger = logging.getLogger(__name__)

#: Side length (px) of every cached crop. [A]
CACHE_SIDE_PX = 128

#: Source tags used in the cache sidecar and in all per-source reporting.
SOURCE_HALMSTAD = "halmstad"
SOURCE_AOD4 = "aod4"
SOURCES: tuple[str, ...] = (SOURCE_HALMSTAD, SOURCE_AOD4)


@dataclass(frozen=True)
class CropRecord:
    """One cached crop's metadata (the pixels live in the `.bin`)."""

    label: str
    source: str
    group: str


def split_seed(seed: int, split: str) -> int:
    """Per-split seed, stable across processes and Python versions.

    `visual_trainer.load_crops` (v1) derived this with the builtin `hash()`,
    which PEP 456 randomizes per process unless `PYTHONHASHSEED` is set, so the
    background crops of a v1 run were **not** reproducible from the seed alone
    (CLAUDE.md rule 5 / SC1). `crc32` of the split name is deterministic.
    Only background-crop positions and sizes depend on it; every target crop is
    deterministic regardless.
    """
    return (int(seed) + zlib.crc32(split.encode("utf-8"))) % (2**31)


# --------------------------------------------------------------------- guards
def assert_no_source_group_overlap(
    *, data_root: str | Path | None = None, check_aod4: bool = True
) -> dict[str, int]:
    """Assert the two manifests form one clean partition by source group.

    Checks, from the committed manifests only (no archive access needed for
    the Halmstad part):

    1. no Halmstad `video_id` is listed under two splits;
    2. no AOD-4 source group is listed under two splits;
    3. the namespaces cannot collide across sources, because every key is
       stored as ``"<source>:<group>"``;
    4. no AOD-4 group that the loader would *use* traces to a Halmstad video
       in our frozen val or test split (the T-6-20 leak).

    Returns a count summary. Raises `AssertionError` on any violation.
    """
    from airews.data.visual_manifest import load_manifest as load_halmstad_manifest

    split_of: dict[str, str] = {}
    n_halmstad = 0
    for e in load_halmstad_manifest():
        key = f"{SOURCE_HALMSTAD}:{e.video_id}"
        prev = split_of.setdefault(key, e.split)
        assert prev == e.split, f"{key} is in splits {prev} and {e.split}"
        n_halmstad += 1

    n_aod4 = 0
    n_guarded = 0
    if check_aod4:
        from airews.data import visual_extra
        from airews.data.visual_extra import DEFAULT_FAMILIES, PROTECTED_HALMSTAD_SPLITS

        aod4 = visual_extra.load_manifest()
        for group, info in aod4["groups"].items():
            key = f"{SOURCE_AOD4}:{group}"
            assert key not in split_of, f"group name {group!r} collides across sources"
            split_of[key] = info["split"]
            n_aod4 += 1
            if info["family"] not in DEFAULT_FAMILIES:
                n_guarded += 1
        # The leak the default families exclude must really be excluded.
        prov = aod4["provenance"]
        hal_by_split = prov["halmstad_like_images_by_halmstad_split"]
        leak = sum(hal_by_split.get(s, 0) for s in PROTECTED_HALMSTAD_SPLITS)
        assert leak == prov["excluded_halmstad_valtest_images"], (
            "AOD-4 manifest disagrees with itself about how many images trace to a "
            f"Halmstad val/test video: {leak} vs {prov['excluded_halmstad_valtest_images']}"
        )
        assert "halmstad_like" not in DEFAULT_FAMILIES, (
            "the AOD-4 default family list must exclude the Halmstad re-exports"
        )

    return {
        "halmstad_entries": n_halmstad,
        "aod4_groups": n_aod4,
        "aod4_groups_in_guarded_families": n_guarded,
        "total_keys": len(split_of),
    }


def _check_guards(contaminated: bool, families: Sequence[str] | None,
                  exclude_halmstad_valtest: bool, exclude_video_set_clips: bool) -> None:
    from airews.data.visual_extra import DEFAULT_FAMILIES

    fams = tuple(families) if families is not None else DEFAULT_FAMILIES
    unsafe = (
        "halmstad_like" in fams
        or not exclude_halmstad_valtest
        or not exclude_video_set_clips
    )
    if unsafe and not contaminated:
        raise ValueError(
            "refusing to load AOD-4 with a contamination guard switched off: "
            f"families={fams}, exclude_halmstad_valtest={exclude_halmstad_valtest}, "
            f"exclude_video_set_clips={exclude_video_set_clips}. These settings put "
            "frames of our frozen Halmstad val/test videos into training "
            "(docs/handoffs/T-6-20.md open issue 2). Pass contaminated=True only for a "
            "deliberately labelled contamination experiment whose numbers are excluded "
            "from every headline figure."
        )


# ---------------------------------------------------------------- iteration
def iter_combined_samples(
    split: str,
    *,
    data_root: str | Path | None = None,
    seed: int = 42,
    halmstad_frame_step: int = 10,
    background_crops_per_frame: int = 2,
    halmstad_negatives_per_frame: int = 1,
    include_halmstad: bool = True,
    include_aod4: bool = True,
    families: Sequence[str] | None = None,
    exclude_halmstad_valtest: bool = True,
    exclude_video_set_clips: bool = True,
    contaminated: bool = False,
) -> Iterator[tuple[np.ndarray, CropRecord]]:
    """Yield `(crop_rgb, CropRecord)` for one split, both sources concatenated."""
    from airews.data.visual_extra import DEFAULT_FAMILIES

    if include_aod4:
        _check_guards(contaminated, families, exclude_halmstad_valtest,
                      exclude_video_set_clips)

    if include_halmstad:
        from airews.data.visual_dataset import iter_split_samples as iter_halmstad

        rng = np.random.default_rng(split_seed(seed, split))
        for s in iter_halmstad(
            split,
            rng,
            data_root=data_root,
            frame_step=halmstad_frame_step,
            background_crops_per_frame=background_crops_per_frame,
            halmstad_negatives_per_frame=halmstad_negatives_per_frame,
        ):
            yield s.image, CropRecord(s.label, SOURCE_HALMSTAD, s.video_id)

    if include_aod4:
        from airews.data.visual_extra import iter_split_samples as iter_aod4

        for s in iter_aod4(
            split,
            data_root=data_root,
            families=tuple(families) if families is not None else DEFAULT_FAMILIES,
            exclude_halmstad_valtest=exclude_halmstad_valtest,
            exclude_video_set_clips=exclude_video_set_clips,
        ):
            yield s.image, CropRecord(s.label, SOURCE_AOD4, s.video_id)


# -------------------------------------------------------------------- cache
def _resize_square(img: np.ndarray, side: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (h > side or w > side) else cv2.INTER_LINEAR
    return cv2.resize(img, (side, side), interpolation=interp)


def cache_paths(cache_dir: str | Path, split: str) -> tuple[Path, Path]:
    """`(pixels.bin, meta.json)` of one cached split."""
    d = Path(cache_dir)
    return d / f"{split}_crops_{CACHE_SIDE_PX}.bin", d / f"{split}_crops_{CACHE_SIDE_PX}.json"


def build_crop_cache(
    split: str,
    cache_dir: str | Path,
    *,
    side: int = CACHE_SIDE_PX,
    overwrite: bool = False,
    **kwargs,
) -> dict:
    """Decode one split's crops once and append them to a flat uint8 cache.

    `kwargs` are passed to `iter_combined_samples`. Returns the sidecar dict.
    """
    bin_path, meta_path = cache_paths(cache_dir, split)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.is_file() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    records: list[CropRecord] = []
    n = 0
    with open(bin_path, "wb") as fh:
        for img, rec in iter_combined_samples(split, **kwargs):
            fh.write(np.ascontiguousarray(_resize_square(img, side)).tobytes())
            records.append(rec)
            n += 1
            if n % 2000 == 0:
                logger.info("%s: cached %d crops", split, n)

    meta = {
        "split": split,
        "side_px": side,
        "n": n,
        "labels": [r.label for r in records],
        "sources": [r.source for r in records],
        "groups": [r.group for r in records],
        "counts_by_source_label": {
            s: dict(sorted(Counter(r.label for r in records if r.source == s).items()))
            for s in SOURCES
        },
        "groups_by_source": {
            s: len({r.group for r in records if r.source == s}) for s in SOURCES
        },
        "options": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kwargs.items()
                    if k != "data_root"},
    }
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    logger.info("%s: cached %d crops -> %s", split, n, bin_path)
    return meta


def load_crop_cache(cache_dir: str | Path, split: str) -> tuple[np.ndarray, list[CropRecord]]:
    """Memory-map a cached split: `(N, side, side, 3)` uint8 view + records."""
    bin_path, meta_path = cache_paths(cache_dir, split)
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; run build_crop_cache('{split}', ...)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n, side = meta["n"], meta["side_px"]
    arr = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(n, side, side, 3))
    records = [
        CropRecord(lbl, src, grp)
        for lbl, src, grp in zip(meta["labels"], meta["sources"], meta["groups"], strict=True)
    ]
    return arr, records


def cache_to_items(
    arr: np.ndarray, records: Sequence[CropRecord], idx: Sequence[int] | None = None
) -> list[CropItem]:
    """Build `CropItem`s (the v1 trainer's unit) from a cache slice.

    `CropItem.video_id` carries ``"<source>:<group>"`` so a later split audit
    can still tell the two sources apart.
    """
    order = range(len(records)) if idx is None else idx
    return [
        CropItem(
            image=np.asarray(arr[i]),
            label=records[i].label,
            video_id=f"{records[i].source}:{records[i].group}",
            frame_idx=int(i),
        )
        for i in order
    ]


def stratified_subsample(
    records: Sequence[CropRecord], n_target: int, rng: np.random.Generator
) -> list[int]:
    """Indices of a subsample stratified by (source, label), size <= n_target.

    Used for the ablation stage so every ablation sees the same, much cheaper
    training set with unchanged class and source proportions.
    """
    if n_target >= len(records):
        return list(range(len(records)))
    strata: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(records):
        strata.setdefault((r.source, r.label), []).append(i)
    keep: list[int] = []
    frac = n_target / len(records)
    for key in sorted(strata):
        pool = strata[key]
        k = max(1, int(round(len(pool) * frac)))
        keep.extend(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    rng.shuffle(keep)
    return [int(i) for i in keep]
