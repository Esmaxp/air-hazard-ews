"""Feature tables for the real-trained KTH drone/bird classifier (T-6-13).

This module is the glue between three things that already exist and must not
be rebuilt here:

- `airews.eval.kth_split.load_kth_split` -- the only sanctioned source of
  recording membership (CLAUDE.md rule 6, frozen by T-6-11).
- `airews.data.kth.iter_segments` -- per-recording streaming over the cache
  built by T-6-10. The `.mat` file is never opened here.
- `airews.imgproc.features.analyze_block` -- T-6-12's spectrogram + CFAR +
  morphology + connected-components chain and its 15 handcrafted features,
  in the fixed `FEATURE_NAMES` order.

What this module adds: a `FeatureTable` that keeps the `recording_id` of every
row (so every metric can be aggregated per recording, never silently per
segment), an on-disk `.npz` cache so repeated experiments do not repeat the
13 ms/segment image chain, and the noise injection used by the SNR sweep.

Assumptions
-----------
[A] Class encoding is `0 = bird`, `1 = drone`, from ADR-002's label map via
    `airews.data.kth.label_for`. A recording whose label maps to no classifier
    class (human, CR) is refused rather than silently dropped.
[A] Edge-flagged segments (KTH column 6) are excluded everywhere in this
    module, training and evaluation alike (ADR-002 Section 3 requires it for
    training; evaluating on noise-filled segments would measure nothing).
[A] SNR-sweep noise model. The sweep parameter is **relative**, not an
    absolute target SNR, and the reason is measured rather than assumed: KTH
    segments are target-centred, so in the slow-time domain every sample
    contains the target and `median(|x|^2)` estimates the segment's own level,
    not a noise floor. Measured on recording 69 (seagull), segment 0, the
    absolute estimator `s = mean - median/ln2` gives a native SNR of about
    -0.6 dB, so any absolute target of 0 dB or more would inject nothing and
    the sweep would be silently empty. Therefore:
    `inject_noise(data, noise_rel_db, rng)` adds i.i.d. circular complex
    Gaussian noise of power `median(|x|^2) * 10^(noise_rel_db/10)`, where the
    median is taken over the samples of the configured range cells. The
    consequence is then *measured*, not assumed: `peak_excess_db` (T-6-12's
    feature 0, the spectrogram peak above the image median) is the SNR proxy
    whose shift the sweep reports.
[A] The noise is added to all five range cells, not only the used one, so the
    injected statistics stay self-consistent for any `range_cells` setting.

Rule 5: every stochastic function takes an explicit `numpy.random.Generator`.
Nothing in this module reads a test recording; callers pass the split name and
`load_kth_split` refuses anything but train/val/test, so the one guard that
matters is the task discipline (rule 11) plus `refuse_test_split=True`, which
is the default here and raises on `"test"`.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from airews.data.kth import (
    CacheIndex,
    cache_dir_for,
    iter_segments,
    label_for,
    load_index,
    resolve_data_root,
)
from airews.dsp.spectrogram import SpectrogramConfig
from airews.imgproc.features import FEATURE_NAMES, analyze_block, feature_vector
from airews.imgproc.tdoppler import TDopplerConfig

__all__ = [
    "CLASS_NAMES",
    "FEATURE_NAMES",
    "FeatureTable",
    "class_index_for_raw_label",
    "inject_noise",
    "extract_recording",
    "extract_split",
    "load_feature_table",
    "segment_level_power",
    "subsample_per_recording",
]

#: [A] ADR-002 project classes used by this classifier, in label-index order.
CLASS_NAMES: tuple[str, ...] = ("bird", "drone")

_CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


class KthFeatureError(RuntimeError):
    """Feature extraction was asked for something ADR-002 does not allow."""


def class_index_for_raw_label(raw_label: str) -> int:
    """`0` for bird, `1` for drone. Raises for human / CR / unknown labels."""
    label = label_for(raw_label)
    if label.classifier_class is None:
        raise KthFeatureError(
            f"raw label {raw_label!r} has no classifier class under ADR-002 "
            f"(role {label.role!r}); human and CR recordings stay outside "
            "train/val/test and must not reach the classifier"
        )
    return _CLASS_INDEX[label.classifier_class]


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeatureTable:
    """Handcrafted features of many segments, with per-row provenance.

    `x` is `(n_segments, len(FEATURE_NAMES))` float64 in `FEATURE_NAMES` order;
    `y` is `(n_segments,)` int8 with `CLASS_NAMES` indices; `recording_id` and
    `segment_idx` are `(n_segments,)` int32 and are what every aggregation
    groups by. `raw_label` and `mixed_species` are per row so the controls
    (leave-one-drone-type-out, mixed-gull sensitivity) need no second lookup.
    """

    x: np.ndarray
    y: np.ndarray
    recording_id: np.ndarray
    segment_idx: np.ndarray
    raw_label: np.ndarray
    mixed_species: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.x.shape[0]
        if self.x.ndim != 2 or self.x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"x has shape {self.x.shape}, expected (n, {len(self.feature_names)})"
            )
        for name in ("y", "recording_id", "segment_idx", "raw_label", "mixed_species"):
            arr = getattr(self, name)
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(n,)}")
        if n and not np.all(np.isfinite(self.x)):
            raise ValueError("feature matrix contains NaN or Inf")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def recordings(self) -> tuple[int, ...]:
        """Sorted unique recording ids present in the table."""
        return tuple(int(r) for r in np.unique(self.recording_id))

    def label_of_recording(self) -> dict[int, int]:
        """`{recording_id: class index}`; raises if a recording is not pure."""
        out: dict[int, int] = {}
        for rid in self.recordings:
            labels = np.unique(self.y[self.recording_id == rid])
            if labels.size != 1:
                raise ValueError(
                    f"recording {rid} carries more than one class label "
                    f"{labels.tolist()}: the split or the label map is broken"
                )
            out[rid] = int(labels[0])
        return out

    def select(self, mask: np.ndarray) -> FeatureTable:
        """A new table with the rows where `mask` is true (meta is carried)."""
        mask = np.asarray(mask, dtype=bool)
        return FeatureTable(
            x=self.x[mask],
            y=self.y[mask],
            recording_id=self.recording_id[mask],
            segment_idx=self.segment_idx[mask],
            raw_label=self.raw_label[mask],
            mixed_species=self.mixed_species[mask],
            feature_names=self.feature_names,
            meta=dict(self.meta),
        )

    def without_recordings(self, ids: Iterable[int]) -> FeatureTable:
        """Drop every row of the given recordings (leave-one-type-out, etc.)."""
        drop = set(int(i) for i in ids)
        return self.select(~np.isin(self.recording_id, list(drop)))

    def only_recordings(self, ids: Iterable[int]) -> FeatureTable:
        """Keep only the rows of the given recordings."""
        keep = [int(i) for i in ids]
        return self.select(np.isin(self.recording_id, keep))

    def class_counts(self) -> dict[str, int]:
        return {
            name: int(np.sum(self.y == i)) for i, name in enumerate(CLASS_NAMES)
        }

    def recording_class_counts(self) -> dict[str, int]:
        labels = self.label_of_recording()
        return {
            name: sum(1 for v in labels.values() if v == i)
            for i, name in enumerate(CLASS_NAMES)
        }

    def save(self, path: str | Path) -> Path:
        """Write the table as a single `.npz` (never under `data/`)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            x=self.x,
            y=self.y,
            recording_id=self.recording_id,
            segment_idx=self.segment_idx,
            raw_label=self.raw_label,
            mixed_species=self.mixed_species,
            feature_names=np.array(self.feature_names, dtype=object),
            meta=np.array(json.dumps(self.meta, default=str), dtype=object),
        )
        return path


def subsample_per_recording(table: FeatureTable, max_per_recording: int) -> FeatureTable:
    """Cap each recording's row count by taking evenly strided segments.

    Why this exists: in the train split one drone recording averages ~1,300
    segments and one bird recording ~140, so an uncapped fit is dominated both
    by the drone class and by a handful of long passes -- the model would be
    fitted mostly to a few targets. Capping equalises each recording's
    influence and shrinks the 15:1 segment imbalance, without discarding any
    recording.

    The stride is deterministic (`np.linspace` over the recording's rows in
    file order), so no RNG is involved and the subsample is part of the config
    hash rather than of the seed. `max_per_recording <= 0` returns the table
    unchanged.
    """
    if max_per_recording <= 0:
        return table
    keep = np.zeros(len(table), dtype=bool)
    for rid in table.recordings:
        idx = np.flatnonzero(table.recording_id == rid)
        if idx.size <= max_per_recording:
            keep[idx] = True
            continue
        picked = np.unique(
            np.linspace(0, idx.size - 1, max_per_recording).round().astype(int)
        )
        keep[idx[picked]] = True
    out = table.select(keep)
    out.meta["subsample_per_recording"] = int(max_per_recording)
    return out


def load_feature_table(path: str | Path) -> FeatureTable:
    """Read back a `FeatureTable.save` file and re-check its invariants."""
    with np.load(Path(path), allow_pickle=True) as z:
        names = tuple(str(n) for n in z["feature_names"])
        if names != FEATURE_NAMES:
            raise ValueError(
                f"cached table has feature order {names}, this code expects "
                f"{FEATURE_NAMES}: delete the cache rather than reordering"
            )
        return FeatureTable(
            x=np.asarray(z["x"], dtype=np.float64),
            y=np.asarray(z["y"], dtype=np.int8),
            recording_id=np.asarray(z["recording_id"], dtype=np.int32),
            segment_idx=np.asarray(z["segment_idx"], dtype=np.int32),
            raw_label=np.asarray(z["raw_label"], dtype=object),
            mixed_species=np.asarray(z["mixed_species"], dtype=bool),
            feature_names=names,
            meta=json.loads(str(z["meta"].item())),
        )


# --------------------------------------------------------------------------- #
# SNR sweep: noise injection
# --------------------------------------------------------------------------- #


def segment_level_power(data: np.ndarray, range_cells: Sequence[int] = (2,)) -> float:
    """`median(|x|^2)` over the used range cells: the segment's own level."""
    used = np.asarray(data)[list(range_cells), :]
    power = (used.real**2 + used.imag**2).ravel()
    return float(np.median(power))


def inject_noise(
    data: np.ndarray,
    noise_rel_db: float,
    rng: np.random.Generator,
    *,
    range_cells: Sequence[int] = (2,),
) -> tuple[np.ndarray, dict[str, float]]:
    """Add complex Gaussian noise at `noise_rel_db` relative to the segment.

    `noise_rel_db = 0` adds noise whose power equals the segment's own
    `median(|x|^2)`; `+10` adds ten times that. See the module `[A]` notes for
    why the sweep is parameterised relatively. Returns the degraded copy and a
    report (`level_power`, `added_power`).
    """
    data = np.asarray(data)
    if not np.iscomplexobj(data):
        raise ValueError("data must be complex")
    level = segment_level_power(data, range_cells)
    added = level * 10.0 ** (noise_rel_db / 10.0)
    sigma = math.sqrt(added / 2.0)
    noise = rng.normal(0.0, sigma, data.shape) + 1j * rng.normal(
        0.0, sigma, data.shape
    )
    return data + noise, {"level_power": level, "added_power": added}


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


def _rows_of_recording(
    recording_id: int,
    cache_dir: Path,
    index: CacheIndex,
    spectrogram_config: SpectrogramConfig,
    tdoppler_config: TDopplerConfig | None,
    noise_rel_db: float | None,
    rng: np.random.Generator | None,
) -> Iterator[tuple[np.ndarray, int, int, str, bool]]:
    for segment in iter_segments(
        recording_id, cache_dir, index=index, include_edge=False
    ):
        cls = class_index_for_raw_label(segment.raw_label)
        data = segment.data
        if noise_rel_db is not None:
            if rng is None:
                raise ValueError("an SNR sweep needs an explicit rng (rule 5)")
            data, _ = inject_noise(
                data, noise_rel_db, rng, range_cells=spectrogram_config.range_cells
            )
        analysis = analyze_block(data, spectrogram_config, tdoppler_config)
        yield (
            feature_vector(analysis.features),
            cls,
            int(segment.segment_idx),
            segment.raw_label,
            bool(segment.mixed_species),
        )


def extract_recording(
    recording_id: int,
    *,
    cache_dir: str | Path | None = None,
    index: CacheIndex | None = None,
    spectrogram_config: SpectrogramConfig | None = None,
    tdoppler_config: TDopplerConfig | None = None,
    noise_rel_db: float | None = None,
    rng: np.random.Generator | None = None,
) -> FeatureTable:
    """Features of every non-edge segment of one recording."""
    cache_dir = (
        Path(cache_dir) if cache_dir is not None else cache_dir_for(resolve_data_root())
    )
    index = index if index is not None else load_index(cache_dir)
    cfg = spectrogram_config or SpectrogramConfig()
    rows = list(
        _rows_of_recording(
            int(recording_id), cache_dir, index, cfg, tdoppler_config, noise_rel_db, rng
        )
    )
    if not rows:
        raise KthFeatureError(
            f"recording {recording_id} yielded no non-edge segment; the cache "
            "index says otherwise, so the cache is inconsistent"
        )
    x = np.vstack([r[0] for r in rows])
    return FeatureTable(
        x=x,
        y=np.array([r[1] for r in rows], dtype=np.int8),
        recording_id=np.full(len(rows), int(recording_id), dtype=np.int32),
        segment_idx=np.array([r[2] for r in rows], dtype=np.int32),
        raw_label=np.array([r[3] for r in rows], dtype=object),
        mixed_species=np.array([r[4] for r in rows], dtype=bool),
        meta={"noise_rel_db": noise_rel_db},
    )


def extract_split(
    split: str,
    *,
    recording_ids: Sequence[int] | None = None,
    cache_dir: str | Path | None = None,
    spectrogram_config: SpectrogramConfig | None = None,
    tdoppler_config: TDopplerConfig | None = None,
    noise_rel_db: float | None = None,
    seed: int | None = None,
    refuse_test_split: bool = True,
    progress: bool = False,
) -> FeatureTable:
    """Features of a whole frozen split, one recording at a time.

    `split` is passed straight to `load_kth_split`, which is the only source
    of membership. With `refuse_test_split=True` (the default) `"test"` raises:
    T-6-13 must not read the test recordings, and the one-time test run is
    T-6-14's (CLAUDE.md rule 11). `recording_ids` may narrow the split (for a
    smoke test), never widen it: ids outside the split raise.

    `noise_rel_db` injects noise before the image chain (see `inject_noise`);
    it then needs `seed`, and the per-recording generator is
    `default_rng([seed, recording_id])` so one recording's noise is
    reproducible on its own.
    """
    from airews.eval.kth_split import load_kth_split  # local: avoid import cycle

    if refuse_test_split and split == "test":
        raise KthFeatureError(
            "refusing to extract features of the test split: the one-time "
            "test evaluation belongs to T-6-14 after configs are frozen "
            "(CLAUDE.md rule 11). Pass refuse_test_split=False only from "
            "eval-bench's own frozen run."
        )
    ids = load_kth_split(split)  # type: ignore[arg-type]
    if recording_ids is not None:
        extra = sorted(set(int(r) for r in recording_ids) - set(ids))
        if extra:
            raise KthFeatureError(
                f"recordings {extra} are not in split {split!r}; this function "
                "narrows a frozen split, it never widens one"
            )
        ids = tuple(int(r) for r in recording_ids)
    cache_dir = (
        Path(cache_dir) if cache_dir is not None else cache_dir_for(resolve_data_root())
    )
    index = load_index(cache_dir)
    cfg = spectrogram_config or SpectrogramConfig()

    tables: list[FeatureTable] = []
    t0 = time.perf_counter()
    for rid in ids:
        rng = (
            np.random.default_rng([int(seed), int(rid)])
            if noise_rel_db is not None and seed is not None
            else None
        )
        tables.append(
            extract_recording(
                rid,
                cache_dir=cache_dir,
                index=index,
                spectrogram_config=cfg,
                tdoppler_config=tdoppler_config,
                noise_rel_db=noise_rel_db,
                rng=rng,
            )
        )
        if progress:
            print(
                f"  [{len(tables)}/{len(ids)}] recording {rid}: "
                f"{len(tables[-1])} segments, {time.perf_counter() - t0:.1f} s",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    table = FeatureTable(
        x=np.vstack([t.x for t in tables]),
        y=np.concatenate([t.y for t in tables]),
        recording_id=np.concatenate([t.recording_id for t in tables]),
        segment_idx=np.concatenate([t.segment_idx for t in tables]),
        raw_label=np.concatenate([t.raw_label for t in tables]),
        mixed_species=np.concatenate([t.mixed_species for t in tables]),
        meta={
            "split": split,
            "recording_ids": [int(r) for r in ids],
            "noise_rel_db": noise_rel_db,
            "seed": seed,
            "include_edge": False,
            "extract_seconds": round(elapsed, 2),
            "spectrogram_config": {
                "range_cells": list(cfg.range_cells),
                "azimuth_index_range": list(cfg.azimuth_index_range),
                "window": cfg.window,
                "nperseg": cfg.nperseg,
                "hop": cfg.hop,
                "normalization": cfg.normalization,
                "prf_hz": cfg.prf_hz,
                "carrier_hz": cfg.carrier_hz,
            },
        },
    )
    return table
