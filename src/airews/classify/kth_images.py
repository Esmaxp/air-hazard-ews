"""Spectrogram image tables for the KTH CNN stretch (T-6-13, gated).

The same streaming and provenance discipline as `kth_features`, but it keeps
T-6-12's normalized time-Doppler **image** (`SpectrogramResult.normalized`,
shape (64, 11) at the default config) instead of the 15 handcrafted features.
One code path produces both: `compute_spectrogram` is called with the same
`SpectrogramConfig`, so the CNN and the baseline see the same pixels the
baseline's features were computed from.

Assumptions
-----------
[A] The CNN input is the `db_minus_median` normalized image, i.e. dB above the
    image median, exactly as T-6-12 produces it for the demo panel. No
    per-image rescaling to [0, 1] is applied here; the trainer standardises
    with train-split statistics instead, so the normalization stays one step
    and is logged in one place.
[A] Images are stored `float32`. Train is 50,377 x 64 x 11, i.e. about 142 MB
    -- small enough to hold in memory on this machine, which is why there is
    no lazy loader.
[A] Edge-flagged segments are excluded, as in `kth_features`.

Rule 5: `noise_rel_db` extraction takes an explicit seed and builds one
`numpy.random.Generator` per recording, the same way `kth_features` does, so a
noisy image table reproduces bit for bit.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from airews.classify.kth_features import class_index_for_raw_label, inject_noise
from airews.data.kth import (
    cache_dir_for,
    iter_segments,
    load_index,
    resolve_data_root,
)
from airews.dsp.spectrogram import SpectrogramConfig, compute_spectrogram

__all__ = [
    "ImageTable",
    "extract_image_split",
    "load_image_table",
]


@dataclass(frozen=True)
class ImageTable:
    """Normalized spectrogram images with the same per-row provenance."""

    x: np.ndarray  # (n, n_doppler, n_time) float32
    y: np.ndarray
    recording_id: np.ndarray
    segment_idx: np.ndarray
    raw_label: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.x.shape[0]
        if self.x.ndim != 3:
            raise ValueError(f"x must be (n, doppler, time), got {self.x.shape}")
        for name in ("y", "recording_id", "segment_idx", "raw_label"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} has shape {getattr(self, name).shape}")
        if n and not np.all(np.isfinite(self.x)):
            raise ValueError("image table contains NaN or Inf")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def recordings(self) -> tuple[int, ...]:
        return tuple(int(r) for r in np.unique(self.recording_id))

    def label_of_recording(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for rid in self.recordings:
            labels = np.unique(self.y[self.recording_id == rid])
            if labels.size != 1:
                raise ValueError(f"recording {rid} carries labels {labels.tolist()}")
            out[rid] = int(labels[0])
        return out

    def select(self, mask: np.ndarray) -> ImageTable:
        mask = np.asarray(mask, dtype=bool)
        return ImageTable(
            x=self.x[mask],
            y=self.y[mask],
            recording_id=self.recording_id[mask],
            segment_idx=self.segment_idx[mask],
            raw_label=self.raw_label[mask],
            meta=dict(self.meta),
        )

    def class_counts(self) -> dict[str, int]:
        from airews.classify.kth_features import CLASS_NAMES

        return {n: int(np.sum(self.y == i)) for i, n in enumerate(CLASS_NAMES)}

    def subsample_per_recording(self, max_per_recording: int) -> ImageTable:
        """Same deterministic even stride as `kth_features`, same cap value."""
        if max_per_recording <= 0:
            return self
        keep = np.zeros(len(self), dtype=bool)
        for rid in self.recordings:
            idx = np.flatnonzero(self.recording_id == rid)
            if idx.size <= max_per_recording:
                keep[idx] = True
                continue
            picked = np.unique(
                np.linspace(0, idx.size - 1, max_per_recording).round().astype(int)
            )
            keep[idx[picked]] = True
        out = self.select(keep)
        out.meta["subsample_per_recording"] = int(max_per_recording)
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            x=self.x,
            y=self.y,
            recording_id=self.recording_id,
            segment_idx=self.segment_idx,
            raw_label=self.raw_label,
            meta=np.array(json.dumps(self.meta, default=str), dtype=object),
        )
        return path


def load_image_table(path: str | Path) -> ImageTable:
    with np.load(Path(path), allow_pickle=True) as z:
        return ImageTable(
            x=np.asarray(z["x"], dtype=np.float32),
            y=np.asarray(z["y"], dtype=np.int8),
            recording_id=np.asarray(z["recording_id"], dtype=np.int32),
            segment_idx=np.asarray(z["segment_idx"], dtype=np.int32),
            raw_label=np.asarray(z["raw_label"], dtype=object),
            meta=json.loads(str(z["meta"].item())),
        )


def extract_image_split(
    split: str,
    *,
    cache_dir: str | Path | None = None,
    spectrogram_config: SpectrogramConfig | None = None,
    noise_rel_db: float | None = None,
    seed: int | None = None,
    refuse_test_split: bool = True,
    recording_ids: Sequence[int] | None = None,
    progress: bool = False,
) -> ImageTable:
    """Normalized spectrogram images of one frozen split, one recording at a time."""
    from airews.classify.kth_features import KthFeatureError
    from airews.eval.kth_split import load_kth_split

    if refuse_test_split and split == "test":
        raise KthFeatureError(
            "refusing to extract test-split images: the one-time test "
            "evaluation belongs to T-6-14 after configs are frozen "
            "(CLAUDE.md rule 11)"
        )
    ids = load_kth_split(split)  # type: ignore[arg-type]
    if recording_ids is not None:
        extra = sorted(set(int(r) for r in recording_ids) - set(ids))
        if extra:
            raise KthFeatureError(f"recordings {extra} are not in split {split!r}")
        ids = tuple(int(r) for r in recording_ids)
    cache_dir = (
        Path(cache_dir) if cache_dir is not None else cache_dir_for(resolve_data_root())
    )
    index = load_index(cache_dir)
    cfg = spectrogram_config or SpectrogramConfig()

    images: list[np.ndarray] = []
    ys: list[int] = []
    rids: list[int] = []
    sidx: list[int] = []
    raws: list[str] = []
    t0 = time.perf_counter()
    for rid in ids:
        rng = (
            np.random.default_rng([int(seed), int(rid)])
            if noise_rel_db is not None and seed is not None
            else None
        )
        n_before = len(images)
        for segment in iter_segments(rid, cache_dir, index=index, include_edge=False):
            data = segment.data
            if noise_rel_db is not None:
                if rng is None:
                    raise ValueError("noisy extraction needs an explicit seed (rule 5)")
                data, _ = inject_noise(
                    data, noise_rel_db, rng, range_cells=cfg.range_cells
                )
            result = compute_spectrogram(data, cfg)
            images.append(result.normalized.astype(np.float32))
            ys.append(class_index_for_raw_label(segment.raw_label))
            rids.append(int(rid))
            sidx.append(int(segment.segment_idx))
            raws.append(segment.raw_label)
        if progress:
            print(
                f"  recording {rid}: {len(images) - n_before} images, "
                f"{time.perf_counter() - t0:.1f} s",
                flush=True,
            )
    return ImageTable(
        x=np.stack(images),
        y=np.array(ys, dtype=np.int8),
        recording_id=np.array(rids, dtype=np.int32),
        segment_idx=np.array(sidx, dtype=np.int32),
        raw_label=np.array(raws, dtype=object),
        meta={
            "split": split,
            "recording_ids": [int(r) for r in ids],
            "noise_rel_db": noise_rel_db,
            "seed": seed,
            "include_edge": False,
            "normalization": cfg.normalization,
            "image_shape": list(np.stack(images).shape[1:]),
            "extract_seconds": round(time.perf_counter() - t0, 2),
        },
    )
