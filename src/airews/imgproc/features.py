"""Handcrafted features of a time-Doppler spectrogram (baseline for T-6-13).

Input: a `TDopplerStages` (the image chain's output), the
`SpectrogramResult` it came from, and the complex segment block (needed only
for the cadence feature, which lives in the slow-time envelope, not in the
image). Output: an ordered `dict[str, float]` with exactly `FEATURE_NAMES`.
Every value is finite; degenerate inputs (no excess energy at all) give 0, not
NaN, so a downstream classifier cannot silently ingest NaN.

All features are label-free: nothing here reads `raw_label`. Each one states
what it is meant to capture. Whether any of them separates drone from bird is
an empirical question for T-6-13 on validation recordings; this module claims
nothing about it. All defaults are `[A]`.

Definitions. `noise = median(power) / ln 2` is the exponential-noise mean
implied by the median cell [A]; `excess = max(power - noise, 0)` is the signal
power above it. `body row` = Doppler row of the largest time-averaged excess.
Distances on the Doppler axis are wrapped (the axis is periodic, see
`dsp.spectrogram`).

Features:
- `peak_excess_db`: strongest cell above the median cell (in-band SNR proxy).
- `doppler_centroid_hz`: excess-power-weighted mean Doppler (net radial
  velocity of the body; birds glide at a few m/s, hovering drones near 0).
- `doppler_spread_hz`: excess-power-weighted RMS around the centroid
  (micro-Doppler spread).
- `spectral_entropy`: entropy of the time-averaged power spectrum divided by
  log2(bins); 1 = flat/noise-like, small = one dominant line.
- `body_energy_ratio`: excess energy within +-3 rows (`body_half_rows`, the
  Hann main lobe) of the body row over total excess: how much of the energy
  is the rigid-body line versus sidebands.
- `occupied_bandwidth_hz`: Doppler rows touched by the primary-branch closed
  mask, times bin spacing.
- `sideband_extent_hz`: largest wrapped distance from the body row of any mask
  pixel outside the body band; 0 if none (blade/limb sidebands).
- `mask_fill_fraction`, `n_components`, `largest_component_cells`: shape of the
  isolated signature after morphology.
- `centroid_time_std_hz`: standard deviation over frames of the per-frame
  power-weighted Doppler centroid (time variability of the signature).
- `cadence_hz`, `cadence_strength`, `modulation_depth`, `modulation_hf_fraction`:
  the **cadence/periodicity** group from `dsp.cadence`, the physically
  motivated blade-flash cue (rotor flash rate vs slow wingbeat). Strength is a
  peak-to-median ratio in the 1 kHz to PRF/2 envelope-modulation band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airews.dsp.cadence import envelope_cadence
from airews.dsp.spectrogram import (
    SpectrogramConfig,
    SpectrogramResult,
    compute_spectrogram,
    segment_to_sample,
)
from airews.imgproc.tdoppler import TDopplerConfig, TDopplerStages, process_spectrogram
from contracts import RawSegment, SpectrogramSample

FEATURE_NAMES: tuple[str, ...] = (
    "peak_excess_db",
    "doppler_centroid_hz",
    "doppler_spread_hz",
    "spectral_entropy",
    "body_energy_ratio",
    "occupied_bandwidth_hz",
    "sideband_extent_hz",
    "mask_fill_fraction",
    "n_components",
    "largest_component_cells",
    "centroid_time_std_hz",
    "cadence_hz",
    "cadence_strength",
    "modulation_depth",
    "modulation_hf_fraction",
)

BODY_HALF_ROWS = 3  # [A] Hann main lobe half-width in bins


def _wrapped_row_distance(rows: np.ndarray, centre: int, n: int) -> np.ndarray:
    d = np.abs(rows - centre)
    return np.minimum(d, n - d)


def extract_features(
    stages: TDopplerStages,
    spectrogram: SpectrogramResult,
    data: np.ndarray,
) -> dict[str, float]:
    """Handcrafted features of one segment. See the module docstring."""
    cfg = spectrogram.config
    power = spectrogram.power
    n_d, n_t = power.shape
    df = cfg.doppler_resolution_hz
    doppler = spectrogram.doppler_hz

    noise = float(np.median(power)) / math.log(2.0)
    excess = np.maximum(power - noise, 0.0)
    total = float(excess.sum())

    feats: dict[str, float] = {}
    feats["peak_excess_db"] = float(np.max(stages.excess_db))

    mean_spec = power.mean(axis=1)
    p = mean_spec / mean_spec.sum() if mean_spec.sum() > 0 else np.full(n_d, 1.0 / n_d)
    nz = p[p > 0]
    feats["spectral_entropy"] = float(-(nz * np.log2(nz)).sum() / math.log2(n_d))

    sel = stages.selected
    mask = sel.closed
    if total > 0.0:
        w_d = excess.sum(axis=1)
        centroid = float((w_d * doppler).sum() / total)
        feats["doppler_centroid_hz"] = centroid
        var = float((w_d * (doppler - centroid) ** 2).sum() / total)
        feats["doppler_spread_hz"] = math.sqrt(var)
        body_row = int(np.argmax(w_d))
        rows = np.arange(n_d)
        in_body = _wrapped_row_distance(rows, body_row, n_d) <= BODY_HALF_ROWS
        feats["body_energy_ratio"] = float(w_d[in_body].sum() / total)
        mask_rows = np.where(mask.any(axis=1))[0]
        outside = mask_rows[~in_body[mask_rows]] if len(mask_rows) else mask_rows
        feats["sideband_extent_hz"] = (
            float(_wrapped_row_distance(outside, body_row, n_d).max() * df) if len(outside) else 0.0
        )
        w_t = excess.sum(axis=0)
        ok = w_t > 0
        if ok.sum() >= 2:
            frame_c = (excess[:, ok] * doppler[:, None]).sum(axis=0) / w_t[ok]
            feats["centroid_time_std_hz"] = float(np.std(frame_c))
        else:
            feats["centroid_time_std_hz"] = 0.0
    else:
        for name in (
            "doppler_centroid_hz",
            "doppler_spread_hz",
            "body_energy_ratio",
            "sideband_extent_hz",
            "centroid_time_std_hz",
        ):
            feats[name] = 0.0

    feats["occupied_bandwidth_hz"] = float(mask.any(axis=1).sum() * df)
    feats["mask_fill_fraction"] = float(mask.mean())
    feats["n_components"] = float(sel.n_components)
    feats["largest_component_cells"] = float(
        max((c.area_cells for c in sel.components), default=0)
    )

    a0, a1 = cfg.azimuth_index_range
    cad = envelope_cadence(np.asarray(data)[cfg.range_cells[0], a0:a1], cfg.prf_hz)
    feats["cadence_hz"] = cad.cadence_hz
    feats["cadence_strength"] = cad.cadence_strength
    feats["modulation_depth"] = cad.modulation_depth
    feats["modulation_hf_fraction"] = cad.hf_fraction

    ordered = {name: float(feats[name]) for name in FEATURE_NAMES}
    bad = [k for k, v in ordered.items() if not math.isfinite(v)]
    if bad:
        raise ValueError(f"non-finite features {bad}: refusing to return NaN/Inf")
    return ordered


def feature_vector(features: dict[str, float]) -> np.ndarray:
    """`features` as a float64 vector in `FEATURE_NAMES` order."""
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


@dataclass(frozen=True)
class SegmentAnalysis:
    """Everything the spectrogram chain produces for one block, all stages kept."""

    spectrogram: SpectrogramResult
    stages: TDopplerStages
    features: dict[str, float]
    sample: SpectrogramSample | None = None


def analyze_block(
    data: np.ndarray,
    spectrogram_config: SpectrogramConfig | None = None,
    tdoppler_config: TDopplerConfig | None = None,
) -> SegmentAnalysis:
    """Complex block -> spectrogram -> image chain -> features. No provenance."""
    result = compute_spectrogram(data, spectrogram_config)
    stages = process_spectrogram(result, tdoppler_config)
    return SegmentAnalysis(result, stages, extract_features(stages, result, data))


def analyze_segment(
    segment: RawSegment,
    spectrogram_config: SpectrogramConfig | None = None,
    tdoppler_config: TDopplerConfig | None = None,
) -> SegmentAnalysis:
    """KTH `RawSegment` -> `SegmentAnalysis` including the `SpectrogramSample`."""
    sample, result = segment_to_sample(segment, spectrogram_config)
    stages = process_spectrogram(result, tdoppler_config)
    return SegmentAnalysis(
        result, stages, extract_features(stages, result, segment.data), sample
    )
