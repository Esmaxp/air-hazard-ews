"""E-tdoppler-v1: evidence for the T-6-12 time-Doppler chain defaults.

Writes two JSON files next to this script:

- `noise_pfa.json`: empirical CFAR Pfa and noise-only component rates on
  synthetic complex Gaussian noise (no dataset needed). Seeded.
- `dev_summary.json`: per-recording summary on the DEV recordings listed in
  `DEV_RECORDINGS` (train-safe choice: drone D1 ids 0-3 and the large seagull
  / black-headed-gull recordings 78, 95, 99; none of them is read for a test
  decision, and T-6-11's split did not exist when this ran). Edge-flagged
  segments are excluded. Needs the local KTH cache.

Run: `python experiments/E-tdoppler-v1/run.py` (PYTHONPATH=src;. and
AIREWS_DATA_ROOT set). Machine paths are not written to the outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from airews.dsp.cadence import envelope_cadence
from airews.dsp.spectrogram import SpectrogramConfig, compute_spectrogram
from airews.imgproc.features import FEATURE_NAMES, analyze_segment
from airews.imgproc.tdoppler import TDopplerConfig, doppler_ca_cfar, process_spectrogram

HERE = Path(__file__).resolve().parent
DEV_RECORDINGS = (0, 1, 2, 3, 78, 95, 99)
SEGMENTS_PER_RECORDING = 150
NOISE_SEED = 20261202
N_NOISE = 2000


def noise_block(rng: np.random.Generator) -> np.ndarray:
    return (rng.standard_normal((5, 256)) + 1j * rng.standard_normal((5, 256))) / np.sqrt(2)


def noise_experiment() -> dict:
    rng = np.random.default_rng(NOISE_SEED)
    results = [compute_spectrogram(noise_block(rng)) for _ in range(N_NOISE)]
    sweep = []
    for pfa in (1e-3, 1e-4, 1e-5):
        for tw in (0, 1):
            k = cells = 0
            for r in results:
                _, m = doppler_ca_cfar(
                    r.power, pfa=pfa, guard_doppler=3, train_doppler=6, time_half_width=tw
                )
                k += int(m.sum())
                cells += m.size
            sweep.append(
                {"nominal_pfa": pfa, "time_half_width": tw, "false_cells": k,
                 "cells": cells, "empirical_pfa": k / cells}
            )
    rng2 = np.random.default_rng(NOISE_SEED + 1)
    strengths = []
    for _ in range(500):
        blk = noise_block(rng2)
        strengths.append(envelope_cadence(blk[2, 54:204], 17_000.0).cadence_strength)
    cfg = TDopplerConfig()
    n_cfar = n_otsu = 0
    for r in results:
        st = process_spectrogram(r, cfg)
        n_cfar += int(st.cfar.n_components > 0)
        n_otsu += int(st.otsu.n_components > 0)
    return {
        "experiment": "E-tdoppler-v1/noise",
        "seed": NOISE_SEED,
        "n_noise_segments": N_NOISE,
        "spectrogram_config": {"nperseg": 64, "hop": 8, "window": "hann",
                               "azimuth_index_range": [54, 204], "range_cells": [2]},
        "cfar_sweep_guard3_train6": sweep,
        "default_tdoppler_config": {"cfar_pfa": cfg.cfar_pfa, "otsu_min_db": cfg.otsu_min_db,
                                    "min_area_cells": cfg.min_area_cells,
                                    "cfar_time_half_width": cfg.cfar_time_half_width},
        "noise_cadence_strength": {
            "n": 500, "seed": NOISE_SEED + 1,
            "p10": float(np.percentile(strengths, 10)),
            "median": float(np.median(strengths)),
            "p90": float(np.percentile(strengths, 90)),
        },
        "noise_only_runs_with_component_after_morphology": {
            "cfar": n_cfar, "otsu": n_otsu, "of": N_NOISE},
    }


def dev_experiment() -> dict:
    from airews.data.kth import cache_dir_for, iter_segments, load_index, resolve_data_root

    cd = cache_dir_for(resolve_data_root())
    index = load_index(cd)
    spec_cfg = SpectrogramConfig()
    out = []
    for rid in DEV_RECORDINGS:
        meta = index.meta(rid)
        usable = [i for i in range(meta.n_segments) if not meta.edge_flag[i]]
        stride = max(1, len(usable) // SEGMENTS_PER_RECORDING)
        chosen = usable[::stride][:SEGMENTS_PER_RECORDING]
        feats = {k: [] for k in FEATURE_NAMES}
        has_cfar = has_otsu = 0
        edge_energy = []
        for seg in iter_segments(rid, cd, index=index, include_edge=False, segment_indices=chosen):
            a = analyze_segment(seg, spec_cfg)
            has_cfar += int(a.stages.cfar.n_components > 0)
            has_otsu += int(a.stages.otsu.n_components > 0)
            for k in FEATURE_NAMES:
                feats[k].append(a.features[k])
            n_d = a.stages.power.shape[0]
            edge = max(1, n_d // 10)
            p = a.stages.power
            edge_energy.append(
                float((p[:edge].sum() + p[-edge:].sum()) / p.sum())
            )
        n = len(chosen)
        out.append({
            "recording_id": rid,
            "raw_label": meta.raw_label,
            "n_segments_used": n,
            "fraction_with_cfar_component": has_cfar / n,
            "fraction_with_otsu_component": has_otsu / n,
            "outer_10pct_doppler_power_fraction_median": float(np.median(edge_energy)),
            "feature_median": {k: float(np.median(v)) for k, v in feats.items()},
            "feature_p10": {k: float(np.percentile(v, 10)) for k, v in feats.items()},
            "feature_p90": {k: float(np.percentile(v, 90)) for k, v in feats.items()},
        })
    return {
        "experiment": "E-tdoppler-v1/dev",
        "dev_recording_ids": list(DEV_RECORDINGS),
        "segments_per_recording_max": SEGMENTS_PER_RECORDING,
        "edge_flagged_excluded": True,
        "note": "Dev recordings only; no test decision made from these numbers.",
        "recordings": out,
    }


def main() -> int:
    (HERE / "noise_pfa.json").write_text(json.dumps(noise_experiment(), indent=2), encoding="utf-8")
    print("wrote noise_pfa.json")
    try:
        dev = dev_experiment()
    except Exception as exc:  # noqa: BLE001 - report, do not crash the noise result
        print(f"dev_summary.json NOT written: {exc!r}", file=sys.stderr)
        return 1
    (HERE / "dev_summary.json").write_text(json.dumps(dev, indent=2), encoding="utf-8")
    print("wrote dev_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
