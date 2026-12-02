"""Worked example for the T-6-12 handoff: one real dev segment through every stage.

Writes `worked_example.json` (numbers) and `worked_example.png` (the stage
images) next to this script. Recording 0 (D1, dev), segment 400, default
configs. Needs the local KTH cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from airews.data.kth import cache_dir_for, iter_segments, resolve_data_root  # noqa: E402
from airews.imgproc.features import analyze_segment  # noqa: E402
from airews.imgproc.tdoppler import stage_images  # noqa: E402

HERE = Path(__file__).resolve().parent
RECORDING, SEGMENT = 0, 400


def main() -> None:
    cd = cache_dir_for(resolve_data_root())
    seg = next(iter_segments(RECORDING, cd, include_edge=False, segment_indices=[SEGMENT]))
    a = analyze_segment(seg)
    st = a.stages
    imgs = stage_images(st)
    s = a.sample
    assert s is not None
    out = {
        "recording_id": RECORDING,
        "segment_idx": SEGMENT,
        "raw_label": seg.raw_label,
        "edge_flag": seg.edge_flag,
        "sample": {
            "array_shape": list(s.array.shape),
            "range_cells": list(s.range_cells),
            "azimuth_index_range": list(s.azimuth_index_range),
            "stft_window": s.stft_window,
            "stft_nperseg": s.stft_nperseg,
            "stft_hop": s.stft_hop,
            "normalization": s.normalization,
        },
        "otsu_threshold_db": st.otsu_threshold_db,
        "stage_summary": {
            "excess_db_min": float(st.excess_db.min()),
            "excess_db_max": float(st.excess_db.max()),
            "otsu_mask_cells": int(st.otsu.mask.sum()),
            "otsu_opened_cells": int(st.otsu.opened.sum()),
            "otsu_closed_cells": int(st.otsu.closed.sum()),
            "otsu_components": st.otsu.n_components,
            "cfar_mask_cells": int(st.cfar.mask.sum()),
            "cfar_opened_cells": int(st.cfar.opened.sum()),
            "cfar_closed_cells": int(st.cfar.closed.sum()),
            "cfar_components": st.cfar.n_components,
        },
        "cfar_components": [
            {"area_cells": c.area_cells, "doppler_slice": list(c.doppler_slice),
             "time_slice": list(c.time_slice),
             "centroid_doppler_hz": c.centroid_doppler_hz,
             "peak_excess_db": c.peak_excess_db}
            for c in st.cfar.components
        ],
        "features": a.features,
    }
    (HERE / "worked_example.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    ext = [st.time_s[0] * 1e3, st.time_s[-1] * 1e3, st.doppler_hz[0] / 1e3, st.doppler_hz[-1] / 1e3]
    for ax, (name, img) in zip(axes.ravel(), imgs.items(), strict=False):
        ax.imshow(img, aspect="auto", origin="lower", extent=ext)
        ax.set_title(name, fontsize=8)
    axes.ravel()[-1].axis("off")
    fig.suptitle(f"rec {RECORDING} {seg.raw_label} segment {SEGMENT}")
    fig.tight_layout()
    fig.savefig(HERE / "worked_example.png", dpi=70)


if __name__ == "__main__":
    main()
