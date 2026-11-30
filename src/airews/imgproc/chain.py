"""The radar-frame image-processing chain (ROADMAP 6.5):

`RadarFrame` -> (optional) clutter-map subtraction -> CA-CFAR -> binary
detection mask -> morphological opening (remove speckle) -> closing (join
split returns) -> connected-component labelling -> per-component
SNR-weighted centroid/area/extent -> `Plot`.

Every stage is a pure function (`cfar.py`, `morphology.py`,
`components.py`); this module just wires them together and exposes every
intermediate array, per T-1-01's acceptance criterion that "every stage's
intermediate array is retrievable for UI display".

Assumptions:
- [A] This chain is class-agnostic: it never sets `Plot.class_likelihood`
  (ROADMAP: Track P runs class-agnostic until the KTH-trained surrogate
  exists at Gate G2). Classification is out of scope here.
- [A] `plot_id_start` is the caller's responsibility for keeping
  `Plot.plot_id` unique across multiple scans in a run; this function only
  guarantees uniqueness of the ids it hands out within one call.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi

from airews.imgproc.cfar import ca_cfar, to_linear_power
from airews.imgproc.components import extract_plots
from airews.imgproc.config import ImageProcChainConfig
from airews.imgproc.morphology import apply_closing, apply_opening
from airews.imgproc.stages import RadarFrameStages
from contracts import Plot, RadarFrame

StageCallback = Callable[[str, np.ndarray], None]

# Stage names emitted via `on_stage`, in execution order. Kept as a public
# tuple so a caller (demo-web) can validate/iterate without guessing names.
STAGE_NAMES: tuple[str, ...] = (
    "linear_power",
    "clutter_subtracted",
    "cfar_threshold",
    "cfar_mask",
    "opened_mask",
    "closed_mask",
    "labeled",
)


def radar_frame_to_plots_with_stages(
    frame: RadarFrame,
    config: ImageProcChainConfig | None = None,
    *,
    plot_id_start: int = 0,
    on_stage: StageCallback | None = None,
) -> tuple[tuple[Plot, ...], RadarFrameStages]:
    """Run the full chain and return `(plots, stages)`.

    `on_stage`, if given, is called as `on_stage(name, array)` immediately
    after each stage in `STAGE_NAMES` is produced (in addition to the
    arrays all being collected in the returned `RadarFrameStages`) -- a
    caller can use either mechanism, or both.
    """
    cfg = config if config is not None else ImageProcChainConfig()

    def emit(name: str, arr: np.ndarray) -> None:
        if on_stage is not None:
            on_stage(name, arr)

    power = to_linear_power(frame.image, frame.scale)
    emit("linear_power", power)

    if cfg.clutter_map is not None:
        if cfg.clutter_map.shape != power.shape:
            raise ValueError("ImageProcChainConfig.clutter_map shape must match RadarFrame.image")
        power_cs = np.clip(power - cfg.clutter_map, 0.0, None)
    else:
        power_cs = power
    emit("clutter_subtracted", power_cs)

    threshold, cfar_mask = ca_cfar(power_cs, cfg.cfar)
    emit("cfar_threshold", threshold)
    emit("cfar_mask", cfar_mask)

    opened = apply_opening(
        cfar_mask, cfg.morphology.opening_structure, cfg.morphology.opening_iterations
    )
    emit("opened_mask", opened)

    closed = apply_closing(
        opened, cfg.morphology.closing_structure, cfg.morphology.closing_iterations
    )
    emit("closed_mask", closed)

    labeled, num_raw = ndi.label(closed, structure=cfg.components.connectivity_structure)
    emit("labeled", labeled)

    plots = extract_plots(
        frame,
        power_cs,
        labeled,
        num_raw,
        min_area_cells=cfg.components.min_area_cells,
        plot_id_start=plot_id_start,
    )

    stages = RadarFrameStages(
        linear_power=power,
        clutter_subtracted=power_cs,
        cfar_threshold=threshold,
        cfar_mask=cfar_mask,
        opened_mask=opened,
        closed_mask=closed,
        labeled=labeled,
        num_components=len(plots),
    )
    return plots, stages


def radar_frame_to_plots(
    frame: RadarFrame,
    config: ImageProcChainConfig | None = None,
    *,
    plot_id_start: int = 0,
) -> tuple[Plot, ...]:
    """Convenience wrapper: same chain as
    `radar_frame_to_plots_with_stages`, discarding the intermediate stages.
    This is the signature `tracker` consumes."""
    plots, _stages = radar_frame_to_plots_with_stages(frame, config, plot_id_start=plot_id_start)
    return plots
