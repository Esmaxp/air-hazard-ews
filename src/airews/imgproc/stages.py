"""Named snapshot of every intermediate array produced by the radar-frame
image-processing chain, so a UI (demo-web) can show CFAR mask / opened /
closed / labelled images the same way it shows the video front end's
detection stages (ROADMAP 6.5: "each stage exposes its intermediate image
for the web UI").

[A] This mirrors the stage-exposure pattern the task card describes as
already used in `src/airews/video/stages.py` under the sibling T-5-00 task;
that module did not exist yet in this worktree at the time this was
written (parallel work, separate worktree), so the exact shape here is this
module's own design, not a copy. `demo-web` should treat the two stage
containers as independent but parallel in spirit (named-array snapshot +
optional streaming callback).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadarFrameStages:
    """One array per pipeline stage, in execution order.

    - `linear_power`: `RadarFrame.image` converted to linear power.
    - `clutter_subtracted`: after optional clutter-map subtraction (equal to
      `linear_power` if no clutter map was configured).
    - `cfar_threshold`: the CA-CFAR adaptive threshold per cell (same units
      as `clutter_subtracted`).
    - `cfar_mask`: boolean, `clutter_subtracted > cfar_threshold`.
    - `opened_mask`: boolean, after morphological opening (speckle removed).
    - `closed_mask`: boolean, after morphological closing (gaps joined).
    - `labeled`: int, connected-component labels (0 = background).
    - `num_components`: number of components that survived the
      `ComponentConfig.min_area_cells` filter and became `Plot`s (this can
      be <= the raw number of connected components in `labeled`).
    """

    linear_power: np.ndarray
    clutter_subtracted: np.ndarray
    cfar_threshold: np.ndarray
    cfar_mask: np.ndarray
    opened_mask: np.ndarray
    closed_mask: np.ndarray
    labeled: np.ndarray
    num_components: int
