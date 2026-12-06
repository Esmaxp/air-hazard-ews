"""Per-plot cutouts through the radar image-processing chain, for the developer panel.

**Display only.** Every array here comes from the `RadarFrameStages` the chain already produced
for the scan on screen; nothing is re-run, no threshold, structure or min-area rule is read for
anything but labelling, and no value is recomputed. If a number in this module disagrees with the
chain, the module is wrong.

Why it exists: the panel used to show four full-frame masks at 200 x 360 cells, where a single
flagged cell is about one screen pixel. The owner's complaint - "random dots, I cannot see what
happened to a target" - is a display problem, so the fix is a display: one 21 x 21 window per
plot, carried through the four stages, with each step coloured by what it changed against the
step before it.

The colour rule is the same in every column, so a reader learns it once:

* **white** - the cell is set in this stage and was set in the previous one (survived),
* **red** - it was set in the previous stage and is not set now (this step removed it),
* **green** - it is set now and was not before (this step added it).

The CFAR column has no previous stage, so it is compared with itself and comes out all white:
that is the baseline the next two columns are read against.

Assumptions, stated because they are display choices and not measurements:
- [A] The window is 21 x 21 **cells**, which on the live grid is 105 m x 21 deg. Cells are not
  square in physical units and the panel labels both axes, rather than pretending they are.
- [A] A window near an edge is **clipped, not wrapped**, including at the +-180 deg azimuth seam.
  The chain does not wrap that seam either (`imgproc.components`: "no azimuth wrap-around is
  assumed"), so wrapping here would draw a neighbourhood the chain never considered. The payload
  records `clipped` so the page can say so.
- [A] Plots are ordered by SNR and capped, because this panel refreshes every scan.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

CUTOUT_CELLS = 21
MAX_CUTOUT_PLOTS = 8

# BGR, for cv2. Chosen to survive the panel's dark background and to stay distinguishable in
# the common red/green colour-vision deficiencies by *position* as well as hue: removed cells
# only ever appear in the column that removes them, added only in the one that adds.
COLOUR_KEPT = (255, 255, 255)
COLOUR_REMOVED = (70, 70, 235)
COLOUR_ADDED = (120, 215, 120)


def surviving_labels(stages: Any, min_area_cells: int) -> list[int]:
    """Component labels that became `Plot`s, in the order `extract_plots` emits them.

    `stages.labeled` holds **every** connected component; `imgproc.components.extract_plots`
    skips those whose area is below `min_area_cells`. Reproducing that filter here - rather
    than assuming every label is a plot - is what keeps the panel honest if that rule changes
    (it is 1 in the live chain today, so nothing is skipped).
    """
    labeled = np.asarray(stages.labeled)
    n = int(labeled.max()) if labeled.size else 0
    if n == 0:
        return []
    labels = list(range(1, n + 1))
    areas = ndi.sum_labels(np.ones(labeled.shape, dtype=float), labeled, labels)
    return [
        lab
        for lab, area in zip(labels, areas, strict=True)
        if int(round(float(area))) >= int(min_area_cells)
    ]


def plot_cells(stages: Any, labels: list[int]) -> list[tuple[int, int]]:
    """The (range, azimuth) cell each plot came from, one per label in `labels`.

    `Plot` carries no cell index, so this recomputes the **same** power-weighted centroid
    `extract_plots` used (`center_of_mass(clutter_subtracted, labeled, labels)`), which is why
    the window is centred where the plot actually is and not merely nearby.
    """
    if not labels:
        return []
    labeled = np.asarray(stages.labeled)
    power = np.asarray(stages.clutter_subtracted, dtype=float)
    coms = ndi.center_of_mass(power, labeled, labels)
    if len(labels) == 1:
        coms = [coms] if not isinstance(coms, list) else coms
    out = []
    for r_c, a_c in coms:
        out.append((int(round(float(r_c))), int(round(float(a_c)))))
    return out


def window_bounds(center: int, n: int, size: int = CUTOUT_CELLS) -> tuple[int, int, bool]:
    """`(start, stop, clipped)` of a `size`-cell window centred on `center` inside `[0, n)`."""
    if n <= size:
        return 0, n, True
    half = size // 2
    start = center - half
    clipped = start < 0 or start + size > n
    start = max(0, min(start, n - size))
    return start, start + size, clipped


def diff_image(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """A BGR image of `current` coloured by what changed against `previous`."""
    prev = np.asarray(previous) > 0
    cur = np.asarray(current) > 0
    if prev.shape != cur.shape:  # pragma: no cover - a caller bug, not a data case
        raise ValueError("diff_image needs two arrays of the same shape")
    img = np.zeros(prev.shape + (3,), dtype=np.uint8)
    img[prev & cur] = COLOUR_KEPT
    img[prev & ~cur] = COLOUR_REMOVED
    img[~prev & cur] = COLOUR_ADDED
    return img


def diff_counts(previous: np.ndarray, current: np.ndarray) -> dict[str, int]:
    """`kept` / `removed` / `added`, so the page can say "değişiklik yok" from a number."""
    prev = np.asarray(previous) > 0
    cur = np.asarray(current) > 0
    return {
        "kept": int(np.count_nonzero(prev & cur)),
        "removed": int(np.count_nonzero(prev & ~cur)),
        "added": int(np.count_nonzero(~prev & cur)),
    }


def eliminated_cfar_cells(stages: Any, labels: list[int]) -> int:
    """CFAR-flagged cells that are in no component that became a plot.

    This is the number the owner asked to see separately: how much of what CFAR flagged the
    rest of the chain threw away. It counts cells removed by the opening **and** cells in
    components that fell under the min-area rule, which is why it is computed from `labeled`
    rather than from `closed_mask`.
    """
    cfar = np.asarray(stages.cfar_mask) > 0
    labeled = np.asarray(stages.labeled)
    in_plot = np.isin(labeled, labels) if labels else np.zeros(labeled.shape, dtype=bool)
    return int(np.count_nonzero(cfar & ~in_plot))


def grid_info(
    range_axis_m: np.ndarray, azimuth_axis_rad: np.ndarray
) -> dict[str, float | int]:
    """Cell size and origin, read off the frame's own axes rather than off a config."""
    r = np.asarray(range_axis_m, dtype=float)
    a = np.asarray(azimuth_axis_rad, dtype=float)
    return {
        "n_range": int(r.size),
        "n_azimuth": int(a.size),
        "range_cell_m": float(r[1] - r[0]) if r.size > 1 else 0.0,
        "range_min_m": float(r[0]) if r.size else 0.0,
        "azimuth_cell_deg": float(math.degrees(a[1] - a[0])) if a.size > 1 else 0.0,
        "azimuth_min_deg": float(math.degrees(a[0])) if a.size else 0.0,
    }
