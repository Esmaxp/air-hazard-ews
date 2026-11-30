"""CA-CFAR (cell-averaging constant false-alarm rate) detection.

Reuses `scipy.ndimage.uniform_filter` for the reference-window statistics
(no hand-rolled convolution loops), per T-1-01 constraints.

Assumptions:
- [A] Reference-cell statistics assume square-law detected, exponentially
  distributed noise/clutter power per cell (the standard CA-CFAR
  derivation, matching `docs/knowledge/signal-processing.md`:
  `alpha = N * (Pfa**(-1/N) - 1)`). If the real noise distribution departs
  from this, empirical Pfa drifts from nominal Pfa -- that drift is exactly
  what the SC7 experiment (deferred, see ADR-005 S6) measures at scale; this
  module only carries a qualitative smoke test.
- [A] The guard+training window is clipped at the image edges using
  `CFARConfig.edge_mode` padding (default "reflect"), not a reduced-cell
  CFAR that shrinks `N` near edges. `N` (and therefore `alpha`) is constant
  across the whole image. Pfa calibration is only strictly valid away from
  the image border; this is a documented simplification for this sprint.
- [A] `RadarFrame.image` may be in `"linear_power"` or `"db"` scale; CFAR
  math always runs on linear power, converted internally.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from airews.imgproc.config import CFARConfig


def to_linear_power(image: np.ndarray, scale: str) -> np.ndarray:
    """Convert a `RadarFrame.image` array to linear power.

    [A] Linear power is clipped to >= 0: negative power is non-physical and
    can only arise from simulated noise/rounding, never from a real sensor.
    """
    arr = np.asarray(image, dtype=np.float64)
    if scale == "linear_power":
        power = arr
    elif scale == "db":
        power = 10.0 ** (arr / 10.0)
    else:
        raise ValueError(f"unknown RadarFrame scale: {scale!r}")
    return np.clip(power, 0.0, None)


def ca_cfar(power: np.ndarray, config: CFARConfig) -> tuple[np.ndarray, np.ndarray]:
    """Cell-averaging CFAR over a 2-D (range, azimuth) linear-power grid.

    Returns `(threshold, mask)`: the per-cell adaptive threshold (same shape
    and units as `power`) and the boolean detection mask `power > threshold`.
    """
    if power.ndim != 2:
        raise ValueError("ca_cfar expects a 2-D (range, azimuth) power array")

    guard_r, guard_a = config.guard_range_cells, config.guard_azimuth_cells
    train_r, train_a = config.train_range_cells, config.train_azimuth_cells
    outer_r = 2 * (guard_r + train_r) + 1
    outer_a = 2 * (guard_a + train_a) + 1
    inner_r = 2 * guard_r + 1
    inner_a = 2 * guard_a + 1

    outer_area = outer_r * outer_a
    inner_area = inner_r * inner_a
    n_train = outer_area - inner_area
    if n_train <= 0:
        raise ValueError(
            "CFARConfig: guard window covers the whole training window "
            "(no training cells left); increase train_*_cells"
        )

    power64 = power.astype(np.float64, copy=False)
    # uniform_filter returns the window *mean*; multiply back by the (fixed)
    # window area to recover sums, then subtract the inner (guard+CUT) sum
    # from the outer sum to get the training-ring sum.
    outer_mean = ndi.uniform_filter(power64, size=(outer_r, outer_a), mode=config.edge_mode)
    inner_mean = ndi.uniform_filter(power64, size=(inner_r, inner_a), mode=config.edge_mode)
    training_sum = outer_mean * outer_area - inner_mean * inner_area
    noise_est = training_sum / n_train

    alpha = n_train * (config.pfa ** (-1.0 / n_train) - 1.0)
    threshold = alpha * noise_est
    mask = power64 > threshold
    return threshold, mask
