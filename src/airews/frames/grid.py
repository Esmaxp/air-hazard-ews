"""Range-azimuth grid, noise floor and point-spread-function primitives.

Pure array math: no `Scenario`/truth dependency (that glue lives in
`render.py`). Kept separate so the frame model (grid, PSF, radar equation)
is easy to unit-test and reuse from a possible plot-level shortcut later
(knowledge pack: "plot-level shortcut calibrated to the frame chain").

Assumptions: see `config.py` module docstring for the physical [A] choices
this module implements (noise distribution, PSF shape, radar-equation
calibration). All randomness takes an explicit `numpy.random.Generator`
(CLAUDE.md rule 5): no global `numpy.random.seed`.
"""

from __future__ import annotations

import math

import numpy as np

from airews.frames.config import RadarRenderConfig

_LOG10 = math.log(10.0)
_LN2 = math.log(2.0)


def build_axes(config: RadarRenderConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly-increasing range (m) and azimuth (rad) cell-centre axes.

    [A] Cell centres, not edges, so `n * cell <= span` by construction
    (via `floor`) and the azimuth axis never rounds outside [-pi, pi] even
    with a full-circle span -- satisfies the `RadarFrame` contract's
    "strictly increasing" and "azimuth within [-pi, pi]" checks exactly.
    """
    n_range = max(1, int(math.floor(config.range_max_m / config.range_cell_m)))
    range_axis = (np.arange(n_range, dtype=np.float64) + 0.5) * config.range_cell_m

    az_span = config.azimuth_max_rad - config.azimuth_min_rad
    n_az = max(1, int(math.floor(az_span / config.azimuth_cell_rad)))
    azimuth_axis = (
        config.azimuth_min_rad + (np.arange(n_az, dtype=np.float64) + 0.5) * config.azimuth_cell_rad
    )
    return range_axis, azimuth_axis


def generate_noise_floor(
    config: RadarRenderConfig, rng: np.random.Generator, shape: tuple[int, int]
) -> np.ndarray:
    """Sample an i.i.d. exponential noise-floor power grid (see config.py [A])."""
    return rng.exponential(scale=config.noise_floor_power, size=shape)


def wrap_angle_rad(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) to (-pi, pi]."""
    return ((angle_rad + math.pi) % (2.0 * math.pi)) - math.pi


def snr_linear_from_radar_equation(
    range_m: float, rcs_dbsm: float, config: RadarRenderConfig
) -> float:
    """SNR (linear, peak-cell) from the radar equation, R^-4 and RCS-linear.

    [A] Calibrated against a reference (range, RCS, SNR) triple instead of
    an absolute link budget; see `config.py` module docstring.
    """
    range_m = max(range_m, 1e-6)
    range_ratio = config.ref_range_m / range_m
    rcs_ratio_db = rcs_dbsm - config.ref_rcs_dbsm
    ref_snr_linear = 10.0 ** (config.ref_snr_db / 10.0)
    return ref_snr_linear * (range_ratio**4) * (10.0 ** (rcs_ratio_db / 10.0))


def target_power_grid(
    range_axis_m: np.ndarray,
    azimuth_axis_rad: np.ndarray,
    target_range_m: float,
    target_azimuth_rad: float,
    peak_power: float,
    config: RadarRenderConfig,
) -> np.ndarray:
    """2-D PSF-spread target power, shape (n_range, n_azimuth).

    [A] Separable point-spread function: a range sinc^2 main lobe (width set
    by `range_resolution_m`) times a Gaussian antenna-pattern envelope in
    azimuth (half-power width `azimuth_beamwidth_rad`) -- see `config.py`.
    Both factors are always >= 0, so they can be added directly to the
    noise-floor power grid without producing negative "power".
    """
    dr = range_axis_m - target_range_m
    range_profile = np.sinc(dr / config.range_resolution_m) ** 2

    dtheta = wrap_angle_rad(azimuth_axis_rad - target_azimuth_rad)
    azimuth_profile = np.exp(-4.0 * _LN2 * (dtheta / config.azimuth_beamwidth_rad) ** 2)

    return peak_power * np.outer(range_profile, azimuth_profile)


def power_to_db(power: np.ndarray | float, eps: float = 1e-12) -> np.ndarray | float:
    """Convert linear power to dB, clipping away from zero to avoid log(0)."""
    return 10.0 * np.log10(np.maximum(power, eps))
