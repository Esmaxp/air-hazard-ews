"""Radar frame-model configuration (ROADMAP 8.4, radar-sensor-sim knowledge pack).

`RadarRenderConfig` is an internal tuning object, not a shared contract: it
configures `render_radar_frame` / `make_noise_only_frame` (see `render.py`).
Nothing here is imported by other agents' packages; a web-facing config would
be loaded from `configs/radar/*.yaml` by `demo-web` and converted to this
object (not built yet this sprint, see handoff note).

Assumptions (all [A], ROADMAP 8.4 "Plot-level radar model" / "Frame model"):
- [A] Grid cell sizes: `range_cell_m` in 1-10 m, `azimuth_cell_rad` in
  0.3-1.5 deg (ROADMAP 8.4 table), defaults in that range.
- [A] RCS is a fixed per-entity-class constant (`rcs_dbsm_by_class`), chosen
  from the ROADMAP 8.4 cited dBsm ranges (drone ~-15 dBsm, bird ~-20 dBsm,
  manned aircraft ~10 dBsm). This is a documented simplification, not a
  silent omission: full RCS fluctuation (Swerling/Weibull/GEV) is explicitly
  out of scope this sprint (see `docs/handoffs/T-1-00.md`).
- [A] The radar-equation SNR is calibrated relative to a reference point
  (`ref_range_m`, `ref_rcs_dbsm`, `ref_snr_db`) rather than from an absolute
  link budget (P_t, G, lambda, k, T, B, F, L individually). This keeps the
  R^-4 / RCS-linear physics (ROADMAP 8.4) without inventing unverified
  hardware numbers; any absolute link budget can be substituted later by
  changing only this calibration triple.
- [A] Clutter regions and scan dropouts (ROADMAP 8.4) are NOT modelled here.
  Only i.i.d. noise floor + PSF-spread target returns. Documented
  simplification, see `docs/handoffs/T-1-00.md` "Open issues".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from contracts._base import EntityClass

Scale = Literal["linear_power", "db"]


@dataclass(frozen=True)
class RadarRenderConfig:
    """Tuning parameters for `render_radar_frame` / `make_noise_only_frame`.

    All physical choices are [A]; see module docstring. Units: SI (metres,
    radians) per CLAUDE.md rule 4.
    """

    radar_config_ref: str = "sim/radar_v0"

    # --- range-azimuth grid (ROADMAP 8.4 frame model) ---
    range_max_m: float = 3000.0
    range_cell_m: float = 5.0
    azimuth_min_rad: float = -math.pi
    azimuth_max_rad: float = math.pi
    azimuth_cell_rad: float = math.radians(1.0)

    # --- point-spread function (range sinc^2 x antenna pattern) [A] ---
    # Range resolution controls the width of the range sinc^2 main lobe;
    # typically a few range cells (ROADMAP 8.4: cell size "set by range
    # resolution"), kept slightly wider than one cell so the PSF visibly
    # spreads a target over its neighbours, as required by the frame model.
    range_resolution_m: float = 10.0
    # Antenna half-power beamwidth, modelled as a Gaussian envelope (a
    # standard closed-form approximation to a sinc^2 antenna pattern main
    # lobe) rather than a true sinc^2 antenna pattern, to keep rendering
    # cheap; ROADMAP 8.4 cites ~1 deg beamwidth for the KTH radar.
    azimuth_beamwidth_rad: float = math.radians(1.5)

    # --- noise floor [A] ---
    # Thermal/receiver noise is modelled as a complex circular Gaussian in
    # I/Q; its power |I + jQ|^2 is then Exponentially distributed with mean
    # `noise_floor_power` (equivalently, its amplitude |I + jQ| is Rayleigh
    # distributed -- same underlying process, reported in the power domain
    # because `RadarFrame.scale="linear_power"` is a power scale and CFAR
    # conventionally thresholds detector power/magnitude-squared data).
    # `noise_floor_power` is in arbitrary linear units normalized to 1.0;
    # only the *ratio* to target power (the SNR) matters for this sprint.
    noise_floor_power: float = 1.0

    # --- radar equation calibration [A], see module docstring ---
    ref_range_m: float = 1000.0
    ref_rcs_dbsm: float = -15.0
    ref_snr_db: float = 20.0
    rcs_dbsm_by_class: Mapping[EntityClass, float] = field(
        default_factory=lambda: {
            "drone": -15.0,
            "bird": -20.0,
            "manned_aircraft": 10.0,
            # [A] helicopter (ADR-011): 5 dB below a fixed-wing airliner, i.e. a few tens of
            # square metres. The gap to `manned_aircraft` is deliberately the same 5 dB that
            # separates drone from bird, so the difficulty of the new split is the difficulty
            # of a split this project has already measured (d' = 1.73 per look there).
            "helicopter": 5.0,
        }
    )

    # --- output ---
    scale: Scale = "linear_power"

    def __post_init__(self) -> None:
        if self.range_max_m <= 0:
            raise ValueError("range_max_m must be positive")
        if self.range_cell_m <= 0:
            raise ValueError("range_cell_m must be positive")
        if self.range_resolution_m <= 0:
            raise ValueError("range_resolution_m must be positive")
        if self.azimuth_cell_rad <= 0:
            raise ValueError("azimuth_cell_rad must be positive")
        if self.azimuth_beamwidth_rad <= 0:
            raise ValueError("azimuth_beamwidth_rad must be positive")
        if self.azimuth_max_rad <= self.azimuth_min_rad:
            raise ValueError("azimuth_max_rad must exceed azimuth_min_rad")
        if not (-math.pi <= self.azimuth_min_rad <= math.pi):
            raise ValueError("azimuth_min_rad outside [-pi, pi]; degrees passed?")
        if not (-math.pi <= self.azimuth_max_rad <= math.pi):
            raise ValueError("azimuth_max_rad outside [-pi, pi]; degrees passed?")
        if self.noise_floor_power <= 0:
            raise ValueError("noise_floor_power must be positive")
        if self.ref_range_m <= 0:
            raise ValueError("ref_range_m must be positive")


def default_radar_config() -> RadarRenderConfig:
    """Return the default rendering config (ROADMAP 8.4 cited ranges, [A])."""
    return RadarRenderConfig()
