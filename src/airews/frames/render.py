"""Scenario -> RadarFrame rendering (ROADMAP 6, 8.4; radar-sensor-sim mandate).

This module simulates the sensor: it reads `contracts.truth` (entity truth
states) and emits a `contracts.RadarFrame` that carries NO truth and NO
entity ids (CLAUDE.md rule 3 / ADR-004). `frames` is in `TRUTH_ALLOWED`
(`tests/unit/test_truth_firewall.py`) precisely for this purpose.

Public entry points:
- `render_radar_frame(scenario, t_s, config, rng, scan_id=0) -> RadarFrame`
  Renders one scan at time `t_s` from a `contracts.truth.Scenario`. An empty
  `scenario.entities` tuple naturally yields a noise-only frame -- no special
  case needed.
- `make_noise_only_frame(config, rng, scan_id=0, t_s=0.0) -> RadarFrame`
  Convenience wrapper for callers (e.g. an SC7-style Pfa test, or
  `signal-processing`'s CFAR unit tests) that want a noise-only frame
  without constructing a `Scenario` at all.

Assumptions [A] (beyond `config.py`'s physical ones):
- [A] Range is the 3-D slant range from the radar at the ENU origin:
  R = sqrt(x^2 + y^2 + z^2). `RadarFrame` has no elevation axis (it is a
  2-D range-azimuth scan, matching the contract), so elevation is folded
  into slant range and otherwise not modelled at the frame level.
- [A] Azimuth is bearing from local north, clockwise positive:
  theta = atan2(east, north) = atan2(x, y) in the ENU state convention
  (CLAUDE.md rule 4: x=east, y=north). This matches typical PPI-radar
  azimuth display convention and lands inside the contract's required
  [-pi, pi] range by construction (`atan2` codomain).
- [A] An entity's position at `t_s` is linearly interpolated between its
  truth samples (`EntityTruth.t_s`, `states_enu`). If `t_s` falls outside
  the entity's recorded time span, the entity is treated as not yet / no
  longer visible this scan (a cheap stand-in for "dropouts" -- full
  blind-sector/missing-scan modelling, ROADMAP 8.4, is NOT implemented
  this sprint; documented simplification, see `docs/handoffs/T-1-00.md`).
- [A] An entity exactly at the origin (R = 0) is skipped (azimuth
  undefined); this cannot occur for physically meaningful scenarios with
  the radar as a ground/tower sensor.
- [A] No Doppler axis/channel is rendered (`RadarFrame` has none); Doppler
  only appears downstream on `Plot.range_rate_mps`, not modelled here.
- [A] Micro-Doppler, clutter and scan dropouts are out of scope for
  `RadarFrame` this sprint (see `config.py` and the handoff note).

Performance: fully vectorized per entity (outer product over the whole
grid); for the default grid (~600 x 360 cells) and a handful of entities
this runs in low single-digit milliseconds on a laptop CPU, well inside the
"tens of milliseconds per frame" real-time budget.
"""

from __future__ import annotations

import math

import numpy as np

from contracts import RadarFrame
from contracts.truth import EntityTruth, Scenario

from airews.frames.config import RadarRenderConfig, default_radar_config
from airews.frames.grid import (
    build_axes,
    generate_noise_floor,
    power_to_db,
    snr_linear_from_radar_equation,
    target_power_grid,
)


def _interpolate_enu_position(entity: EntityTruth, t_s: float) -> tuple[float, float, float] | None:
    """Linearly interpolate (x, y, z) at `t_s`; None if outside the time span."""
    t = entity.t_s
    if t_s < t[0] or t_s > t[-1]:
        return None
    states = entity.states_enu
    x = float(np.interp(t_s, t, states[:, 0]))
    y = float(np.interp(t_s, t, states[:, 1]))
    z = float(np.interp(t_s, t, states[:, 2]))
    return x, y, z


def _bearing_rad(east_m: float, north_m: float) -> float:
    """Bearing from local north, clockwise positive; see module docstring [A]."""
    return math.atan2(east_m, north_m)


def _finalize_frame(
    power_grid: np.ndarray,
    range_axis_m: np.ndarray,
    azimuth_axis_rad: np.ndarray,
    config: RadarRenderConfig,
    scan_id: int,
    t_s: float,
) -> RadarFrame:
    if config.scale == "db":
        image = power_to_db(power_grid)
        noise_floor_out = float(power_to_db(config.noise_floor_power))
    else:
        image = power_grid
        noise_floor_out = config.noise_floor_power
    return RadarFrame(
        scan_id=scan_id,
        t_s=t_s,
        image=np.asarray(image, dtype=np.float64),
        scale=config.scale,
        range_axis_m=range_axis_m,
        azimuth_axis_rad=azimuth_axis_rad,
        range_cell_m=config.range_cell_m,
        azimuth_cell_rad=config.azimuth_cell_rad,
        noise_floor=noise_floor_out,
        radar_config_ref=config.radar_config_ref,
    )


def render_radar_frame(
    scenario: Scenario,
    t_s: float,
    rng: np.random.Generator,
    config: RadarRenderConfig | None = None,
    scan_id: int = 0,
) -> RadarFrame:
    """Render one `RadarFrame` scan from `scenario` truth at time `t_s`.

    No truth or entity ids are attached to the output (checked by
    `tests/unit/test_truth_firewall.py::test_no_truth_fields` on the
    contract itself, and by construction here: only scalar range/azimuth/
    power values are read out of each `EntityTruth`).
    """
    config = config or default_radar_config()
    range_axis_m, azimuth_axis_rad = build_axes(config)
    power_grid = generate_noise_floor(config, rng, (range_axis_m.size, azimuth_axis_rad.size))

    for entity in scenario.entities:
        pos = _interpolate_enu_position(entity, t_s)
        if pos is None:
            continue
        east_m, north_m, up_m = pos
        range_m = math.sqrt(east_m**2 + north_m**2 + up_m**2)
        if range_m <= 0.0:
            continue
        azimuth_rad = _bearing_rad(east_m, north_m)
        rcs_dbsm = config.rcs_dbsm_by_class.get(entity.entity_class, config.ref_rcs_dbsm)
        snr_linear = snr_linear_from_radar_equation(range_m, rcs_dbsm, config)
        peak_power = snr_linear * config.noise_floor_power
        power_grid = power_grid + target_power_grid(
            range_axis_m, azimuth_axis_rad, range_m, azimuth_rad, peak_power, config
        )

    return _finalize_frame(power_grid, range_axis_m, azimuth_axis_rad, config, scan_id, t_s)


def make_noise_only_frame(
    rng: np.random.Generator,
    config: RadarRenderConfig | None = None,
    scan_id: int = 0,
    t_s: float = 0.0,
) -> RadarFrame:
    """Noise-only `RadarFrame` (no entities), for cheap Pfa-style checks.

    Equivalent to `render_radar_frame` on a `Scenario` with an empty entity
    tuple, provided so callers (e.g. `signal-processing`'s CFAR tests) do
    not need to construct a `Scenario`/`ScenarioSpec` just to get noise.
    The full statistical SC7 Pfa experiment (many frames, CI on empirical
    Pfa) is deferred this sprint per ADR-005 Section 6; this function only
    provides the cheap generation capability.
    """
    config = config or default_radar_config()
    range_axis_m, azimuth_axis_rad = build_axes(config)
    power_grid = generate_noise_floor(config, rng, (range_axis_m.size, azimuth_axis_rad.size))
    return _finalize_frame(power_grid, range_axis_m, azimuth_axis_rad, config, scan_id, t_s)
