"""airews.sensor (see CLAUDE.md ownership table).

Sensor-simulation entry point: `Scenario` truth -> `contracts.RadarFrame`.
The frame-model implementation (grid, PSF, radar equation, noise floor)
lives in `airews.frames` and is re-exported here unchanged so callers can
import either `from airews.sensor import render_radar_frame` or
`from airews.frames import render_radar_frame` -- both resolve to the same
function. See `docs/handoffs/T-1-00.md` for the exact signatures and [A]
assumptions.
"""

from airews.frames.config import RadarRenderConfig, default_radar_config
from airews.frames.render import make_noise_only_frame, render_radar_frame

__all__ = [
    "RadarRenderConfig",
    "default_radar_config",
    "make_noise_only_frame",
    "render_radar_frame",
]
