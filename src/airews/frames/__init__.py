"""airews.frames (see CLAUDE.md ownership table).

Frame model: range-azimuth grid, noise floor, point-spread function and
radar-equation amplitude (`config.py`, `grid.py`), composed into
`contracts.RadarFrame` objects by `render.py`. See `docs/handoffs/T-1-00.md`
for the public API and assumptions; `src/airews/sensor/` re-exports the
same functions as the package's sensor-simulation entry point.
"""

from airews.frames.config import RadarRenderConfig, default_radar_config
from airews.frames.render import make_noise_only_frame, render_radar_frame

__all__ = [
    "RadarRenderConfig",
    "default_radar_config",
    "make_noise_only_frame",
    "render_radar_frame",
]
