"""airews.scenario (see CLAUDE.md ownership table).

Public re-exports for the video-to-scenario adapter (T-1-02); other scenario
families (S1-S8) are future work and will add their own exports here.
"""

from airews.scenario.camera import (
    CameraConfig,
    bearing_elevation_range_to_enu,
    pinhole_range_m,
    pixel_to_bearing_elevation,
    pixel_to_enu,
)
from airews.scenario.hazards import first_intrusion_time_s, point_in_volume
from airews.scenario.video_adapter import (
    DEFAULT_FALLBACK_ENTITY_CLASS,
    DEFAULT_FALLBACK_TARGET_SIZE_M,
    DEFAULT_TARGET_SIZE_M,
    VISUAL_TO_ENTITY_CLASS,
    PixelObservation,
    from_video_detection,
    video_trajectory_to_scenario,
)

__all__ = [
    "DEFAULT_FALLBACK_ENTITY_CLASS",
    "DEFAULT_FALLBACK_TARGET_SIZE_M",
    "DEFAULT_TARGET_SIZE_M",
    "VISUAL_TO_ENTITY_CLASS",
    "CameraConfig",
    "PixelObservation",
    "bearing_elevation_range_to_enu",
    "first_intrusion_time_s",
    "from_video_detection",
    "pinhole_range_m",
    "pixel_to_bearing_elevation",
    "pixel_to_enu",
    "point_in_volume",
    "video_trajectory_to_scenario",
]
