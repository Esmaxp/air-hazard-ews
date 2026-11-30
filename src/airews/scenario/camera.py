"""Pinhole camera model for the video-to-ENU conversion (ADR-003 Section 4,
ADR-005 Section 2, ROADMAP 6.6 "radar-conversion mode").

This module holds the camera-geometry half of the video adapter: range from
apparent size, and pixel -> bearing/elevation -> ENU. The target-size table and
the top-level `Scenario` builder live in `video_adapter.py`.

Units (CLAUDE.md rule 4): metres, radians, seconds, ENU. Pixel coordinates
follow `contracts.video.VideoFrame`'s convention: origin top-left, x to the
right, y down.

Camera geometry assumptions [A] (all are explicit `CameraConfig` fields, never
hard-coded, and must be shown on screen by the web demo per CLAUDE.md rule 4
and ADR-005 Section 4):
- The camera has a single, fixed position in ENU metres (`position_enu_m`).
  There is no required relationship to the radar origin; the common and
  simplest choice -- and this module's documented default -- is to place the
  camera at the ENU origin, i.e. co-located with the simulated radar, because
  that is the only point every downstream consumer (`radar-sensor-sim`) can
  already render without extra assumptions. A real demo camera will rarely
  sit exactly at the radar, so this is a convenience default, not a claim;
  callers with a different camera placement must override it explicitly.
- The camera boresight direction is given by a compass bearing
  (`bearing_rad`, 0 = true north = ENU +y, positive = clockwise toward east =
  ENU +x) and an elevation above the local horizon (`elevation_rad`, positive
  = up). This mirrors the azimuth/elevation convention already used by
  `contracts.radar.Plot` (`check_azimuth`/`check_elevation` ranges), except
  `Plot`'s azimuth has no fixed "north" reference -- here bearing is always
  measured from true/ENU north because the camera is not necessarily at the
  radar's own boresight.
- The lens is modelled as an ideal pinhole with a known horizontal field of
  view (`horizontal_fov_rad`) and the image resolution it was calibrated
  against (`resolution_wh`); focal length in pixels is derived, never a
  separate free parameter, so there is exactly one FOV number to show in the
  UI.
- No lens distortion, rolling shutter, or roll (camera tilt about its own
  boresight) is modelled. A rolled camera will bias the elevation estimate
  near the image edges; out of scope for this sprint (see handoff note).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from contracts._base import check_azimuth, check_elevation


def _wrap_to_pi(angle_rad: float) -> float:
    """Wrap an angle into (-pi, pi], matching `contracts._base.check_azimuth`."""
    wrapped = math.remainder(angle_rad, 2.0 * math.pi)
    # math.remainder gives [-pi, pi]; nudge -pi to +pi to match check_azimuth's
    # closed [-pi, pi] bound without ever landing just outside it.
    if wrapped < -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


@dataclass(frozen=True)
class CameraConfig:
    """[A] Camera geometry assumptions for radar-conversion mode. See module
    docstring for what each field means and why. Nothing here is a hidden
    constant: every field must be passed explicitly or is a documented,
    overridable default.
    """

    horizontal_fov_rad: float
    resolution_wh: tuple[int, int]
    position_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bearing_rad: float = 0.0
    elevation_rad: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.horizontal_fov_rad < math.pi):
            raise ValueError(
                f"horizontal_fov_rad {self.horizontal_fov_rad} must lie in (0, pi) rad; "
                "degrees passed?"
            )
        w, h = self.resolution_wh
        if w <= 0 or h <= 0:
            raise ValueError(f"resolution_wh must be positive, got {self.resolution_wh}")
        check_azimuth(self.bearing_rad)
        check_elevation(self.elevation_rad)

    @property
    def focal_length_px(self) -> float:
        """Pinhole focal length in pixels, derived from FOV and resolution."""
        width_px, _ = self.resolution_wh
        return (width_px / 2.0) / math.tan(self.horizontal_fov_rad / 2.0)


def pinhole_range_m(apparent_size_px: float, real_size_m: float, focal_length_px: float) -> float:
    """Range estimate from apparent size (pinhole model): r = S * f / s.

    `apparent_size_px` (s) is the object's size on the image plane in pixels,
    `real_size_m` (S) is its assumed real-world characteristic size (ADR-005's
    per-class table, see `video_adapter.py`), `focal_length_px` (f) is
    `CameraConfig.focal_length_px`. [A] This is the standard thin-lens/pinhole
    similar-triangles approximation; it ignores perspective distortion and
    assumes the object's longest visible dimension is perpendicular to the
    line of sight (worst case over-estimates range for an oblique target).
    """
    if apparent_size_px <= 0:
        raise ValueError(f"apparent_size_px must be positive, got {apparent_size_px}")
    if real_size_m <= 0:
        raise ValueError(f"real_size_m must be positive, got {real_size_m}")
    if focal_length_px <= 0:
        raise ValueError(f"focal_length_px must be positive, got {focal_length_px}")
    return real_size_m * focal_length_px / apparent_size_px


def pixel_to_bearing_elevation(
    centroid_x_px: float, centroid_y_px: float, camera: CameraConfig
) -> tuple[float, float]:
    """Pixel centroid -> (bearing_rad, elevation_rad), absolute (ENU-north-referenced).

    [A] Pinhole angular offset from boresight: `atan2(pixel_offset, focal_length_px)`
    per axis, then added to the camera's own bearing/elevation. Elevation is
    clipped to the valid [-pi/2, pi/2] range rather than raised on overshoot:
    at the extreme edge of a wide-FOV lens pointed near the zenith/horizon the
    linear-offset approximation can nudge a fraction of a degree past the
    bound; clipping is a documented simplification, not silent data loss,
    since it only ever triggers within the lens's own stated FOV at near-90
    degree elevation, an unlikely sky-survey geometry.
    """
    width_px, height_px = camera.resolution_wh
    f = camera.focal_length_px
    dx_px = centroid_x_px - width_px / 2.0
    dy_px = centroid_y_px - height_px / 2.0  # image y grows downward
    bearing_offset_rad = math.atan2(dx_px, f)
    elevation_offset_rad = math.atan2(-dy_px, f)  # up in image -> positive elevation
    bearing_rad = _wrap_to_pi(camera.bearing_rad + bearing_offset_rad)
    elevation_rad = camera.elevation_rad + elevation_offset_rad
    elevation_rad = max(-math.pi / 2.0, min(math.pi / 2.0, elevation_rad))
    return bearing_rad, elevation_rad


def bearing_elevation_range_to_enu(
    bearing_rad: float,
    elevation_rad: float,
    range_m: float,
    origin_enu_m: tuple[float, float, float],
) -> tuple[float, float, float]:
    """(bearing, elevation, range) from `origin_enu_m` -> absolute ENU position.

    Bearing is clockwise from ENU north (+y), elevation is up from the local
    horizon, matching `CameraConfig`'s convention.
    """
    if range_m < 0:
        raise ValueError(f"range_m must be non-negative, got {range_m}")
    east = origin_enu_m[0] + range_m * math.cos(elevation_rad) * math.sin(bearing_rad)
    north = origin_enu_m[1] + range_m * math.cos(elevation_rad) * math.cos(bearing_rad)
    up = origin_enu_m[2] + range_m * math.sin(elevation_rad)
    return east, north, up


def pixel_to_enu(
    centroid_x_px: float, centroid_y_px: float, range_m: float, camera: CameraConfig
) -> tuple[float, float, float]:
    """Pixel centroid + an already-estimated range -> absolute ENU position."""
    bearing_rad, elevation_rad = pixel_to_bearing_elevation(centroid_x_px, centroid_y_px, camera)
    return bearing_elevation_range_to_enu(
        bearing_rad, elevation_rad, range_m, camera.position_enu_m
    )
