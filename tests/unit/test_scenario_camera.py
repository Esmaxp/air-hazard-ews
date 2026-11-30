"""Unit tests for the pinhole camera model (src/airews/scenario/camera.py, T-1-02)."""

from __future__ import annotations

import math

import pytest

from airews.scenario.camera import (
    CameraConfig,
    bearing_elevation_range_to_enu,
    pinhole_range_m,
    pixel_to_bearing_elevation,
    pixel_to_enu,
)


def make_camera(**kw):
    args = dict(horizontal_fov_rad=math.radians(60.0), resolution_wh=(640, 480))
    args.update(kw)
    return CameraConfig(**args)


# ---------- CameraConfig validation ----------


def test_camera_config_rejects_bad_fov_and_resolution():
    with pytest.raises(ValueError):
        make_camera(horizontal_fov_rad=0.0)
    with pytest.raises(ValueError):
        make_camera(horizontal_fov_rad=math.pi)
    with pytest.raises(ValueError):
        make_camera(horizontal_fov_rad=90.0)  # degrees slip
    with pytest.raises(ValueError):
        make_camera(resolution_wh=(0, 480))
    with pytest.raises(ValueError):
        make_camera(bearing_rad=4.0)  # outside [-pi, pi]
    with pytest.raises(ValueError):
        make_camera(elevation_rad=2.0)  # outside [-pi/2, pi/2]


def test_focal_length_px_matches_fov_definition():
    cam = make_camera(horizontal_fov_rad=2.0 * math.atan(1.0), resolution_wh=(2, 480))
    # tan(fov/2) == 1 => focal_length_px == (width/2)/1 == width/2
    assert math.isclose(cam.focal_length_px, 1.0, rel_tol=1e-9)


# ---------- pinhole_range_m ----------


def test_pinhole_range_decreases_as_apparent_size_grows():
    f = 500.0
    real_size_m = 0.5
    r_far = pinhole_range_m(apparent_size_px=10.0, real_size_m=real_size_m, focal_length_px=f)
    r_near = pinhole_range_m(apparent_size_px=20.0, real_size_m=real_size_m, focal_length_px=f)
    assert r_near < r_far
    # halving apparent size at fixed real size doubles the estimated range
    assert math.isclose(r_far, 2.0 * r_near, rel_tol=1e-9)


def test_pinhole_range_rejects_non_positive_inputs():
    with pytest.raises(ValueError):
        pinhole_range_m(apparent_size_px=0.0, real_size_m=1.0, focal_length_px=500.0)
    with pytest.raises(ValueError):
        pinhole_range_m(apparent_size_px=10.0, real_size_m=0.0, focal_length_px=500.0)
    with pytest.raises(ValueError):
        pinhole_range_m(apparent_size_px=10.0, real_size_m=1.0, focal_length_px=0.0)


def test_same_apparent_size_different_real_size_gives_different_range():
    f = 500.0
    r_drone = pinhole_range_m(apparent_size_px=10.0, real_size_m=0.5, focal_length_px=f)
    r_airplane = pinhole_range_m(apparent_size_px=10.0, real_size_m=35.0, focal_length_px=f)
    assert r_airplane > r_drone
    assert math.isclose(r_airplane, r_drone * (35.0 / 0.5), rel_tol=1e-9)


# ---------- pixel <-> bearing/elevation/ENU ----------


def test_image_center_maps_to_boresight():
    cam = make_camera(bearing_rad=0.3, elevation_rad=0.1, resolution_wh=(640, 480))
    bearing_rad, elevation_rad = pixel_to_bearing_elevation(320, 240, cam)
    assert math.isclose(bearing_rad, 0.3, abs_tol=1e-9)
    assert math.isclose(elevation_rad, 0.1, abs_tol=1e-9)


def test_pixel_right_of_center_increases_bearing_clockwise():
    cam = make_camera(bearing_rad=0.0, elevation_rad=0.0)
    bearing_center, _ = pixel_to_bearing_elevation(320, 240, cam)
    bearing_right, _ = pixel_to_bearing_elevation(400, 240, cam)
    assert bearing_right > bearing_center


def test_pixel_above_center_increases_elevation():
    cam = make_camera(bearing_rad=0.0, elevation_rad=0.0)
    _, elevation_center = pixel_to_bearing_elevation(320, 240, cam)
    _, elevation_up = pixel_to_bearing_elevation(320, 100, cam)  # smaller y = higher in image
    assert elevation_up > elevation_center


def test_bearing_elevation_range_to_enu_cardinal_directions():
    origin = (0.0, 0.0, 0.0)
    # due north, level: +north, 0 east, 0 up
    east, north, up = bearing_elevation_range_to_enu(0.0, 0.0, 100.0, origin)
    assert math.isclose(east, 0.0, abs_tol=1e-9)
    assert math.isclose(north, 100.0, abs_tol=1e-9)
    assert math.isclose(up, 0.0, abs_tol=1e-9)
    # due east, level: +east, 0 north
    east, north, up = bearing_elevation_range_to_enu(math.pi / 2.0, 0.0, 100.0, origin)
    assert math.isclose(east, 100.0, abs_tol=1e-9)
    assert math.isclose(north, 0.0, abs_tol=1e-9)
    # straight up
    east, north, up = bearing_elevation_range_to_enu(0.0, math.pi / 2.0, 50.0, origin)
    assert math.isclose(up, 50.0, abs_tol=1e-9)


def test_bearing_elevation_range_to_enu_rejects_negative_range():
    with pytest.raises(ValueError):
        bearing_elevation_range_to_enu(0.0, 0.0, -1.0, (0.0, 0.0, 0.0))


def test_pixel_to_enu_respects_camera_position_offset():
    cam = make_camera(position_enu_m=(10.0, 20.0, 5.0), bearing_rad=0.0, elevation_rad=0.0)
    east, north, up = pixel_to_enu(320, 240, 100.0, cam)  # boresight, level
    assert math.isclose(east, 10.0, abs_tol=1e-6)
    assert math.isclose(north, 20.0 + 100.0, abs_tol=1e-6)
    assert math.isclose(up, 5.0, abs_tol=1e-6)
