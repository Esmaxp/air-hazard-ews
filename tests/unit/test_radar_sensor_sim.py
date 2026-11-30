"""Unit tests for `airews.frames` / `airews.sensor` (T-1-00).

Covers: grid construction, radar-equation SNR scaling, PSF placement,
noise-only frame statistics, one-target frame peak location, and that
every rendered frame validates against the `RadarFrame` contract.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from contracts import RadarFrame
from contracts.truth import EntityTruth, Scenario
from contracts.scenario import ScenarioSpec

from airews.frames.config import RadarRenderConfig, default_radar_config
from airews.frames.grid import (
    build_axes,
    generate_noise_floor,
    snr_linear_from_radar_equation,
    target_power_grid,
    wrap_angle_rad,
)
from airews.frames.render import make_noise_only_frame, render_radar_frame
from airews.sensor import make_noise_only_frame as sensor_make_noise_only_frame
from airews.sensor import render_radar_frame as sensor_render_radar_frame

# ---------- helpers ----------


def small_config(**kw) -> RadarRenderConfig:
    """A smaller-than-default grid so tests run fast."""
    args = dict(range_max_m=600.0, range_cell_m=5.0, azimuth_cell_rad=math.radians(1.0))
    args.update(kw)
    return RadarRenderConfig(**args)


def make_scenario(entities: tuple[EntityTruth, ...] = (), duration_s: float = 10.0) -> Scenario:
    spec = ScenarioSpec(
        scenario_id="t1", seed=0, family="S1", duration_s=duration_s,
        radar_config_ref="sim/radar_v0",
    )
    return Scenario(spec=spec, entities=entities)


def stationary_entity(
    eid: str, east_m: float, north_m: float, up_m: float, entity_class: str = "drone"
) -> EntityTruth:
    t = np.array([0.0, 10.0])
    states = np.array(
        [[east_m, north_m, up_m, 0.0, 0.0, 0.0], [east_m, north_m, up_m, 0.0, 0.0, 0.0]]
    )
    return EntityTruth(entity_id=eid, entity_class=entity_class, motion_model="cv",
                        t_s=t, states_enu=states)


# ---------- grid primitives ----------


def test_build_axes_strictly_increasing_and_in_bounds():
    config = small_config()
    range_axis, azimuth_axis = build_axes(config)
    assert np.all(np.diff(range_axis) > 0)
    assert np.all(np.diff(azimuth_axis) > 0)
    assert np.all(range_axis >= 0.0)
    assert np.all(np.abs(azimuth_axis) <= math.pi)
    # full-circle span: strictly inside (-pi, pi), never equal (contract margin)
    assert azimuth_axis[0] > -math.pi
    assert azimuth_axis[-1] < math.pi


def test_snr_scales_as_inverse_fourth_power_of_range():
    config = default_radar_config()
    snr_at_ref = snr_linear_from_radar_equation(config.ref_range_m, config.ref_rcs_dbsm, config)
    snr_at_double = snr_linear_from_radar_equation(
        2.0 * config.ref_range_m, config.ref_rcs_dbsm, config
    )
    assert snr_at_ref == pytest.approx(10.0 ** (config.ref_snr_db / 10.0))
    # R -> 2R must divide SNR by 2^4 = 16 (ROADMAP 8.4 R^-4 dependence)
    assert snr_at_ref / snr_at_double == pytest.approx(16.0, rel=1e-6)


def test_snr_scales_linearly_with_rcs():
    config = default_radar_config()
    snr_ref = snr_linear_from_radar_equation(config.ref_range_m, config.ref_rcs_dbsm, config)
    snr_plus_10db = snr_linear_from_radar_equation(
        config.ref_range_m, config.ref_rcs_dbsm + 10.0, config
    )
    assert snr_plus_10db / snr_ref == pytest.approx(10.0, rel=1e-6)


def test_target_power_grid_peaks_at_target_cell():
    config = small_config()
    range_axis, azimuth_axis = build_axes(config)
    target_range = float(range_axis[20])
    target_az = float(azimuth_axis[10])
    grid = target_power_grid(range_axis, azimuth_axis, target_range, target_az, 100.0, config)
    peak_r, peak_a = np.unravel_index(np.argmax(grid), grid.shape)
    assert peak_r == 20
    assert peak_a == 10
    assert grid[peak_r, peak_a] == pytest.approx(100.0, rel=1e-6)
    # spread over neighbouring cells, not a single-cell spike
    assert grid[19, 10] > 0.0
    assert grid[21, 10] > 0.0
    assert grid[20, 9] > 0.0
    assert grid[20, 11] > 0.0


def test_wrap_angle_handles_branch_cut():
    assert wrap_angle_rad(math.pi + 0.1) == pytest.approx(-math.pi + 0.1)
    assert wrap_angle_rad(-math.pi - 0.1) == pytest.approx(math.pi - 0.1)


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        RadarRenderConfig(range_max_m=0.0)
    with pytest.raises(ValueError):
        RadarRenderConfig(azimuth_min_rad=1.0, azimuth_max_rad=0.5)
    with pytest.raises(ValueError):
        RadarRenderConfig(azimuth_min_rad=math.radians(200))


# ---------- noise-only frames (SC7-style capability) ----------


def test_noise_only_frame_validates_and_has_no_strong_spurious_returns():
    rng = np.random.default_rng(42)
    config = small_config(noise_floor_power=1.0)
    frame = make_noise_only_frame(rng, config=config)

    assert isinstance(frame, RadarFrame)
    # round-trips through the contract validator again
    RadarFrame.model_validate(frame.model_dump())

    image = frame.image
    mean_power = float(np.mean(image))
    # exponential(mean=1.0): E[X] = 1.0, large-N relative error is small
    assert mean_power == pytest.approx(config.noise_floor_power, rel=0.15)
    # P(X > 5*mean) = exp(-5) ~ 0.0067 for a true exponential: "most cells"
    # stay within a few multiples of the noise floor.
    frac_above_5x = float(np.mean(image > 5.0 * config.noise_floor_power))
    assert frac_above_5x < 0.05
    frac_above_3x = float(np.mean(image > 3.0 * config.noise_floor_power))
    assert frac_above_3x < 0.15


def test_noise_only_frame_is_reproducible_with_same_generator_state():
    config = small_config()
    frame_a = make_noise_only_frame(np.random.default_rng(7), config=config)
    frame_b = make_noise_only_frame(np.random.default_rng(7), config=config)
    assert np.array_equal(frame_a.image, frame_b.image)


def test_sensor_package_reexports_same_functions():
    assert sensor_make_noise_only_frame is make_noise_only_frame
    assert sensor_render_radar_frame is render_radar_frame


# ---------- one-target frames ----------


def test_one_target_frame_peak_near_true_position():
    config = small_config()
    east_m, north_m, up_m = 300.0, 400.0, 0.0
    expected_range = math.sqrt(east_m**2 + north_m**2 + up_m**2)
    expected_az = math.atan2(east_m, north_m)

    entity = stationary_entity("d1", east_m, north_m, up_m)
    scenario = make_scenario(entities=(entity,))
    rng = np.random.default_rng(1)
    frame = render_radar_frame(scenario, t_s=5.0, rng=rng, config=config)

    RadarFrame.model_validate(frame.model_dump())

    peak_r, peak_a = np.unravel_index(np.argmax(frame.image), frame.image.shape)
    peak_range = frame.range_axis_m[peak_r]
    peak_az = frame.azimuth_axis_rad[peak_a]

    assert abs(peak_range - expected_range) <= 2 * config.range_cell_m
    az_err = abs(wrap_angle_rad(peak_az - expected_az))
    assert az_err <= 2 * config.azimuth_cell_rad
    # the peak is a clear detection well above the noise floor
    assert frame.image[peak_r, peak_a] > 50.0 * config.noise_floor_power


def test_target_outside_time_span_is_not_rendered():
    """[A] an entity outside its recorded time span is not visible this scan."""
    config = small_config()
    t = np.array([0.0, 1.0])
    states = np.array([[300.0, 400.0, 0.0, 0, 0, 0], [300.0, 400.0, 0.0, 0, 0, 0]])
    entity = EntityTruth(entity_id="d1", entity_class="drone", motion_model="cv",
                          t_s=t, states_enu=states)
    scenario = make_scenario(entities=(entity,))

    frame_in_span = render_radar_frame(
        scenario, t_s=0.5, rng=np.random.default_rng(2), config=config
    )
    frame_out_of_span = render_radar_frame(
        scenario, t_s=99.0, rng=np.random.default_rng(2), config=config
    )
    assert np.max(frame_in_span.image) > np.max(frame_out_of_span.image)


def test_render_with_no_entities_equals_noise_only_statistics():
    config = small_config()
    scenario = make_scenario(entities=())
    frame = render_radar_frame(scenario, t_s=0.0, rng=np.random.default_rng(3), config=config)
    assert isinstance(frame, RadarFrame)
    mean_power = float(np.mean(frame.image))
    assert mean_power == pytest.approx(config.noise_floor_power, rel=0.15)


def test_output_frame_has_no_truth_or_entity_fields():
    """Belt-and-suspenders on top of the generic firewall test."""
    entity = stationary_entity("secret-entity-id", 300.0, 400.0, 0.0)
    scenario = make_scenario(entities=(entity,))
    frame = render_radar_frame(
        scenario, t_s=5.0, rng=np.random.default_rng(4), config=small_config()
    )
    dumped = frame.model_dump()
    assert "entity_id" not in dumped
    assert "secret-entity-id" not in repr(dumped)


def test_multiple_entities_each_produce_a_detectable_peak():
    e1 = stationary_entity("d1", 300.0, 400.0, 0.0)
    e2 = stationary_entity("d2", -200.0, 100.0, 0.0, entity_class="bird")
    scenario = make_scenario(entities=(e1, e2))
    config = small_config()
    frame = render_radar_frame(scenario, t_s=1.0, rng=np.random.default_rng(5), config=config)

    for east_m, north_m, up_m in ((300.0, 400.0, 0.0), (-200.0, 100.0, 0.0)):
        expected_range = math.sqrt(east_m**2 + north_m**2 + up_m**2)
        expected_az = math.atan2(east_m, north_m)
        r_idx = int(np.argmin(np.abs(frame.range_axis_m - expected_range)))
        a_idx = int(np.argmin(np.abs(wrap_angle_rad(frame.azimuth_axis_rad - expected_az))))
        assert frame.image[r_idx, a_idx] > 10.0 * config.noise_floor_power


def test_db_scale_output_is_consistent_with_linear_power():
    config = small_config(scale="db")
    scenario = make_scenario(entities=(stationary_entity("d1", 300.0, 400.0, 0.0),))
    frame = render_radar_frame(scenario, t_s=0.0, rng=np.random.default_rng(6), config=config)
    assert frame.scale == "db"
    # dB frame's peak must correspond to a much higher value than its noise floor
    assert np.max(frame.image) > frame.noise_floor + 10.0


# ---------- performance (loose smoke bound, not a strict benchmark) ----------


def test_default_grid_renders_within_a_generous_time_budget():
    config = default_radar_config()
    scenario = make_scenario(entities=(stationary_entity("d1", 300.0, 400.0, 0.0),))
    rng = np.random.default_rng(8)
    start = time.perf_counter()
    render_radar_frame(scenario, t_s=0.0, rng=rng, config=config)
    elapsed_s = time.perf_counter() - start
    assert elapsed_s < 2.0  # real-time budget is "tens of ms"; generous CI margin
