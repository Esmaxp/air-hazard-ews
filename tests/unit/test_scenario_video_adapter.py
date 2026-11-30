"""Unit tests for the video-to-scenario adapter (src/airews/scenario/video_adapter.py, T-1-02)."""

from __future__ import annotations

import math

import pytest

from contracts.scenario import ProtectedVolume
from contracts.truth import Scenario

from airews.scenario.camera import CameraConfig
from airews.scenario.video_adapter import (
    DEFAULT_TARGET_SIZE_M,
    PixelObservation,
    video_trajectory_to_scenario,
)


def make_camera(**kw):
    args = dict(horizontal_fov_rad=math.radians(60.0), resolution_wh=(640, 480))
    args.update(kw)
    return CameraConfig(**args)


def shrinking_bbox_observations(n: int = 5, start_w: float = 40.0, step: float = -5.0):
    """A target whose bbox shrinks over time: it is flying away (apparent size down,
    range up)."""
    obs = []
    for i in range(n):
        w = start_w + i * step
        obs.append(PixelObservation(t_s=float(i), centroid_x_px=320.0, centroid_y_px=240.0,
                                     bbox_w_px=w, bbox_h_px=w))
    return obs


# ---------- basic construction and contract validity ----------


def test_output_is_a_valid_scenario_with_family_video():
    sc = video_trajectory_to_scenario(
        shrinking_bbox_observations(),
        camera=make_camera(),
        scenario_id="video-s1",
        seed=0,
        radar_config_ref="radar/default",
        visual_class="drone",
    )
    assert isinstance(sc, Scenario)
    assert sc.spec.family == "video"
    assert len(sc.entities) == 1
    entity = sc.entities[0]
    assert entity.entity_class == "drone"
    assert entity.motion_model == "video_pinhole_estimate"
    assert entity.states_enu.shape == (5, 6)
    assert entity.parameters["visual_class"] == "drone"
    assert entity.parameters["is_estimated_truth"] is True


def test_rejects_empty_observations():
    with pytest.raises(ValueError):
        video_trajectory_to_scenario(
            [], camera=make_camera(), scenario_id="s", seed=0,
            radar_config_ref="radar/default", visual_class="drone",
        )


def test_rejects_non_increasing_t_s():
    obs = [
        PixelObservation(t_s=1.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
        PixelObservation(t_s=1.0, centroid_x_px=321, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
    ]
    with pytest.raises(ValueError):
        video_trajectory_to_scenario(
            obs, camera=make_camera(), scenario_id="s", seed=0,
            radar_config_ref="radar/default", visual_class="drone",
        )


# ---------- apparent size -> range behaviour (pinhole model wired end to end) ----------


def test_apparent_size_growing_gives_decreasing_range_over_time():
    # bbox grows over time (target approaching) => estimated range should fall.
    obs = [
        PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
        PixelObservation(t_s=1.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=20, bbox_h_px=20),
        PixelObservation(t_s=2.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=40, bbox_h_px=40),
    ]
    sc = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone",
    )
    ranges = sc.entities[0].parameters["estimated_range_m"]
    assert ranges[0] > ranges[1] > ranges[2]
    # north coordinate (boresight axis at bearing=elevation=0) should shrink too
    north = sc.entities[0].states_enu[:, 1]
    assert north[0] > north[1] > north[2]


def test_different_visual_class_same_apparent_size_gives_different_range():
    obs = [
        PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
        PixelObservation(t_s=1.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
    ]
    sc_drone = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone",
    )
    sc_airplane = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="airplane",
    )
    r_drone = sc_drone.entities[0].parameters["estimated_range_m"][0]
    r_airplane = sc_airplane.entities[0].parameters["estimated_range_m"][0]
    assert r_airplane > r_drone
    expected_ratio = DEFAULT_TARGET_SIZE_M["airplane"] / DEFAULT_TARGET_SIZE_M["drone"]
    assert math.isclose(r_airplane / r_drone, expected_ratio, rel_tol=1e-9)
    assert sc_airplane.entities[0].entity_class == "manned_aircraft"
    assert sc_drone.entities[0].entity_class == "drone"


# ---------- classifier-disabled fallback ----------


def test_none_visual_class_uses_fallback_size_and_class():
    obs = shrinking_bbox_observations()
    sc = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class=None,
    )
    entity = sc.entities[0]
    assert entity.entity_class == "drone"  # DEFAULT_FALLBACK_ENTITY_CLASS
    assert entity.parameters["target_size_m"] == DEFAULT_TARGET_SIZE_M["drone"]


def test_target_size_table_override_changes_range():
    obs = [
        PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240, bbox_w_px=10, bbox_h_px=10),
    ]
    sc_default = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone", duration_s=5.0,
    )
    sc_override = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone",
        target_size_table={"drone": 1.0}, duration_s=5.0,
    )
    r_default = sc_default.entities[0].parameters["estimated_range_m"][0]
    r_override = sc_override.entities[0].parameters["estimated_range_m"][0]
    expected = r_default * (1.0 / DEFAULT_TARGET_SIZE_M["drone"])
    assert math.isclose(r_override, expected, rel_tol=1e-9)


def test_unknown_visual_class_not_in_table_raises():
    obs = shrinking_bbox_observations()
    with pytest.raises(ValueError):
        video_trajectory_to_scenario(
            obs, camera=make_camera(), scenario_id="s", seed=0,
            radar_config_ref="radar/default",
            visual_class="cloud",  # not one of the four VisualClass values / table entries
        )


# ---------- duration_s defaulting ----------


def test_single_observation_at_t0_requires_explicit_duration():
    obs = [PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240,
                             bbox_w_px=10, bbox_h_px=10)]
    with pytest.raises(ValueError):
        video_trajectory_to_scenario(
            obs, camera=make_camera(), scenario_id="s", seed=0,
            radar_config_ref="radar/default", visual_class="drone",
        )
    sc = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone", duration_s=1.0,
    )
    assert sc.spec.duration_s == 1.0


# ---------- H1 labeling wired through protected_volumes ----------


def test_h1_label_computed_when_drone_enters_protected_volume():
    # Camera at the origin, boresight north/level; target flies straight toward
    # the camera (apparent size grows => north/range shrinks), starting well
    # outside a 50 m-radius cylinder and ending well inside it.
    obs = [
        PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240,
                          bbox_w_px=2.5, bbox_h_px=2.5),
        PixelObservation(t_s=1.0, centroid_x_px=320, centroid_y_px=240,
                          bbox_w_px=5.0, bbox_h_px=5.0),
        PixelObservation(t_s=2.0, centroid_x_px=320, centroid_y_px=240,
                          bbox_w_px=50.0, bbox_h_px=50.0),
    ]
    volume = ProtectedVolume(volume_id="v1", kind="cylinder", z_min_m=-10.0, z_max_m=200.0,
                              center_en_m=(0.0, 0.0), radius_m=50.0)
    sc = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="drone",
        protected_volumes=(volume,),
    )
    assert len(sc.hazard_events) == 1
    event = sc.hazard_events[0]
    assert event.hazard_type == "H1"
    assert event.entity_ids == ("video-0",)
    assert event.volume_id == "v1"
    assert event.t_event_s == 2.0


def test_h1_not_labeled_for_non_drone_entity():
    obs = [
        PixelObservation(t_s=0.0, centroid_x_px=320, centroid_y_px=240,
                          bbox_w_px=2.5, bbox_h_px=2.5),
        PixelObservation(t_s=1.0, centroid_x_px=320, centroid_y_px=240,
                          bbox_w_px=50.0, bbox_h_px=50.0),
    ]
    volume = ProtectedVolume(volume_id="v1", kind="cylinder", z_min_m=-10.0, z_max_m=2000.0,
                              center_en_m=(0.0, 0.0), radius_m=5000.0)
    sc = video_trajectory_to_scenario(
        obs, camera=make_camera(), scenario_id="s", seed=0,
        radar_config_ref="radar/default", visual_class="bird",
        protected_volumes=(volume,),
    )
    assert sc.hazard_events == ()
