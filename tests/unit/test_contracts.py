"""Unit tests for contracts v0.2: valid objects build, invalid ones are rejected."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from contracts import (
    Alert,
    AlertView,
    ForecastResult,
    HazardAssessment,
    Plot,
    ProtectedVolume,
    RadarFrame,
    RawSegment,
    ScenarioSpec,
    SpectrogramPanel,
    SpectrogramSample,
    StreamMessage,
    Track,
    TruthOverlay,
    VideoDetection,
    VideoFrame,
)
from contracts.truth import EntityTruth, HazardEvent, Scenario

# ---------- builders ----------


def make_frame(**kw):
    args = dict(
        scan_id=0,
        t_s=0.0,
        image=np.zeros((4, 3), dtype=np.float32),
        scale="linear_power",
        range_axis_m=np.array([0.0, 1.0, 2.0, 3.0]),
        azimuth_axis_rad=np.array([-0.01, 0.0, 0.01]),
        range_cell_m=1.0,
        azimuth_cell_rad=0.01,
        noise_floor=1.0,
        radar_config_ref="radar/default",
    )
    args.update(kw)
    return RadarFrame(**args)


def make_plot(**kw):
    args = dict(
        plot_id=0, scan_id=0, t_s=0.0, source="frame_chain",
        range_m=100.0, azimuth_rad=0.1, snr_db=12.0,
    )
    args.update(kw)
    return Plot(**args)


def make_track(**kw):
    args = dict(
        track_id=1, t_s=0.0, state_mean=np.zeros(6), state_cov=np.eye(6),
        status="confirmed", hits=3, misses=0, age_scans=3,
    )
    args.update(kw)
    return Track(**args)


def make_spec(**kw):
    args = dict(
        scenario_id="s0001", seed=1, family="S4", duration_s=60.0,
        radar_config_ref="radar/default",
        protected_volumes=(
            ProtectedVolume(volume_id="v1", kind="cylinder", z_min_m=0.0, z_max_m=120.0,
                            center_en_m=(0.0, 0.0), radius_m=200.0),
        ),
    )
    args.update(kw)
    return ScenarioSpec(**args)


def make_entity(eid="d1"):
    t = np.arange(5, dtype=float)
    return EntityTruth(entity_id=eid, entity_class="drone", motion_model="cv",
                       t_s=t, states_enu=np.zeros((5, 6)))


def make_spectrogram(**kw):
    args = dict(
        array=np.zeros((64, 10)), source="real_kth", project_class="drone", raw_label="D1",
        range_cells=(2,), azimuth_index_range=(54, 204), stft_window="hann",
        stft_nperseg=32, stft_hop=16, normalization="log_global_mean",
        radar_params={"fc_hz": 77e9, "prf_hz": 17e3}, recording_id=3,
    )
    args.update(kw)
    return SpectrogramSample(**args)


def make_alert(**kw):
    args = dict(alert_id="a1", hazard_type="H1", level="caution", track_ids=(1,),
                t_issue_s=10.0, assessment_ids=("h1",))
    args.update(kw)
    return Alert(**args)


# ---------- generic rules ----------


def test_unknown_field_rejected_everywhere():
    with pytest.raises(ValidationError):
        make_plot(entity_id="d1")
    with pytest.raises(ValidationError):
        make_frame(truth=None)


def test_objects_are_frozen_and_arrays_read_only():
    fr = make_frame()
    with pytest.raises(ValidationError):
        fr.scan_id = 5
    with pytest.raises(ValueError):
        fr.image[0, 0] = 1.0


def test_input_array_is_copied_not_frozen():
    img = np.zeros((4, 3), dtype=np.float32)
    make_frame(image=img)
    img[0, 0] = 1.0  # caller's array stays writable


def test_non_array_rejected():
    with pytest.raises(ValidationError):
        make_frame(image=[[0.0]])


# ---------- scenario and truth ----------


def test_scenario_valid():
    sc = Scenario(spec=make_spec(), entities=(make_entity(),),
                  hazard_events=(HazardEvent(hazard_type="H1", entity_ids=("d1",),
                                             t_event_s=30.0, volume_id="v1"),))
    assert sc.spec.scenario_id == "s0001"


def test_scenario_rejects_unknown_entity_and_volume_and_late_event():
    for ev in (
        HazardEvent(hazard_type="H1", entity_ids=("x",), t_event_s=1.0),
        HazardEvent(hazard_type="H1", entity_ids=("d1",), t_event_s=1.0, volume_id="nope"),
        HazardEvent(hazard_type="H1", entity_ids=("d1",), t_event_s=99.0),
    ):
        with pytest.raises(ValidationError):
            Scenario(spec=make_spec(), entities=(make_entity(),), hazard_events=(ev,))


def test_duplicate_entity_rejected():
    with pytest.raises(ValidationError):
        Scenario(spec=make_spec(), entities=(make_entity(), make_entity()))


def test_entity_truth_shapes():
    with pytest.raises(ValidationError):
        EntityTruth(entity_id="d", entity_class="drone", motion_model="cv",
                    t_s=np.arange(5.0), states_enu=np.zeros((5, 4)))
    with pytest.raises(ValidationError):
        EntityTruth(entity_id="d", entity_class="drone", motion_model="cv",
                    t_s=np.array([0.0, 0.0]), states_enu=np.zeros((2, 6)))


def test_protected_volume_rules():
    with pytest.raises(ValidationError):
        ProtectedVolume(volume_id="v", kind="cylinder", z_min_m=0, z_max_m=10)
    with pytest.raises(ValidationError):
        ProtectedVolume(volume_id="v", kind="polygon_prism", z_min_m=0, z_max_m=10,
                        polygon_en_m=((0, 0), (1, 0)))
    with pytest.raises(ValidationError):
        ProtectedVolume(volume_id="v", kind="cylinder", z_min_m=10, z_max_m=0,
                        center_en_m=(0, 0), radius_m=1)
    ProtectedVolume(volume_id="v", kind="polygon_prism", z_min_m=0, z_max_m=10,
                    polygon_en_m=((0, 0), (1, 0), (0, 1)))


# ---------- radar ----------


def test_frame_axis_and_dtype_checks():
    with pytest.raises(ValidationError):
        make_frame(range_axis_m=np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ValidationError):
        make_frame(image=np.zeros((4, 3), dtype=np.int32))
    with pytest.raises(ValidationError):
        make_frame(azimuth_axis_rad=np.array([-5.0, 0.0, 5.0]))  # degrees slip
    with pytest.raises(ValidationError):
        make_frame(range_axis_m=np.array([0.0, 2.0, 1.0, 3.0]))


def test_plot_angle_bounds_catch_degrees():
    with pytest.raises(ValidationError):
        make_plot(azimuth_rad=45.0)
    with pytest.raises(ValidationError):
        make_plot(elevation_rad=30.0)
    make_plot(azimuth_rad=-math.pi, elevation_rad=0.2)


def test_plot_class_likelihood_must_be_distribution():
    make_plot(class_likelihood={"drone": 0.7, "bird": 0.3})
    with pytest.raises(ValidationError):
        make_plot(class_likelihood={"drone": 0.7, "bird": 0.7})
    with pytest.raises(ValidationError):
        make_plot(class_likelihood={"human": 1.0})


def test_track_covariance_checks():
    make_track()
    bad = np.eye(6)
    bad[0, 1] = 1.0
    with pytest.raises(ValidationError):
        make_track(state_cov=bad)
    with pytest.raises(ValidationError):
        make_track(state_cov=-np.eye(6))
    with pytest.raises(ValidationError):
        make_track(state_mean=np.zeros(4))
    with pytest.raises(ValidationError):
        make_track(state_mean=np.full(6, np.nan))


# ---------- signal ----------


def test_raw_segment():
    data = np.zeros((5, 256), dtype=np.complex64)
    RawSegment(data=data, range_m=50.0, t_s=1.0, edge_flag=False, raw_label="D1",
               recording_id=0, segment_idx=0, dataset_version="zenodo-5511912-v1.0")
    with pytest.raises(ValidationError):
        RawSegment(data=np.zeros((5, 256)), range_m=50.0, t_s=1.0, edge_flag=False,
                   raw_label="D1", recording_id=0, segment_idx=0, dataset_version="v1")
    with pytest.raises(ValidationError):
        RawSegment(data=data, range_m=50.0, t_s=1.0, edge_flag=False, raw_label="D1",
                   recording_id=130, segment_idx=0, dataset_version="v1")


def test_spectrogram_source_rules():
    make_spectrogram()
    make_spectrogram(project_class=None, raw_label="human_walk")
    with pytest.raises(ValidationError):
        make_spectrogram(scenario_id="s1")  # real with scenario id
    with pytest.raises(ValidationError):
        make_spectrogram(source="synthetic", recording_id=None, scenario_id="s1")  # no sim params
    make_spectrogram(source="synthetic", recording_id=None, scenario_id="s1",
                     simulator_params={"rpm": 6000})
    with pytest.raises(ValidationError):
        make_spectrogram(azimuth_index_range=(54, 300))
    with pytest.raises(ValidationError):
        make_spectrogram(range_cells=(5,))
    with pytest.raises(ValidationError):
        make_spectrogram(stft_hop=64)
    with pytest.raises(ValidationError):
        make_spectrogram(project_class="human")


# ---------- video ----------


def test_video_frame_and_detection():
    VideoFrame(frame_idx=0, t_s=0.0, image=np.zeros((4, 6, 3), dtype=np.uint8),
               source_id="v1", fps=30.0, resolution_wh=(6, 4))
    with pytest.raises(ValidationError):
        VideoFrame(frame_idx=0, t_s=0.0, image=np.zeros((4, 6, 3), dtype=np.uint8),
                   source_id="v1", fps=30.0, resolution_wh=(4, 6))
    with pytest.raises(ValidationError):
        VideoFrame(frame_idx=0, t_s=0.0, image=np.zeros((4, 6, 3), dtype=np.float32),
                   source_id="v1", fps=30.0, resolution_wh=(6, 4))
    VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                   centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2")
    with pytest.raises(ValidationError):
        VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                       centroid_xy_px=(30, 12), area_px=16, confidence=0.9, method_id="mog2")


def test_video_detection_visual_class_adr005():
    # ADR-005: visual_class/visual_class_confidence are optional but only together.
    VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                   centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2",
                   visual_class="drone", visual_class_confidence=0.8)
    VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                   centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2")
    with pytest.raises(ValidationError):
        VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                       centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2",
                       visual_class="bird")
    with pytest.raises(ValidationError):
        VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                       centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2",
                       visual_class_confidence=0.5)
    with pytest.raises(ValidationError):
        VideoDetection(frame_idx=0, t_s=0.0, bbox_xywh_px=(10, 10, 4, 4),
                       centroid_xy_px=(12, 12), area_px=16, confidence=0.9, method_id="mog2",
                       visual_class="cloud", visual_class_confidence=0.5)


# ---------- forecast and risk ----------


def test_forecast_samples_and_mixture():
    ForecastResult(track_id=1, t0_s=0.0, horizons_s=(10.0, 30.0, 60.0), kind="samples",
                   samples=np.zeros((3, 100, 6)), model_id="cv")
    w = np.full((3, 2), 0.5)
    ForecastResult(track_id=1, t0_s=0.0, horizons_s=(10.0, 30.0, 60.0),
                   kind="gaussian_mixture", mixture_weights=w,
                   mixture_means=np.zeros((3, 2, 6)),
                   mixture_covs=np.broadcast_to(np.eye(6), (3, 2, 6, 6)).copy(),
                   model_id="imm")
    with pytest.raises(ValidationError):
        ForecastResult(track_id=1, t0_s=0.0, horizons_s=(10.0, 30.0), kind="samples",
                       samples=np.zeros((3, 100, 6)), model_id="cv")
    with pytest.raises(ValidationError):
        ForecastResult(track_id=1, t0_s=0.0, horizons_s=(30.0, 10.0), kind="samples",
                       samples=np.zeros((2, 100, 6)), model_id="cv")
    with pytest.raises(ValidationError):
        ForecastResult(track_id=1, t0_s=0.0, horizons_s=(10.0,), kind="gaussian_mixture",
                       mixture_weights=np.array([[0.2, 0.2]]),
                       mixture_means=np.zeros((1, 2, 6)),
                       mixture_covs=np.zeros((1, 2, 6, 6)), model_id="imm")


def test_hazard_assessment_rules():
    HazardAssessment(assessment_id="h1", track_ids=(1,), t_s=0.0, hazard_type="H1",
                     horizons_s=(10.0, 30.0, 60.0), p_event=(0.1, 0.3, 0.6),
                     tte_quantile_levels=(0.5,), tte_quantiles_s=(40.0,),
                     alert_level="advisory")
    with pytest.raises(ValidationError):  # decreasing with horizon
        HazardAssessment(assessment_id="h1", track_ids=(1,), t_s=0.0, hazard_type="H1",
                         horizons_s=(10.0, 30.0), p_event=(0.5, 0.2), alert_level="none")
    with pytest.raises(ValidationError):  # H2 needs a pair
        HazardAssessment(assessment_id="h1", track_ids=(1,), t_s=0.0, hazard_type="H2",
                         horizons_s=(10.0,), p_event=(0.5,), alert_level="none")


def test_alert_times():
    make_alert(t_clear_s=20.0)
    with pytest.raises(ValidationError):
        make_alert(t_clear_s=5.0)


# ---------- stream ----------


def test_stream_message_modes():
    StreamMessage(t_s=0.0, mode="live", frame=make_frame(), plots=(make_plot(),),
                  tracks=(make_track(),), alerts=(AlertView(alert=make_alert(),
                                                            time_to_event_s=12.0),),
                  spectrogram=SpectrogramPanel(source="real_kth", image=np.zeros((8, 8)),
                                               class_decision="drone", confidence=0.8,
                                               source_label="spectrogram: real KTH recording, "
                                                            "scene: synthetic"),
                  truth_overlay=TruthOverlay())
    with pytest.raises(ValidationError):
        StreamMessage(t_s=0.0, mode="live", frame=make_frame(), frame_ref="r")
    with pytest.raises(ValidationError):
        StreamMessage(t_s=0.0, mode="video", truth_overlay=TruthOverlay())
    vf = VideoFrame(frame_idx=0, t_s=0.0, image=np.zeros((2, 2, 3), dtype=np.uint8),
                    source_id="v", fps=25.0, resolution_wh=(2, 2))
    with pytest.raises(ValidationError):
        StreamMessage(t_s=0.0, mode="live", video_frame=vf)
    StreamMessage(t_s=0.0, mode="video", video_frame=vf)
