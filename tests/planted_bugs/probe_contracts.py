"""Contract edge-case probe used as evidence for docs/reviews/contracts-v0.2.md.

Run:  uv run python tests/planted_bugs/probe_contracts.py

Prints ACCEPTED / rejected for inputs that a strict contract should reject
(NaN/inf, small degree slips, smuggling channels, missing provenance). It only
constructs contract objects; it changes nothing. Not collected by pytest.
"""

from __future__ import annotations

import numpy as np
from pydantic import ValidationError

from contracts import (
    CONTRACTS_VERSION,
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
)
from contracts.truth import EntityTruth, HazardEvent

NAN, INF = float("nan"), float("inf")


def tryit(name, f):
    try:
        f()
        print(f"ACCEPTED  {name}")
        return True
    except (ValidationError, ValueError, TypeError) as e:
        print(f"rejected  {name}: {str(e).splitlines()[0][:80]}")
        return False


def frame(**kw):
    a = dict(scan_id=0, t_s=0.0, image=np.zeros((4, 3)), scale="db",
             range_axis_m=np.arange(4.0), azimuth_axis_rad=np.array([-0.01, 0, 0.01]),
             range_cell_m=1.0, azimuth_cell_rad=0.01, noise_floor=1.0, radar_config_ref="r")
    a.update(kw)
    return RadarFrame(**a)


def plot(**kw):
    a = dict(plot_id=0, scan_id=0, t_s=0.0, source="frame_chain", range_m=100.0,
             azimuth_rad=0.1, snr_db=1.0)
    a.update(kw)
    return Plot(**a)


def track(**kw):
    a = dict(track_id=0, t_s=0.0, state_mean=np.zeros(6), state_cov=np.eye(6),
             status="confirmed", hits=0, misses=0, age_scans=0)
    a.update(kw)
    return Track(**a)


def fc(**kw):
    a = dict(track_id=0, t0_s=0.0, horizons_s=(10.0,), kind="samples",
             samples=np.zeros((1, 5, 6)), model_id="m")
    a.update(kw)
    return ForecastResult(**a)


def ha(**kw):
    a = dict(assessment_id="a", track_ids=(1,), t_s=0.0, hazard_type="H1",
             horizons_s=(10.0,), p_event=(0.1,), alert_level="none")
    a.update(kw)
    return HazardAssessment(**a)


def alert(**kw):
    a = dict(alert_id="a", hazard_type="H1", level="warning", track_ids=(1,), t_issue_s=0.0,
             assessment_ids=("h",))
    a.update(kw)
    return Alert(**a)


def spec(**kw):
    a = dict(array=np.zeros((4, 4)), source="real_kth", project_class="drone", raw_label="D1",
             range_cells=(2,), azimuth_index_range=(54, 204), stft_window="hann",
             stft_nperseg=32, stft_hop=16, normalization="n", radar_params=dict(),
             recording_id=1)
    a.update(kw)
    return SpectrogramSample(**a)


def raw(**kw):
    a = dict(data=np.zeros((5, 256), dtype=complex), range_m=1.0, t_s=0.0, edge_flag=False,
             raw_label="D1", recording_id=0, segment_idx=0, dataset_version="v")
    a.update(kw)
    return RawSegment(**a)


def panel(**kw):
    a = dict(source="real_kth", image=np.zeros((2, 2)), class_decision="drone", confidence=0.5,
             source_label="spectrogram: real KTH recording, scene: synthetic")
    a.update(kw)
    return SpectrogramPanel(**a)


def vdet(**kw):
    a = dict(frame_idx=0, t_s=0.0, bbox_xywh_px=(0, 0, 2, 2), centroid_xy_px=(1, 1),
             area_px=1.0, confidence=0.5, method_id="m")
    a.update(kw)
    return VideoDetection(**a)


def vol(**kw):
    a = dict(volume_id="v", kind="cylinder", z_min_m=0, z_max_m=1, center_en_m=(0, 0),
             radius_m=1)
    a.update(kw)
    return ProtectedVolume(**a)


def sspec(**kw):
    a = dict(scenario_id="s", seed=1, family="S1", duration_s=10.0, radar_config_ref="r")
    a.update(kw)
    return ScenarioSpec(**a)


CASES = [
    # non-finite values (silent NaN)
    ("RadarFrame.image NaN", lambda: frame(image=np.full((4, 3), NAN))),
    ("RadarFrame.image inf", lambda: frame(image=np.full((4, 3), INF))),
    ("RadarFrame.t_s NaN", lambda: frame(t_s=NAN)),
    ("RadarFrame.noise_floor NaN", lambda: frame(noise_floor=NAN)),
    ("RadarFrame.range_axis_m contains NaN",
     lambda: frame(range_axis_m=np.array([0, 1, NAN, 3.0]))),
    ("RadarFrame.range_cell_m inf", lambda: frame(range_cell_m=INF)),
    ("Plot.t_s NaN", lambda: plot(t_s=NAN)),
    ("Plot.range_m NaN", lambda: plot(range_m=NAN)),
    ("Plot.range_m inf", lambda: plot(range_m=INF)),
    ("Plot.snr_db NaN", lambda: plot(snr_db=NAN)),
    ("Plot.azimuth_rad NaN", lambda: plot(azimuth_rad=NAN)),
    ("Plot.range_rate_mps NaN", lambda: plot(range_rate_mps=NAN)),
    ("Plot.class_likelihood NaN", lambda: plot(class_likelihood=dict(drone=NAN, bird=NAN))),
    ("Track.t_s NaN", lambda: track(t_s=NAN)),
    ("ForecastResult.samples NaN", lambda: fc(samples=np.full((1, 5, 6), NAN))),
    ("ForecastResult.horizons_s NaN", lambda: fc(horizons_s=(NAN,))),
    ("ForecastResult.coverage_levels NaN", lambda: fc(coverage_levels=(NAN,))),
    ("ForecastResult mixture_weights NaN", lambda: fc(
        kind="gaussian_mixture", samples=None, mixture_weights=np.array([[NAN]]),
        mixture_means=np.zeros((1, 1, 6)), mixture_covs=np.zeros((1, 1, 6, 6)))),
    ("HazardAssessment.p_event NaN", lambda: ha(p_event=(NAN,))),
    ("HazardAssessment.tte_quantiles_s NaN",
     lambda: ha(tte_quantile_levels=(0.5,), tte_quantiles_s=(NAN,))),
    ("Alert.t_issue_s NaN (t_clear check bypassed)",
     lambda: alert(t_issue_s=NAN, t_clear_s=5.0)),
    ("AlertView.time_to_event_s NaN", lambda: AlertView(alert=alert(), time_to_event_s=NAN)),
    ("SpectrogramSample.array NaN", lambda: spec(array=np.full((4, 4), NAN))),
    ("RawSegment.data NaN", lambda: raw(data=np.full((5, 256), NAN, dtype=complex))),
    ("SpectrogramPanel.image NaN", lambda: panel(image=np.full((2, 2), NAN))),
    ("StreamMessage.t_s NaN", lambda: StreamMessage(t_s=NAN, mode="live")),
    ("VideoDetection.confidence NaN", lambda: vdet(confidence=NAN)),
    ("ScenarioSpec.duration_s NaN", lambda: sspec(duration_s=NAN)),
    ("ScenarioSpec.duration_s inf", lambda: sspec(duration_s=INF)),
    ("ProtectedVolume.z_min_m NaN", lambda: vol(z_min_m=NAN)),
    ("HazardEvent.t_event_s NaN",
     lambda: HazardEvent(hazard_type="H1", entity_ids=("d",), t_event_s=NAN)),
    ("EntityTruth.states_enu NaN", lambda: EntityTruth(
        entity_id="d", entity_class="drone", motion_model="cv", t_s=np.arange(2.0),
        states_enu=np.full((2, 6), NAN))),
    # units: degree slips that fall inside the radian bounds
    ("Plot.azimuth_rad=2.0 (2 deg passed as rad)", lambda: plot(azimuth_rad=2.0)),
    ("RadarFrame azimuth axis [-1,0,1] (deg)",
     lambda: frame(azimuth_axis_rad=np.array([-1.0, 0, 1.0]))),
    ("RadarFrame.azimuth_cell_rad=1.0 (1 deg as rad)", lambda: frame(azimuth_cell_rad=1.0)),
    ("RadarFrame.range_cell_m=50 vs axis step 1 m", lambda: frame(range_cell_m=50.0)),
    # semantic consistency
    ("HazardAssessment horizons (30,10) unordered",
     lambda: ha(horizons_s=(30.0, 10.0), p_event=(0.1, 0.2))),
    ("HazardAssessment H2 with track pair (1,1)",
     lambda: ha(hazard_type="H2", track_ids=(1, 1))),
    ("HazardAssessment tte quantiles decreasing in level",
     lambda: ha(tte_quantile_levels=(0.1, 0.9), tte_quantiles_s=(50.0, 5.0))),
    ("SpectrogramSample raw D1 mapped to bird (ADR-002 map)",
     lambda: spec(project_class="bird")),
    ("SpectrogramSample mixed_species on a drone", lambda: spec(mixed_species=True)),
    ("SpectrogramSample nperseg 300 exceeds azimuth window 150",
     lambda: spec(stft_nperseg=300)),
    ("RawSegment.raw_label 'foo' (not in KTH label set)", lambda: raw(raw_label="foo")),
    ("ScenarioSpec duplicate volume_id", lambda: sspec(protected_volumes=(vol(), vol()))),
    ("VideoDetection area_px exceeds bbox area", lambda: vdet(area_px=1e6)),
    # smuggling channels and provenance
    ("RadarFrame.radar_config_ref carries truth text",
     lambda: frame(radar_config_ref="radar/default/entity=drone_3/x=120")),
    ("VideoDetection.method_id carries a label", lambda: vdet(method_id="gt:drone_3")),
    ("StreamMessage.source_labels carries truth", lambda: StreamMessage(
        t_s=0.0, mode="live", source_labels=dict(truth="drone at x=120 y=40"))),
    ("SpectrogramPanel real_kth with label 'synthetic'",
     lambda: panel(source_label="spectrogram: synthetic")),
    ("SpectrogramPanel.recording_id (provenance field)", lambda: panel(recording_id=5)),
    ("StreamMessage video mode + radar frame, no source label",
     lambda: StreamMessage(t_s=0.0, mode="video", frame=frame())),
    ("ScenarioSpec.config_hash (provenance field)", lambda: sspec(config_hash="abc")),
    ("TruthOverlay.model_construct() outside eval", lambda: TruthOverlay.model_construct()),
    ("ForecastResult mixture_covs not PSD", lambda: fc(
        kind="gaussian_mixture", samples=None, mixture_weights=np.array([[1.0]]),
        mixture_means=np.zeros((1, 1, 6)), mixture_covs=-np.ones((1, 1, 6, 6)))),
    ("Plot subclass with field gt_cls inside StreamMessage", lambda: _subclass_passthrough()),
]


def _subclass_passthrough():
    class _PlotWithLabel(Plot):  # TypeError from contracts 0.2.1 on (T-0-02c)
        gt_cls: str = "drone"  # evades FORBIDDEN_FIELD_PARTS (truth, entity, label, true_)

    p = _PlotWithLabel(plot_id=0, scan_id=0, t_s=0.0, source="frame_chain", range_m=1.0,
                       azimuth_rad=0.1, snr_db=1.0)
    msg = StreamMessage(t_s=0.0, mode="live", plots=(p,))
    assert msg.plots[0].gt_cls == "drone"  # truth reachable in-process
    assert "gt_cls" not in msg.model_dump()["plots"][0]  # stripped only on serialization


def main() -> int:
    accepted = sum(tryit(name, f) for name, f in CASES)
    fr = frame()
    try:
        fr.image.setflags(write=True)
        fr.image[0, 0] = 9.0
        print("ACCEPTED  read-only RadarFrame.image re-enabled via setflags(write=True)")
    except ValueError as e:
        print(f"rejected  setflags(write=True): {e}")
    print(f"{accepted}/{len(CASES)} probe inputs accepted by contracts {CONTRACTS_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
