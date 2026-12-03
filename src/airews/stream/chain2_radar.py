"""Chain 2 (ADR-005 Section 2): the radar-derived, primary alert chain.

Uses the REAL modules from main (not stubs):
- `airews.scenario.video_adapter`: video trajectory -> Scenario
- `airews.frames`: Scenario -> RadarFrame rendering
- `airews.imgproc`: RadarFrame -> CFAR + morphology + CCL -> Plot
- `airews.track`: Plot -> GNN+EKF tracker -> Track
- `airews.forecast`: Track -> CV forecaster -> ForecastResult
- `airews.risk`: ForecastResult + ProtectedVolume -> Alert

This module never imports `contracts.truth` directly (truth firewall,
ADR-004). It calls `video_trajectory_to_scenario` from `airews.scenario`,
which IS truth-allowed, and passes the returned object opaquely to
`render_radar_frame` from `airews.frames`. The scanner checks static
imports per file; this file has no `contracts.truth` import.

Assumptions:
- [A] `CAMERA_ASSUMPTIONS` and `TARGET_SIZE_BY_VISUAL_CLASS_M` are shown
  on screen by the caller (ADR-005 Section 4).
- [A] Camera FOV defaults to 60 degrees; bearing and elevation default to 0.
- [A] Radar grid: 1000 m range, 10 m cells, 2 deg azimuth cells. Smaller
  than the full sim for real-time demo performance.
- [A] Zone projected to ENU at a nominal range of 200 m for the
  ProtectedVolume, with z bounds [0, 500] m.
- [A] CV forecaster process noise: sigma_a = 5 m/s^2.
- [A] Risk engine: Monte-Carlo with 256 samples (fast for demo).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from airews.forecast import CVProcessNoiseConfig, forecast_cv
from airews.frames import RadarRenderConfig, make_noise_only_frame, render_radar_frame
from airews.imgproc import ImageProcChainConfig, RadarFrameStages, radar_frame_to_plots_with_stages
from airews.risk import RiskConfig, RiskEngine
from airews.scenario.camera import (
    CameraConfig,
    bearing_elevation_range_to_enu,
    pixel_to_bearing_elevation,
)
from airews.scenario.video_adapter import (
    DEFAULT_TARGET_SIZE_M,
    PixelObservation,
    from_video_detection,
    video_trajectory_to_scenario,
)
from airews.stream.zone import ZonePolygon
from airews.track.tracker import MultiTargetTracker, TrackerConfig
from contracts.radar import Plot, RadarFrame, Track
from contracts.risk import Alert, ForecastResult, HazardAssessment
from contracts.scenario import ProtectedVolume

logger = logging.getLogger("airews.stream.chain2")


# [A] Camera geometry assumptions for radar-conversion mode.
CAMERA_FOV_DEG = 60.0
CAMERA_FOV_RAD = math.radians(CAMERA_FOV_DEG)

# [A] Zone projection nominal range for ProtectedVolume construction.
ZONE_NOMINAL_RANGE_M = 200.0
ZONE_Z_MIN_M = 0.0
ZONE_Z_MAX_M = 500.0

# [A] Demo radar grid: smaller than full sim for performance.
DEMO_RADAR_CONFIG = RadarRenderConfig(
    radar_config_ref="demo/radar_v0_video_derived",
    range_max_m=1000.0,
    range_cell_m=10.0,
    azimuth_min_rad=-CAMERA_FOV_RAD / 2,
    azimuth_max_rad=CAMERA_FOV_RAD / 2,
    azimuth_cell_rad=math.radians(2.0),
    range_resolution_m=20.0,
    azimuth_beamwidth_rad=math.radians(3.0),
    noise_floor_power=1.0,
    ref_range_m=500.0,
    ref_rcs_dbsm=-15.0,
    ref_snr_db=20.0,
    scale="linear_power",
)

# [A] CV forecaster process noise.
DEMO_FORECAST_CONFIG = CVProcessNoiseConfig(sigma_a_mps2=5.0)

# Forecast horizons matching ROADMAP 9.2: Advisory 60 s, Caution 30 s, Warning 10 s.
FORECAST_HORIZONS_S = (10.0, 30.0, 60.0)

# Maximum observation buffer length (avoid unbounded memory in long streams).
MAX_OBS_BUFFER = 300


def format_assumptions_label() -> str:
    """Human-readable [A] assumptions string for `source_labels` (ADR-005 S4)."""
    sizes = ", ".join(f"{k}~{v}m" for k, v in DEFAULT_TARGET_SIZE_M.items())
    return (
        f"[A] pinhole camera, FOV={CAMERA_FOV_DEG:.0f} deg; "
        f"assumed real-world size by visual class: {sizes}; "
        f"radar grid: {DEMO_RADAR_CONFIG.range_max_m:.0f}m range, "
        f"{DEMO_RADAR_CONFIG.range_cell_m:.0f}m cells, "
        f"{math.degrees(DEMO_RADAR_CONFIG.azimuth_cell_rad):.1f} deg az cells; "
        f"zone projected at {ZONE_NOMINAL_RANGE_M:.0f}m nominal range; "
        f"radar scene follows one object (the longest-tracked video track)"
    )


def _make_camera_config(resolution_wh: tuple[int, int]) -> CameraConfig:
    """Build a CameraConfig from the video resolution and [A] assumptions."""
    return CameraConfig(
        horizontal_fov_rad=CAMERA_FOV_RAD,
        resolution_wh=resolution_wh,
        position_enu_m=(0.0, 0.0, 0.0),
        bearing_rad=0.0,
        elevation_rad=0.0,
    )


def _zone_to_protected_volume(
    zone: ZonePolygon, camera: CameraConfig
) -> ProtectedVolume | None:
    """Project the user-drawn pixel zone to an ENU polygon_prism volume.

    [A] Each zone vertex is projected through the camera model at a nominal
    range of ZONE_NOMINAL_RANGE_M. The resulting ENU east-north polygon
    is extruded vertically from ZONE_Z_MIN_M to ZONE_Z_MAX_M.
    """
    if not zone:
        return None
    vertices_en: list[tuple[float, float]] = []
    for x, y in zone.points_xy_px:
        bearing, elevation = pixel_to_bearing_elevation(x, y, camera)
        east, north, _up = bearing_elevation_range_to_enu(
            bearing, elevation, ZONE_NOMINAL_RANGE_M, camera.position_enu_m
        )
        vertices_en.append((east, north))
    return ProtectedVolume(
        volume_id="user-zone",
        kind="polygon_prism",
        z_min_m=ZONE_Z_MIN_M,
        z_max_m=ZONE_Z_MAX_M,
        polygon_en_m=tuple(vertices_en),
    )


@dataclass(frozen=True)
class RadarChainResult:
    """Output of one radar-chain tick."""

    frame: RadarFrame
    stages: RadarFrameStages
    plots: tuple[Plot, ...]
    tracks: tuple[Track, ...]
    forecasts: tuple[ForecastResult, ...]
    hazards: tuple[HazardAssessment, ...]
    alerts: tuple[Alert, ...]


class RadarChain:
    """Stateful radar-derived chain (ADR-005 Section 2).

    Accumulates per-track pixel observations from the video front end, and
    at each tick builds a Scenario -> RadarFrame -> CFAR+morphology+CCL ->
    tracker -> forecaster -> risk engine pipeline.
    """

    def __init__(
        self,
        resolution_wh: tuple[int, int],
        zone: ZonePolygon,
        rng: np.random.Generator,
    ) -> None:
        self._camera = _make_camera_config(resolution_wh)
        self._volume = _zone_to_protected_volume(zone, self._camera)
        self._rng = rng
        self._render_config = DEMO_RADAR_CONFIG
        self._imgproc_config = ImageProcChainConfig()
        self._tracker = MultiTargetTracker(rng=rng, config=TrackerConfig())
        risk_cfg = RiskConfig(
            method="mean_path",  # fast for demo (no MC sampling needed)
            n_samples=1,
            time_step_s=0.5,
        )
        self._risk_engine = RiskEngine(config=risk_cfg)
        self._observation_buffer: list[PixelObservation] = []
        self._visual_class: str | None = None
        self._visual_class_confidence: float | None = None
        self._plot_id_counter = 0
        self._last_obs_t: float = -1.0

    @property
    def has_volume(self) -> bool:
        return self._volume is not None

    def status_label(self) -> str:
        return (
            "scenario_sim=real, radar_sensor_sim=real, "
            "signal_processing_radar=real, tracker=real, "
            "forecaster=real, risk_engine=real"
        )

    def tick(
        self,
        detections: tuple[Any, ...],
        visual_class: str | None,
        visual_class_confidence: float | None,
        t_s: float,
        scan_id: int,
    ) -> RadarChainResult:
        """Run one complete radar-chain step.

        Args:
            detections: VideoDetection objects of ONE object (the caller's
                primary track, at most one per frame). The observation buffer
                is a single trajectory: mixing detections of different objects
                would make the simulated radar target jump between them.
            visual_class: best visual class from the tracked trajectory.
            visual_class_confidence: confidence for the visual class.
            t_s: current time in seconds.
            scan_id: monotonically increasing scan counter.
        """
        self._visual_class = visual_class
        self._visual_class_confidence = visual_class_confidence

        # Accumulate observations from detections
        for det in detections:
            try:
                obs = from_video_detection(det)
                # Ensure strictly increasing t_s
                if obs.t_s > self._last_obs_t:
                    self._observation_buffer.append(obs)
                    self._last_obs_t = obs.t_s
            except (ValueError, AttributeError):
                continue  # skip malformed detections

        # Trim buffer to prevent unbounded memory
        if len(self._observation_buffer) > MAX_OBS_BUFFER:
            self._observation_buffer = self._observation_buffer[-MAX_OBS_BUFFER:]

        # Build scenario and render radar frame
        frame = self._render_frame(t_s, scan_id)

        # CFAR + morphology + CCL
        plots, stages = radar_frame_to_plots_with_stages(
            frame, self._imgproc_config, plot_id_start=self._plot_id_counter
        )
        self._plot_id_counter += len(plots)

        # GNN+EKF tracker
        tracks = self._tracker.update(plots, t_s)

        # CV forecaster
        forecasts: list[ForecastResult] = []
        for track in tracks:
            try:
                fc = forecast_cv(
                    track, FORECAST_HORIZONS_S, DEMO_FORECAST_CONFIG
                )
                forecasts.append(fc)
            except Exception:
                logger.warning(
                    "forecast_cv failed for track %d", track.track_id, exc_info=True
                )

        # Risk engine
        all_hazards: list[HazardAssessment] = []
        all_alerts: list[Alert] = []
        if self._volume is not None:
            for fc in forecasts:
                try:
                    assessment, alert = self._risk_engine.assess(
                        fc, self._volume, t_s
                    )
                    all_hazards.append(assessment)
                    if alert is not None:
                        all_alerts.append(alert)
                except Exception:
                    logger.warning(
                        "risk assess failed for track %d", fc.track_id, exc_info=True
                    )

            # Prune tracks the tracker dropped
            live_ids = {t.track_id for t in tracks}
            prune_alerts = self._risk_engine.prune(live_ids, t_s)
            all_alerts.extend(prune_alerts)

        return RadarChainResult(
            frame=frame,
            stages=stages,
            plots=tuple(plots),
            tracks=tracks,
            forecasts=tuple(forecasts),
            hazards=tuple(all_hazards),
            alerts=tuple(all_alerts),
        )

    def _render_frame(self, t_s: float, scan_id: int) -> RadarFrame:
        """Build a Scenario from accumulated observations and render a
        RadarFrame, or return a noise-only frame if no observations yet."""
        if len(self._observation_buffer) == 0:
            return make_noise_only_frame(
                self._rng, self._render_config, scan_id, t_s
            )

        # Determine duration_s (must be > 0)
        last_t = self._observation_buffer[-1].t_s
        duration = max(last_t, 0.001)

        try:
            # Build Scenario via video_adapter (returns contracts.truth.Scenario
            # opaquely -- this module never imports contracts.truth directly)
            volumes = (self._volume,) if self._volume is not None else ()
            scenario = video_trajectory_to_scenario(
                self._observation_buffer,
                camera=self._camera,
                scenario_id=f"video-radar-demo-scan{scan_id}",
                seed=0,
                radar_config_ref=self._render_config.radar_config_ref,
                visual_class=self._visual_class,
                visual_class_confidence=self._visual_class_confidence,
                protected_volumes=volumes,
                duration_s=duration,
            )
            return render_radar_frame(
                scenario, t_s, self._rng, self._render_config, scan_id
            )
        except Exception:
            logger.warning(
                "scenario/render failed at t=%.3f, falling back to a noise-only frame",
                t_s,
                exc_info=True,
            )
            return make_noise_only_frame(
                self._rng, self._render_config, scan_id, t_s
            )
