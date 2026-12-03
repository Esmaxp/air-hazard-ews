"""`FusedSession`: orchestrates chain 1 (video) and chain 2 (radar-derived)
into one fused `StreamMessage(mode="video")` per emitted frame (ADR-005
Section 4: both panels live side by side).

Coordinate spaces: a zone the user draws is against the display resolution
(`max_width_px`-downsized). Chain 1's real front end reads the video at
its original resolution, so this module scales the zone up to original
resolution before calling it, and scales detections (and the frame) back
down to display resolution.

Assumptions:
- [A] One `numpy.random.Generator` is created per session from an explicit
  `seed` (project rule 5: no global seed).
- [A] Chain 2 ticks once per emitted video frame -- simplest
  synchronization for a demo.
- [A] MP4 recording composites both panels side by side.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from airews.stream.chain1_video import run_chain1
from airews.stream.chain2_radar import RadarChain, RadarChainResult, format_assumptions_label
from airews.stream.video_source import (
    VideoSource,
    VideoSourceError,
    compute_display_size,
    resize_for_wire,
)
from airews.stream.wire import encode_stage_image
from airews.stream.zone import ZonePolygon
from airews.video.appearance import AppearanceDetector, is_appearance_detection
from airews.video.classifier import VisualClassifier
from airews.video.config import ClassifierConfig, VideoFrontEndConfig
from airews.video.errors import VideoFrontEndError
from airews.video.loader import processing_size
from airews.video.stages import DetectionStages
from airews.video.trajectory import TrackTrajectory
from contracts.stream import AlertView, StreamMessage

logger = logging.getLogger("airews.stream.session")

# ADR-005 Section 4: exact wording.
MODE_LABEL = "trajectory from video, radar simulated"

DEFAULT_MAX_WIDTH_PX = 960

# Trained visual classifier; the checkpoint names its own experiment. Local file, not in git;
# without it the front end runs unclassified (ADR-005 Section 6 fallback).
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CLASSIFIER_WEIGHTS = REPO_ROOT / "models" / "visual_classifier.pth"

# [A] Largest source-frame skip for the video front end (see run()).
MAX_FRAME_STRIDE = 2

# [A] Points of each tracked object's trail sent to the UI.
TRAIL_POINTS = 30


def _front_end_config(weights: Path | None) -> VideoFrontEndConfig:
    if weights is not None and weights.is_file():
        return VideoFrontEndConfig(classifier=ClassifierConfig(weights_path=str(weights)))
    return VideoFrontEndConfig()


def _match_tracks_to_detections(
    trajectories: tuple[TrackTrajectory, ...], detections, t_s: float
) -> dict[int, object]:
    """Pair each track updated at `t_s` with the detection nearest its last
    (Kalman-filtered) position. Returns {track_id: detection}.

    [A] A track's history holds filtered positions, not raw centroids, so the
    pairing is nearest-centroid within the detection's half diagonal + 10 px.
    """
    out: dict[int, object] = {}
    used: set[int] = set()
    for traj in trajectories:
        if not traj.timestamps_s or abs(traj.timestamps_s[-1] - t_s) > 1e-6:
            continue
        tx, ty = traj.positions_px[-1]
        best, best_d = None, float("inf")
        for i, det in enumerate(detections):
            if i in used:
                continue
            cx, cy = det.centroid_xy_px
            d = math.hypot(cx - tx, cy - ty)
            _x, _y, w, h = det.bbox_xywh_px
            if d <= 0.5 * math.hypot(w, h) + 10.0 and d < best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            out[traj.track_id] = detections[best]
    return out


def _median_tte(assessment) -> float | None:
    """Time-to-event closest to the median quantile, or None if not given."""
    levels, values = assessment.tte_quantile_levels, assessment.tte_quantiles_s
    if not levels or not values:
        return None
    i = min(range(len(levels)), key=lambda k: abs(levels[k] - 0.5))
    v = float(values[i])
    return v if math.isfinite(v) else None


def _primary_track(trajectories: tuple[TrackTrajectory, ...]) -> TrackTrajectory | None:
    """[A] The object handed to the radar chain: the confirmed/coasting track
    with the most observations (ties: lowest id). Single-target radar scene."""
    if not trajectories:
        return None
    return max(trajectories, key=lambda t: (len(t.timestamps_s), -t.track_id))


RANGE_OK = "range estimated from the tracked class's assumed size [A]"
RANGE_UNKNOWN = (
    "range unknown: the object's class is not reliable, so no range is invented; "
    "the alert comes from the image-plane protected zone"
)


class FusedSession:
    _range_status: str = RANGE_OK

    def __init__(
        self,
        video_path: str | Path,
        zone_display_px: ZonePolygon | None = None,
        *,
        seed: int = 0,
        max_fps: float = 15.0,
        max_width_px: int = DEFAULT_MAX_WIDTH_PX,
        realtime: bool = True,
        record_mp4_path: str | Path | None = None,
        classifier_weights: str | Path | None = DEFAULT_CLASSIFIER_WEIGHTS,
    ) -> None:
        self._video_path = str(video_path)
        weights = Path(classifier_weights) if classifier_weights else None
        self._front_end_config = _front_end_config(weights)
        # Probe the real classifier state (torch importable, weights readable)
        # instead of trusting the weights file's existence: a missing torch
        # would otherwise leave every box unclassified while the UI says
        # "loaded".
        probe = VisualClassifier(self._front_end_config.classifier)
        self._classifier_loaded = probe.available
        self._classifier_reason = probe.unavailable_reason
        self._classifier_meta = probe.checkpoint_meta
        del probe
        app_probe = AppearanceDetector(self._front_end_config.appearance)
        self._appearance_loaded = app_probe.available
        self._appearance_reason = app_probe.unavailable_reason
        del app_probe
        self._zone_display = zone_display_px or ZonePolygon()
        self._rng = np.random.default_rng(seed)
        self._max_fps = max_fps
        self._max_width_px = max_width_px
        self._realtime = realtime
        self._record_path = Path(record_mp4_path) if record_mp4_path else None
        self._writer: cv2.VideoWriter | None = None
        self._stop_requested = False
        self._latest_stages: DetectionStages | None = None
        self._latest_trajectories: tuple[TrackTrajectory, ...] = ()
        self._last_box: dict[int, tuple[list[float], str]] = {}

        with VideoSource(self._video_path) as probe:
            # The front end works at the processing resolution (frames wider
            # than processing_max_width_px are downscaled first, ADR-007), so
            # every "original" coordinate below means processing coordinates.
            self._original_wh = processing_size(
                *probe.info.resolution_wh, self._front_end_config.processing_max_width_px
            )
            self._fps = probe.info.fps
        self._display_wh = compute_display_size(*self._original_wh, max_width_px)
        scale = self._display_wh[0] / self._original_wh[0]
        self._scale_display_to_original = 1.0 / scale
        self._scale_original_to_display = scale
        # Scale zone from display coords to original video coords
        self._zone_original = ZonePolygon(
            points_xy_px=tuple(
                (x * self._scale_display_to_original, y * self._scale_display_to_original)
                for x, y in self._zone_display.points_xy_px
            )
        )

    @property
    def info(self) -> dict[str, object]:
        return {
            "original_resolution_wh": self._original_wh,
            "display_resolution_wh": self._display_wh,
            "fps": self._fps,
        }

    def request_stop(self) -> None:
        self._stop_requested = True

    def _classifier_loaded_label(self) -> str:
        """Name the model that is actually running, from its own checkpoint.

        Never a hard-coded experiment or dataset name: a static string drifted
        out of date once already (it kept naming E-visual-v1 after v2 shipped),
        which put the wrong model and the wrong training data on screen.
        Dataset provenance lives in the experiment's report, not here.
        """
        meta = self._classifier_meta
        exp = meta.get("experiment_id")
        if exp is None:
            return "trained MobileNetV2 loaded (checkpoint carries no experiment id)"
        config_hash = meta.get("config_hash")
        suffix = f", config {config_hash[:12]}" if config_hash else ""
        return f"trained MobileNetV2 loaded ({exp}{suffix})"

    def _confirmation_gate_label(self) -> str:
        """Say truthfully whether the ADR-009 confirmation gate is active.

        It follows the pipeline's own rule: configured on AND the appearance
        detector actually loaded. Never claims the gate when it is off.
        """
        if not self._front_end_config.require_appearance_confirmation:
            return "OFF (default, ADR-009): motion-only tracks are shown"
        if not self._appearance_loaded:
            return (
                f"OFF (appearance detector unavailable: {self._appearance_reason}): "
                "motion-only tracks are shown"
            )
        return (
            "ON: a motion box is shown only after the appearance detector "
            "confirms it (ADR-009); small objects COCO misses are not tracked"
        )

    def _source_labels(self, radar_chain: RadarChain) -> dict[str, str]:
        return {
            "mode": MODE_LABEL,
            "video_detector": (
                "real video front end (T-5-00 pipeline: ego-motion + MOG2/Otsu/morphology/CCL "
                "+ visual classifier + pixel tracker)"
            ),
            "classifier": (
                self._classifier_loaded_label()
                if self._classifier_loaded
                else f"not loaded ({self._classifier_reason}): detections stay unclassified"
            ),
            "appearance_detector": (
                "COCO-pretrained Faster R-CNN (MobileNetV3) loaded: finds airplanes/birds "
                "the camera follows, beside the motion chain (ADR-007)"
                if self._appearance_loaded
                else f"not loaded ({self._appearance_reason}): motion chain only"
            ),
            "confirmation_gate": self._confirmation_gate_label(),
            "range_estimate": self._range_status,
            "radar_chain_status": radar_chain.status_label(),
            "radar_sim_assumptions": format_assumptions_label(),
            "image_plane_fallback": (
                "image-plane alert is shown only when the radar-derived "
                "chain has no active alert (ADR-005 Section 1/2)"
            ),
        }

    def _on_stage(self, _frame_idx: int, stages: DetectionStages) -> None:
        self._latest_stages = stages

    def _on_track(self, _frame_idx: int, trajectories: tuple[TrackTrajectory, ...]) -> None:
        self._latest_trajectories = trajectories

    def _scale_detection(self, det):
        x, y, w, h = det.bbox_xywh_px
        s = self._scale_original_to_display
        cx, cy = det.centroid_xy_px
        from contracts.video import VideoDetection

        kwargs = dict(
            frame_idx=det.frame_idx,
            t_s=det.t_s,
            bbox_xywh_px=(x * s, y * s, w * s, h * s),
            centroid_xy_px=(cx * s, cy * s),
            area_px=det.area_px * s * s,
            confidence=det.confidence,
            method_id=det.method_id,
            visual_class=getattr(det, "visual_class", None),
            visual_class_confidence=getattr(det, "visual_class_confidence", None),
        )
        return VideoDetection(**kwargs)

    def _open_writer(self, size_wh: tuple[int, int]) -> None:
        if self._record_path is None:
            return
        self._record_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = min(self._max_fps, self._fps)
        self._writer = cv2.VideoWriter(str(self._record_path), fourcc, fps, size_wh)
        if not self._writer.isOpened():
            self._writer = None
            raise VideoSourceError(f"could not open MP4 writer at {self._record_path}")

    def _radar_panel_bgr(self, radar: RadarChainResult, height_px: int) -> np.ndarray:
        image = np.asarray(radar.frame.image, dtype=np.float64)
        vmin, vmax = float(image.min()), float(image.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        norm = np.clip((image - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
        width_px = max(1, round(height_px * colored.shape[1] / colored.shape[0]))
        return cv2.resize(colored, (width_px, height_px), interpolation=cv2.INTER_NEAREST)

    def _draw_video_panel_bgr(
        self, image_rgb: np.ndarray, detections, alerts: tuple[AlertView, ...]
    ) -> np.ndarray:
        canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).copy()
        if self._zone_display.points_xy_px:
            pts = np.array(self._zone_display.points_xy_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 255), thickness=2)
        for det in detections:
            x, y, w, h = det.bbox_xywh_px
            cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            cx, cy = det.centroid_xy_px
            cv2.circle(canvas, (int(cx), int(cy)), 3, (0, 255, 0), -1)
        if alerts:
            cv2.putText(
                canvas,
                f"ALERT: {alerts[0].alert.level.upper()}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        return canvas

    def _video_tracks_payload(
        self, matched: dict[int, object], primary_id: int | None
    ) -> list[dict[str, object]]:
        """Tracked objects for the UI, in display coordinates (side channel,
        not a contract: VideoDetection carries no track id by design)."""
        s = self._scale_original_to_display
        out: list[dict[str, object]] = []
        for traj in self._latest_trajectories:
            det = matched.get(traj.track_id)
            if det is not None:
                source = "appearance" if is_appearance_detection(det) else "motion"
                x, y, w, h = det.bbox_xywh_px
                self._last_box[traj.track_id] = ([x * s, y * s, w * s, h * s], source)
            # [A] A live track keeps its last box on frames without a matching
            # detection (the appearance detector runs every Nth frame only),
            # so boxes do not flicker.
            bbox, source = self._last_box.get(traj.track_id, (None, None))
            out.append(
                {
                    "track_id": traj.track_id,
                    "status": traj.status,
                    "visual_class": traj.visual_class,
                    "visual_class_confidence": traj.visual_class_confidence,
                    "bbox_xywh_px": bbox,
                    "detector": source,
                    "trail_xy_px": [
                        [px * s, py * s] for px, py in traj.positions_px[-TRAIL_POINTS:]
                    ],
                    "n_observations": len(traj.timestamps_s),
                    "is_primary": traj.track_id == primary_id,
                }
            )
        live = {t.track_id for t in self._latest_trajectories}
        self._last_box = {k: v for k, v in self._last_box.items() if k in live}
        return out

    @staticmethod
    def _risk_payload(radar: RadarChainResult) -> list[dict[str, object]]:
        """Why an alarm is (not) raised: per radar track, P(enters the zone
        within each horizon) from the risk engine (side channel)."""
        out: list[dict[str, object]] = []
        for hz in radar.hazards:
            out.append(
                {
                    "track_id": hz.track_ids[0],
                    "horizons_s": list(hz.horizons_s),
                    "p_event": list(hz.p_event),
                    "alert_level": hz.alert_level,
                    "tte_s": _median_tte(hz),
                }
            )
        return out

    def _stage_payload(
        self,
        radar: RadarChainResult,
        video_tracks: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        """Side channel for the stage switcher (ADR-005 Section 4)."""
        stage = self._latest_stages
        w = self._max_width_px

        def vid(name: str):
            # Stage images are shown at display width: encoding them at full
            # processing resolution cost ~35% of the session time.
            return encode_stage_image(getattr(stage, name) if stage else None, max_width_px=w)

        return {
            "video_tracks": video_tracks or [],
            "classifier": {
                "available": self._classifier_loaded,
                "reason": self._classifier_reason,
            },
            "appearance": {
                "available": self._appearance_loaded,
                "reason": self._appearance_reason,
            },
            "risk": self._risk_payload(radar),
            "video": {
                "gray": vid("gray"),
                "fg_mask": vid("fg_mask"),
                "difference": vid("difference"),
                "otsu": vid("otsu_binary"),
                "opened": vid("opened"),
                "closed": vid("closed"),
                "labels": vid("labels"),
                "status": (
                    f"ego_motion: {'ok' if stage.ego_motion_ok else stage.ego_motion_reason}; "
                    f"Otsu threshold: {stage.otsu_threshold:.0f}"
                    if stage else "unavailable (no frame processed yet)"
                ),
            },
            "radar": {
                "raw": encode_stage_image(radar.stages.linear_power),
                "cfar_mask": encode_stage_image(radar.stages.cfar_mask),
                "opened": encode_stage_image(radar.stages.opened_mask),
                "closed": encode_stage_image(radar.stages.closed_mask),
                "labelled": encode_stage_image(radar.stages.labeled),
                "status": f"CFAR chain: {radar.stages.num_components} components detected",
            },
        }

    def run(self) -> Iterator[tuple[StreamMessage, dict[str, object]]]:
        source_id = Path(self._video_path).name
        display_fps = min(self._max_fps, self._fps)
        target_period_s = 1.0 / display_fps if display_fps > 0 else 0.0
        next_emit_t = 0.0
        wall_start = time.monotonic()
        scan_id = 0

        # Build radar chain with original video resolution
        radar_chain = RadarChain(
            resolution_wh=self._original_wh,
            zone=self._zone_original,
            rng=self._rng,
        )

        try:
            front_end_iter = run_chain1(
                self._video_path,
                self._zone_original.to_point_list(),
                source_id=source_id,
                config=self._front_end_config,
                stage_sink=self._on_stage,
                track_sink=self._on_track,
                # [A] Skip source frames that cannot be shown, but at most
                # every 2nd: with larger gaps MOG2 sees cloud drift as motion
                # (178999 clip, stride 4: 22 false "drone" boxes on cloud
                # edges; stride 2: none).
                frame_stride=min(
                    MAX_FRAME_STRIDE, max(1, int(self._fps // max(self._max_fps, 1e-6)))
                ),
            )
            for video_frame, detections, ip_hazards, image_plane_alerts in front_end_iter:
                if self._stop_requested:
                    break
                if target_period_s > 0 and video_frame.t_s < next_emit_t - 1e-9:
                    continue
                next_emit_t += target_period_s

                display_image = resize_for_wire(video_frame.image, self._max_width_px)
                dh, dw = display_image.shape[:2]
                display_frame = video_frame.model_copy(
                    update={"image": display_image, "resolution_wh": (dw, dh)}
                )
                display_detections = tuple(self._scale_detection(d) for d in detections)

                # Pair tracked objects with this frame's detections; the radar
                # scene follows only the primary (longest-tracked) object.
                matched = _match_tracks_to_detections(
                    self._latest_trajectories, detections, video_frame.t_s
                )
                primary = _primary_track(self._latest_trajectories)
                radar_dets: tuple = ()
                best_vc = None
                best_vc_conf = None
                if primary is not None:
                    best_vc = primary.visual_class
                    best_vc_conf = primary.visual_class_confidence
                    if primary.track_id in matched:
                        radar_dets = (matched[primary.track_id],)
                # Range comes from the class's assumed size, so an unreliable class means
                # the range would be invented (class None fell back to 0.5 m and collapsed
                # to 0-46 m on a real drone clip). Feed the radar chain nothing instead,
                # say so on screen, and let the image-plane zone raise the alert.
                self._range_status = RANGE_OK
                if primary is not None and best_vc is None:
                    radar_dets = ()
                    self._range_status = RANGE_UNKNOWN

                # Run radar chain
                radar = radar_chain.tick(
                    detections=radar_dets,
                    visual_class=best_vc,
                    visual_class_confidence=best_vc_conf,
                    t_s=video_frame.t_s,
                    scan_id=scan_id,
                )
                scan_id += 1

                # Build alert views: prefer radar chain, fallback to image-plane.
                # Time to event comes from the matching assessment (median TTE).
                radar_tte = {hz.track_ids[0]: _median_tte(hz) for hz in radar.hazards}
                alert_views = tuple(
                    AlertView(alert=a, time_to_event_s=radar_tte.get(a.track_ids[0]))
                    for a in radar.alerts
                )
                if not alert_views:
                    ip_tte = {hz.track_ids[0]: _median_tte(hz) for hz in ip_hazards}
                    alert_views = tuple(
                        AlertView(alert=a, time_to_event_s=ip_tte.get(a.track_ids[0]))
                        for a in image_plane_alerts
                    )

                # MP4 recording
                if self._record_path is not None:
                    video_panel = self._draw_video_panel_bgr(
                        display_image, display_detections, alert_views
                    )
                    radar_panel = self._radar_panel_bgr(radar, video_panel.shape[0])
                    composite = np.hstack([video_panel, radar_panel])
                    if self._writer is None:
                        self._open_writer((composite.shape[1], composite.shape[0]))
                    if self._writer is not None:
                        self._writer.write(composite)

                message = StreamMessage(
                    t_s=video_frame.t_s,
                    mode="video",
                    frame=radar.frame,
                    plots=radar.plots,
                    tracks=radar.tracks,
                    forecasts=radar.forecasts,
                    alerts=alert_views,
                    video_frame=display_frame,
                    video_detections=display_detections,
                    source_labels=self._source_labels(radar_chain),
                )
                video_tracks = self._video_tracks_payload(
                    matched, primary.track_id if primary is not None else None
                )
                yield message, self._stage_payload(radar, video_tracks)

                if self._realtime:
                    target = wall_start + video_frame.t_s
                    sleep_s = target - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
        except VideoFrontEndError as exc:
            logger.error("video front end error: %s", exc)
            raise
        finally:
            self.close()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
