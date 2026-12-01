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
from airews.video.errors import VideoFrontEndError
from airews.video.stages import DetectionStages
from airews.video.trajectory import TrackTrajectory
from contracts.stream import AlertView, StreamMessage

logger = logging.getLogger("airews.stream.session")

# ADR-005 Section 4: exact wording.
MODE_LABEL = "trajectory from video, radar simulated"

DEFAULT_MAX_WIDTH_PX = 960


class FusedSession:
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
    ) -> None:
        self._video_path = str(video_path)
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

        with VideoSource(self._video_path) as probe:
            self._original_wh = probe.info.resolution_wh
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

    def _source_labels(self, radar_chain: RadarChain) -> dict[str, str]:
        return {
            "mode": MODE_LABEL,
            "video_detector": "real video front end (T-5-00 pipeline: ego-motion + MOG2/Otsu/morphology/CCL + visual classifier + pixel tracker)",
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

    def _stage_payload(self, radar: RadarChainResult) -> dict[str, object]:
        """Side channel for the stage switcher (ADR-005 Section 4)."""
        stage = self._latest_stages
        return {
            "video": {
                "gray": encode_stage_image(stage.gray if stage else None),
                "fg_mask": encode_stage_image(stage.fg_mask if stage else None),
                "otsu": encode_stage_image(stage.otsu_binary if stage else None),
                "opened": encode_stage_image(stage.opened if stage else None),
                "closed": encode_stage_image(stage.closed if stage else None),
                "labels": encode_stage_image(stage.labels if stage else None),
                "status": (
                    f"ego_motion: {'ok' if stage.ego_motion_ok else stage.ego_motion_reason}"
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
                stage_sink=self._on_stage,
                track_sink=self._on_track,
            )
            for video_frame, detections, _ip_hazards, image_plane_alerts in front_end_iter:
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

                # Get best visual class from latest trajectories
                best_vc = None
                best_vc_conf = None
                if self._latest_trajectories:
                    traj = self._latest_trajectories[0]
                    best_vc = traj.visual_class
                    best_vc_conf = traj.visual_class_confidence

                # Run radar chain
                radar = radar_chain.tick(
                    detections=detections,
                    visual_class=best_vc,
                    visual_class_confidence=best_vc_conf,
                    t_s=video_frame.t_s,
                    scan_id=scan_id,
                )
                scan_id += 1

                # Build alert views: prefer radar chain, fallback to image-plane
                alert_views = tuple(
                    AlertView(alert=a, time_to_event_s=None)
                    for a in radar.alerts
                )
                if not alert_views:
                    alert_views = tuple(
                        AlertView(alert=a, time_to_event_s=5.0)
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
                yield message, self._stage_payload(radar)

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
