"""Qualitative check of the video -> radar chain on licensed clips (T-5-07).

This module is owned by eval-bench.  It runs the full pipeline:
video -> detection -> classification -> tracking -> video_adapter ->
RadarFrame -> CFAR+morphology+CCL -> Plot -> GNN+EKF -> CV forecaster ->
H1 risk engine -> tiered alerts.

For each clip it reports: number of frames processed, video detections,
radar plots, tracks formed, forecasts, alerts generated (by tier), any
errors encountered.  This is a qualitative/functional check, not a
quantitative accuracy benchmark (E1/SC7 statistics are deferred per
ADR-005 s6).

Assumptions:
- [A] Zone polygon covers the full frame (conservative, maximizes detection)
- [A] Max 100 frames per clip to keep runtime reasonable (configurable)
- [A] Uses the same camera/radar/forecast/risk configs as the web demo
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


@dataclass
class ClipResult:
    """Results of running the full pipeline on one video clip."""
    clip_path: str
    clip_name: str
    topic: str  # from video_set.md: passenger, small, drone, bird, cloud
    split: str  # dev or test
    seen_in_training: bool  # True for cloud clips 17, 18

    # Counts
    frames_processed: int = 0
    video_detections_total: int = 0
    video_detections_per_frame: list[int] = field(default_factory=list)
    radar_plots_total: int = 0
    radar_plots_per_frame: list[int] = field(default_factory=list)
    radar_tracks_total: int = 0
    radar_tracks_per_frame: list[int] = field(default_factory=list)
    forecasts_total: int = 0
    alerts_total: int = 0
    alert_tiers: dict[str, int] = field(default_factory=dict)
    visual_classes_seen: dict[str, int] = field(default_factory=dict)

    # Timing
    total_time_s: float = 0.0

    # Errors
    errors: list[str] = field(default_factory=list)
    success: bool = False


def run_pipeline_on_clip(
    clip_path: str | Path,
    *,
    topic: str = "unknown",
    split: str = "unknown",
    seen_in_training: bool = False,
    max_frames: int = 100,
    classifier_weights: str | Path | None = None,
) -> ClipResult:
    """Run the full video + radar pipeline on one clip.

    Uses the stream module's RadarChain and chain1_video directly.
    """
    clip_path = Path(clip_path)
    result = ClipResult(
        clip_path=str(clip_path),
        clip_name=clip_path.name,
        topic=topic,
        split=split,
        seen_in_training=seen_in_training,
    )

    if not clip_path.exists():
        result.errors.append(f"File not found: {clip_path}")
        return result

    try:
        import cv2
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            result.errors.append(f"Cannot open video: {clip_path}")
            return result
        # Only the frame size is needed here (for the full-frame zone below);
        # frame count and fps come from the front end's own `VideoFrame`s.
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    except Exception as e:
        result.errors.append(f"Cannot probe video: {e}")
        return result

    # Build a full-frame zone polygon
    margin = 10  # pixels inset from edges
    zone_points = [
        (float(margin), float(margin)),
        (float(w - margin), float(margin)),
        (float(w - margin), float(h - margin)),
        (float(margin), float(h - margin)),
    ]

    # Configure the video front end
    try:
        from airews.video.config import (
            ClassifierConfig,
            DetectorConfig,
            EgoMotionConfig,
            VideoFrontEndConfig,
        )
        from airews.video.config import TrackerConfig as VTrackerConfig

        vfe_config = VideoFrontEndConfig(
            ego_motion=EgoMotionConfig(),
            detector=DetectorConfig(),
            classifier=ClassifierConfig(
                weights_path=str(classifier_weights) if classifier_weights else None,
            ),
            tracker=VTrackerConfig(),
        )
    except Exception as e:
        result.errors.append(f"Config build error: {e}")
        # Fall back to defaults
        vfe_config = None

    # Set up the radar chain
    try:
        from airews.stream.chain2_radar import RadarChain
        from airews.stream.zone import ZonePolygon

        zone = ZonePolygon(points_xy_px=tuple(
            (float(x), float(y)) for x, y in zone_points
        ))
        rng = np.random.default_rng(42)
        radar_chain = RadarChain(
            resolution_wh=(w, h),
            zone=zone,
            rng=rng,
        )
    except Exception as e:
        result.errors.append(f"RadarChain init error: {e}")
        return result

    # Track trajectories for visual class extraction
    latest_trajectories = []

    def on_track(frame_idx, trajectories):
        nonlocal latest_trajectories
        latest_trajectories = list(trajectories)

    # Run chain 1 (video front end) and chain 2 (radar) together
    t0 = time.perf_counter()
    try:
        from airews.stream.chain1_video import run_chain1

        frame_count = 0
        for vf, dets, _hazards, _alerts in run_chain1(
            str(clip_path),
            zone_points,
            config=vfe_config,
            track_sink=on_track,
        ):
            if frame_count >= max_frames:
                break

            frame_count += 1
            n_dets = len(dets)
            result.video_detections_per_frame.append(n_dets)
            result.video_detections_total += n_dets

            # Collect visual classes from detections
            for det in dets:
                vc = getattr(det, "visual_class", None)
                if vc is not None:
                    result.visual_classes_seen[vc] = result.visual_classes_seen.get(vc, 0) + 1

            # Get best visual class from trajectories
            best_vc = None
            best_conf = None
            for traj in latest_trajectories:
                vc = getattr(traj, "visual_class", None)
                conf = getattr(traj, "visual_class_confidence", None)
                if vc and (best_conf is None or (conf or 0) > best_conf):
                    best_vc = vc
                    best_conf = conf

            # Use the actual VideoFrame timestamp so the radar chain's
            # scenario render time matches the observation times from the
            # detections.  Using frame_count/fps would drift and fall
            # outside the entity's time span, causing the renderer to
            # treat the entity as invisible.
            t_s = vf.t_s
            try:
                rr = radar_chain.tick(
                    detections=dets,
                    visual_class=best_vc,
                    visual_class_confidence=best_conf,
                    t_s=t_s,
                    scan_id=frame_count,
                )
                n_plots = len(rr.plots)
                n_tracks = len(rr.tracks)
                n_forecasts = len(rr.forecasts)
                n_alerts = len(rr.alerts)

                result.radar_plots_per_frame.append(n_plots)
                result.radar_plots_total += n_plots
                result.radar_tracks_per_frame.append(n_tracks)
                result.radar_tracks_total += n_tracks
                result.forecasts_total += n_forecasts
                result.alerts_total += n_alerts

                for alert in rr.alerts:
                    tier = getattr(alert, "tier", "unknown")
                    result.alert_tiers[tier] = result.alert_tiers.get(tier, 0) + 1

            except Exception as e:
                result.errors.append(f"Radar chain error at frame {frame_count}: {e}")
                result.radar_plots_per_frame.append(0)
                result.radar_tracks_per_frame.append(0)

        result.frames_processed = frame_count
        result.success = True

    except Exception as e:
        result.errors.append(f"Pipeline error: {e}")
        result.frames_processed = len(result.video_detections_per_frame)

    result.total_time_s = round(time.perf_counter() - t0, 2)
    return result


def format_clip_report(r: ClipResult) -> str:
    """Format one clip's results as human-readable text."""
    lines = []
    lines.append(f"--- {r.clip_name} ---")
    lines.append(f"  Topic: {r.topic} | Split: {r.split}")
    if r.seen_in_training:
        lines.append("  ** SEEN IN TRAINING (cloud clips 17/18) **")
    lines.append(f"  Frames processed: {r.frames_processed}")
    lines.append(f"  Total time: {r.total_time_s} s")
    lines.append(f"  Video detections: {r.video_detections_total}")
    if r.video_detections_per_frame:
        mean_det = sum(r.video_detections_per_frame) / len(r.video_detections_per_frame)
        max_det = max(r.video_detections_per_frame)
        lines.append(f"    mean/frame: {mean_det:.1f}, max/frame: {max_det}")
    if r.visual_classes_seen:
        lines.append(f"  Visual classes: {dict(r.visual_classes_seen)}")
    lines.append(f"  Radar plots: {r.radar_plots_total}")
    if r.radar_plots_per_frame:
        mean_p = sum(r.radar_plots_per_frame) / len(r.radar_plots_per_frame)
        lines.append(f"    mean/frame: {mean_p:.1f}")
    lines.append(f"  Radar tracks: {r.radar_tracks_total}")
    if r.radar_tracks_per_frame:
        mean_t = sum(r.radar_tracks_per_frame) / len(r.radar_tracks_per_frame)
        lines.append(f"    mean/frame: {mean_t:.1f}")
    lines.append(f"  Forecasts: {r.forecasts_total}")
    lines.append(f"  Alerts: {r.alerts_total}")
    if r.alert_tiers:
        lines.append(f"    Tiers: {dict(r.alert_tiers)}")
    lines.append(f"  Success: {r.success}")
    if r.errors:
        lines.append(f"  Errors ({len(r.errors)}):")
        for err in r.errors:
            lines.append(f"    - {err}")
    return "\n".join(lines)


def run_pipeline_check(
    video_dir: str | Path,
    *,
    classifier_weights: str | Path | None = None,
    max_frames: int = 100,
    output_path: str | Path | None = None,
    experiment_id: str = "E-video-pipeline-v1",
) -> dict[str, Any]:
    """Run the pipeline on all available licensed clips and report results."""

    video_dir = Path(video_dir)
    git_commit = _get_git_commit()

    # Map of clip files to their metadata from video_set.md
    # Format: filename -> (topic, split, seen_in_training, clip_no)
    clip_metadata = {
        "9623271-hd_1920_1080_30fps.mp4": ("passenger", "dev", False, 3),
        "178999-861022061.mp4": ("passenger", "test", False, 4),
        "11989125-uhd_3840_2160_24fps.mp4": ("small", "dev", False, 5),
        "8723067-uhd_3840_2160_25fps.mp4": ("small", "dev", False, 6),
        "854359-hd_1280_720_24fps.mp4": ("small", "test", False, 8),
        "4446375-uhd_3840_2160_25fps.mp4": ("drone", "dev", False, 10),
        "4078248-hd_1920_1080_30fps (1).mp4": ("drone", "test", False, 11),
        "4457089-hd_1920_1080_30fps.mp4": ("bird", "dev", False, 13),
        "8995529-hd_1920_1080_30fps.mp4": ("bird", "dev", False, 14),
        "9239761-uhd_3840_2160_25fps.mp4": ("bird", "test", False, 15),
        "6772135-uhd_3840_2160_30fps.mp4": ("cloud", "dev", True, 17),
        "9011099-hd_1080_1920_30fps.mp4": ("cloud", "dev", True, 18),
        "4562019-hd_1080_1920_30fps.mp4": ("cloud", "test", False, 19),
        "15322657-hd_1080_1920_30fps.mp4": ("cloud", "test", False, 20),
    }

    results: list[ClipResult] = []
    for fname in sorted(clip_metadata.keys()):
        fpath = video_dir / fname
        if not fpath.exists():
            logger.warning("Clip not found, skipping: %s", fpath)
            continue
        topic, split, seen, clip_no = clip_metadata[fname]
        logger.info("Processing clip %d: %s (topic=%s)", clip_no, fname, topic)
        r = run_pipeline_on_clip(
            fpath,
            topic=topic,
            split=split,
            seen_in_training=seen,
            max_frames=max_frames,
            classifier_weights=classifier_weights,
        )
        results.append(r)
        logger.info("  -> %d frames, %d dets, %d plots, %d tracks, %d alerts, success=%s",
                     r.frames_processed, r.video_detections_total,
                     r.radar_plots_total, r.radar_tracks_total,
                     r.alerts_total, r.success)

    # Assemble report
    report = {
        "experiment_id": experiment_id,
        "git_commit": git_commit,
        "max_frames": max_frames,
        "classifier_weights": str(classifier_weights) if classifier_weights else None,
        "n_clips_tested": len(results),
        "n_clips_success": sum(1 for r in results if r.success),
        "clips": [],
    }

    for r in results:
        report["clips"].append({
            "clip_name": r.clip_name,
            "topic": r.topic,
            "split": r.split,
            "seen_in_training": r.seen_in_training,
            "frames_processed": r.frames_processed,
            "video_detections_total": r.video_detections_total,
            "radar_plots_total": r.radar_plots_total,
            "radar_tracks_total": r.radar_tracks_total,
            "forecasts_total": r.forecasts_total,
            "alerts_total": r.alerts_total,
            "alert_tiers": r.alert_tiers,
            "visual_classes_seen": r.visual_classes_seen,
            "total_time_s": r.total_time_s,
            "success": r.success,
            "errors": r.errors,
        })

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def format_full_report(report: dict[str, Any], clip_results: list[ClipResult]) -> str:
    """Format the full pipeline check report."""
    lines = []
    lines.append("=" * 60)
    lines.append("VIDEO PIPELINE QUALITATIVE CHECK")
    lines.append("=" * 60)
    lines.append(f"Experiment ID:      {report['experiment_id']}")
    lines.append(f"Git commit:         {report['git_commit']}")
    lines.append(f"Max frames/clip:    {report['max_frames']}")
    lines.append(f"Classifier weights: {report.get('classifier_weights', 'None')}")
    lines.append(f"Clips tested:       {report['n_clips_tested']}")
    lines.append(f"Clips success:      {report['n_clips_success']}")
    lines.append("")

    for r in clip_results:
        lines.append(format_clip_report(r))
        lines.append("")

    # Summary table
    lines.append("=" * 60)
    lines.append("SUMMARY TABLE")
    lines.append("=" * 60)
    lines.append(
        f"{'Clip':<42} {'Frm':>4} {'VDet':>5} {'RPlt':>5} {'RTrk':>5} "
        f"{'Alrt':>5} {'OK':>3}"
    )
    lines.append("-" * 75)
    for r in clip_results:
        name = r.clip_name[:40]
        ok = "Y" if r.success else "N"
        lines.append(
            f"{name:<42} {r.frames_processed:4d} {r.video_detections_total:5d} "
            f"{r.radar_plots_total:5d} {r.radar_tracks_total:5d} "
            f"{r.alerts_total:5d} {ok:>3}"
        )
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Qualitative video pipeline check")
    parser.add_argument("--video-dir", required=True, help="Directory with video clips")
    parser.add_argument("--weights", default=None, help="Classifier weights path")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    report = run_pipeline_check(
        args.video_dir,
        classifier_weights=args.weights,
        max_frames=args.max_frames,
        output_path=args.output,
    )
    # Also print a human-readable summary
    for clip in report["clips"]:
        print(f"\n{clip['clip_name']}: {clip['frames_processed']} frames, "
              f"{clip['video_detections_total']} dets, {clip['radar_plots_total']} plots, "
              f"{clip['radar_tracks_total']} tracks, {clip['alerts_total']} alerts, "
              f"success={clip['success']}")
        if clip["errors"]:
            for e in clip["errors"]:
                print(f"  ERROR: {e}")
