"""Tests for `airews.stream.chain2_radar` -- the real radar-derived chain."""

from __future__ import annotations

import math

import numpy as np

from airews.stream.chain2_radar import (
    CAMERA_FOV_RAD,
    RadarChain,
    RadarChainResult,
    format_assumptions_label,
)
from airews.stream.zone import ZonePolygon
from contracts.video import VideoDetection


def _make_detection(frame_idx: int, t_s: float, cx: float = 40.0, cy: float = 30.0) -> VideoDetection:
    return VideoDetection(
        frame_idx=frame_idx,
        t_s=t_s,
        bbox_xywh_px=(cx - 5, cy - 5, 10, 10),
        centroid_xy_px=(cx, cy),
        area_px=100.0,
        confidence=0.8,
        method_id="test",
        visual_class="drone",
        visual_class_confidence=0.9,
    )


def test_radar_chain_produces_frame_and_plots():
    rng = np.random.default_rng(42)
    chain = RadarChain(resolution_wh=(80, 60), zone=ZonePolygon(), rng=rng)
    det = _make_detection(0, 0.0)
    result = chain.tick(
        detections=(det,),
        visual_class="drone",
        visual_class_confidence=0.9,
        t_s=0.0,
        scan_id=0,
    )
    assert isinstance(result, RadarChainResult)
    assert result.frame is not None
    assert result.stages is not None
    assert isinstance(result.plots, tuple)
    assert isinstance(result.tracks, tuple)


def test_radar_chain_noise_only_when_no_detections():
    rng = np.random.default_rng(42)
    chain = RadarChain(resolution_wh=(80, 60), zone=ZonePolygon(), rng=rng)
    result = chain.tick(
        detections=(),
        visual_class=None,
        visual_class_confidence=None,
        t_s=0.0,
        scan_id=0,
    )
    assert result.frame is not None


def test_radar_chain_multiple_ticks():
    rng = np.random.default_rng(42)
    chain = RadarChain(resolution_wh=(80, 60), zone=ZonePolygon(), rng=rng)
    for i in range(5):
        t_s = i * 0.1
        det = _make_detection(i, t_s)
        result = chain.tick(
            detections=(det,),
            visual_class="drone",
            visual_class_confidence=0.9,
            t_s=t_s,
            scan_id=i,
        )
        assert result.frame is not None
        assert result.stages is not None


def test_radar_chain_with_zone():
    rng = np.random.default_rng(42)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    chain = RadarChain(resolution_wh=(80, 60), zone=zone, rng=rng)
    assert chain.has_volume
    for i in range(3):
        t_s = i * 0.1
        det = _make_detection(i, t_s)
        result = chain.tick(
            detections=(det,),
            visual_class="drone",
            visual_class_confidence=0.9,
            t_s=t_s,
            scan_id=i,
        )
        assert result.frame is not None


def test_format_assumptions_label():
    label = format_assumptions_label()
    assert "pinhole camera" in label
    assert "FOV=" in label
    assert "drone" in label


def test_status_label():
    rng = np.random.default_rng(42)
    chain = RadarChain(resolution_wh=(80, 60), zone=ZonePolygon(), rng=rng)
    label = chain.status_label()
    assert "real" in label
