"""Shared data contracts v0.2: the only shared interface between modules.

Changes need an ADR and a version bump (CLAUDE.md rule 1).

The truth namespace `contracts.truth` (Scenario, EntityTruth, HazardEvent) is
deliberately NOT re-exported here; import it explicitly, and only from the
packages allowed by ADR-004.
"""

from contracts._base import CONTRACTS_VERSION
from contracts.radar import Plot, RadarFrame, Track
from contracts.risk import Alert, ForecastResult, HazardAssessment
from contracts.scenario import ProtectedVolume, ScenarioSpec
from contracts.signal import RawSegment, SpectrogramSample
from contracts.stream import AlertView, SpectrogramPanel, StreamMessage, TruthOverlay
from contracts.video import VideoDetection, VideoFrame

__all__ = [
    "CONTRACTS_VERSION",
    "Alert",
    "AlertView",
    "ForecastResult",
    "HazardAssessment",
    "Plot",
    "ProtectedVolume",
    "RadarFrame",
    "RawSegment",
    "ScenarioSpec",
    "SpectrogramPanel",
    "SpectrogramSample",
    "StreamMessage",
    "Track",
    "TruthOverlay",
    "VideoDetection",
    "VideoFrame",
]
