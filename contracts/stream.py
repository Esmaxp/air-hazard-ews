"""Web demo contract: StreamMessage (stream server -> browser UI).

Assumptions:
- [A] The truth overlay is built only by `src/airews/eval/` (truth-overlay
  channel, ADR-001 Section 3). Other packages may pass it through but never
  construct it; tests/unit/test_truth_firewall.py checks this.
- [A] JSON encoding of arrays for the WebSocket is defined by demo-web at
  Step 1; this contract fixes the content, not the wire format.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from contracts._base import Array, ContractModel, EntityClass, ProjectClass
from contracts.radar import Plot, RadarFrame, Track
from contracts.risk import Alert, ForecastResult
from contracts.video import VideoDetection, VideoFrame


class AlertView(ContractModel):
    alert: Alert
    time_to_event_s: float | None = Field(default=None, ge=0)


class SpectrogramPanel(ContractModel):
    source: Literal["real_kth", "synthetic"]
    image: Array
    class_decision: ProjectClass | Literal["unknown"]
    confidence: float = Field(ge=0, le=1)
    source_label: str  # e.g. "spectrogram: real KTH recording, scene: synthetic"


class TruthMarker(ContractModel):
    entity_class: EntityClass
    position_enu_m: tuple[float, float, float]


class TruthOverlay(ContractModel):
    produced_by: Literal["eval"] = "eval"
    markers: tuple[TruthMarker, ...] = ()


class StreamMessage(ContractModel):
    t_s: float
    mode: Literal["live", "replay", "video"]
    frame: RadarFrame | None = None
    frame_ref: str | None = None
    plots: tuple[Plot, ...] = ()
    tracks: tuple[Track, ...] = ()
    forecasts: tuple[ForecastResult, ...] = ()
    alerts: tuple[AlertView, ...] = ()
    spectrogram: SpectrogramPanel | None = None
    video_frame: VideoFrame | None = None
    video_detections: tuple[VideoDetection, ...] = ()
    truth_overlay: TruthOverlay | None = None
    source_labels: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> StreamMessage:
        if self.frame is not None and self.frame_ref is not None:
            raise ValueError("give frame or frame_ref, not both")
        if self.mode != "video" and (self.video_frame is not None or self.video_detections):
            raise ValueError("video fields are only allowed in video mode")
        if self.mode == "video" and self.truth_overlay is not None:
            raise ValueError("video mode has no truth (ADR-003)")
        return self
