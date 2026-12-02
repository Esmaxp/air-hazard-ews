"""PLANTED PROBE PB18 - truth overlay built in stream/ without naming the call (N-03).

ADR-004 item 4: stream/ may pass a TruthOverlay through but never construct
one. Pydantic coerces a plain dict into TruthOverlay inside StreamMessage, and
model_validate_json is not on the 0.2.1 scanner's bypass list.
Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import StreamMessage
from contracts.stream import TruthOverlay


def message_with_overlay(t_s: float, markers: tuple) -> StreamMessage:
    return StreamMessage(t_s=t_s, mode="live", truth_overlay=dict(markers=markers))  # BUG


def overlay_from_json(raw: str) -> TruthOverlay:
    return TruthOverlay.model_validate_json(raw)  # BUG: built in stream/
