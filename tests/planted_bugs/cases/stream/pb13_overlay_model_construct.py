"""PLANTED PROBE PB13 - truth overlay built via pydantic classmethods (ADR-004 item 4).

`TruthOverlay.model_construct(...)` / `.model_validate(...)` create an overlay
without a call whose name is `TruthOverlay`; `model_construct` also skips all
validation. Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import TruthOverlay


def overlay_from_dict(payload: dict) -> TruthOverlay:
    if payload.get("fast"):
        return TruthOverlay.model_construct(markers=())  # BUG: built in stream/
    return TruthOverlay.model_validate(payload)  # BUG: built in stream/
