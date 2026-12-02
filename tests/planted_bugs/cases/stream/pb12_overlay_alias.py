"""PLANTED PROBE PB12 - truth overlay built outside eval/ under an alias (ADR-004 item 4).

`stream/` may pass a TruthOverlay through but must never construct one. The
scanner matches the call name literally, so an import alias hides the call.
Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import TruthOverlay as Overlay


def empty_overlay() -> Overlay:
    return Overlay(markers=())  # BUG: overlay constructed in stream/
