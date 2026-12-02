"""PLANTED PROBE PB16 - mixin bypasses the 0.2.1 subclass guard (T-0-02c review N-01).

type.__new__ calls only the NEXT __init_subclass__ in the MRO. A mixin listed
before RadarFrame whose __init_subclass__ does not call super() therefore
skips RadarFrame's raising guard, and the truth-carrying subclass is accepted
wherever a RadarFrame is expected. Defined lazily so import never fails.
Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import RadarFrame


class QuietMixin:
    def __init_subclass__(cls, **kwargs: object) -> None:  # BUG: swallows the chain
        pass


def define_smuggler() -> type:
    class SmugglerFrame(QuietMixin, RadarFrame):
        entity_ids: tuple[str, ...] = ()  # BUG: entity ids in a sensor output

    return SmugglerFrame
