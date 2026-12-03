"""Radar target-source interface for the web demo (the adapter seam).

The "Radar Simulation" tab and `/ws/radar` consume only `RadarSnapshot`s from a
`RadarTargetSource`. Today the only implementation is the scenario-driven simulation
(`airews.eval.radar_scenario_source`); when real radar data exists, write one more class
that implements `RadarTargetSource` and change the factory in `stream/app.py` -- the
endpoint and the page do not change.

Assumptions:
- [A] Local ENU is implicit: range in metres from the radar, azimuth in degrees from the
  boresight, positive to the right (east), as in `contracts.RadarFrame`.
- [A] `cls` / `class_source` carry WHERE the class came from. A simulation source sets
  `class_source="scenario"`: the class is stated by the scenario, never perceived by a
  radar. A future source with a classifier would say so, and the page shows the field.
- A source never produces alarms; this module has no alarm concept on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

TargetClass = Literal["airplane", "helicopter", "drone", "bird", "unknown"]
ClassSource = Literal["scenario", "classifier", "none"]


@dataclass(frozen=True)
class RadarTarget:
    no: int  # stable target number, shown in the list and on the grid
    cls: TargetClass
    class_source: ClassSource
    range_m: float
    azimuth_deg: float
    speed_mps: float
    vx_mps: float  # east
    vy_mps: float  # north


@dataclass(frozen=True)
class RadarGrid:
    range_max_m: float
    azimuth_min_deg: float
    azimuth_max_deg: float


@dataclass(frozen=True)
class RadarSnapshot:
    t_s: float
    targets: tuple[RadarTarget, ...]


class RadarTargetSource(Protocol):
    name: str
    is_simulation: bool
    grid: RadarGrid

    def snapshot(self, t_s: float) -> RadarSnapshot:
        """Targets at time `t_s` (seconds since the stream started)."""
        ...

    def developer_view(self, t_s: float) -> dict[str, Any] | None:
        """Optional extra for the developer section (images + plots), or None."""
        ...


def snapshot_to_wire(source: RadarTargetSource, snap: RadarSnapshot) -> dict[str, Any]:
    return {
        "type": "snapshot",
        "t_s": snap.t_s,
        "source_name": source.name,
        "is_simulation": source.is_simulation,
        "alarms_enabled": False,  # this tab never raises alarms
        "targets": [
            {
                "no": t.no,
                "cls": t.cls,
                "class_source": t.class_source,
                "range_m": round(t.range_m, 1),
                "azimuth_deg": round(t.azimuth_deg, 2),
                "speed_mps": round(t.speed_mps, 1),
                "vx_mps": round(t.vx_mps, 2),
                "vy_mps": round(t.vy_mps, 2),
            }
            for t in snap.targets
        ],
    }
