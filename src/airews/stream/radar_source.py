"""Radar target-source interface for the web demo (the adapter seam).

The "Radar Simulation" tab and `/ws/radar` consume only `RadarSnapshot`s from a
`RadarTargetSource`. Two implementations exist, both under `eval/` because both own
scenario truth (CLAUDE.md rule 3):

- `airews.eval.radar_live_source.LiveRadarSource` (the demo default): the full Track P
  chain runs live, so the target list comes from the TRACKER and the tab raises alarms
  at a frozen, measured operating point.
- `airews.eval.radar_scenario_source.ScenarioRadarSource` (kept as the fallback): five
  scripted targets whose class is stated by the scenario file; it raises nothing.

When real radar data exists, write one more class that implements `RadarTargetSource`
and change the factory in `stream/app.py` -- the endpoint and the page do not change.

Assumptions:
- [A] Local ENU is implicit: range in metres from the radar, azimuth in degrees from the
  boresight, positive to the right (east), as in `contracts.RadarFrame`.
- [A] `cls` / `class_source` carry WHERE the class came from. `class_source="scenario"`
  means the class is stated by the scenario and was never perceived by a radar;
  `"none"` means nothing in the chain has a class opinion at all (Track P is
  class-agnostic until Gate G2); `"classifier"` is reserved for the micro-Doppler arm.
- [A] A source declares `alarms_enabled` itself. A source that raises alarms must also
  expose the `operating_point` it was frozen at, so the page can print the measured
  false-alert rate next to the alarm box (SC5: no number without an experiment id).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

# "manned" exists because the radar chain cannot tell a helicopter from an aeroplane: it
# measures range, azimuth, speed and SNR, and rotor micro-Doppler (the cue that separates the
# two) is Stage 2 and not built. The generator has one `manned_aircraft` class, so reporting
# "manned" states what was decided instead of guessing one of the two names.
TargetClass = Literal["airplane", "helicopter", "drone", "bird", "manned", "unknown"]
# "kinematic" = a classifier on tracker output only (E-radar-class-v1). It is kept separate
# from "classifier", which this file reserved for the micro-Doppler arm, so the page can never
# present a kinematic guess as a micro-Doppler measurement.
ClassSource = Literal["scenario", "classifier", "kinematic", "none"]
TrackStatus = Literal["tentative", "confirmed", "coasting"]
AlarmLevel = Literal["advisory", "caution", "warning"]
StreamMode = Literal["live", "replay"]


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
    status: TrackStatus = "confirmed"
    # Both None while nothing has a class opinion, and both printed on screen when something
    # does: a name without its confidence and without how much track it was computed from is
    # exactly the kind of number this project does not display.
    class_confidence: float | None = None
    class_n_obs: int | None = None


@dataclass(frozen=True)
class RadarAlarm:
    """One active alert tier for one target, as the risk engine reported it this scan."""

    level: AlarmLevel
    target_no: int
    range_m: float
    tte_s: float | None  # median time-to-event, None when the engine reported none
    p_event: float
    horizon_s: float
    cls: TargetClass
    class_source: ClassSource


@dataclass(frozen=True)
class RadarGrid:
    range_max_m: float
    azimuth_min_deg: float
    azimuth_max_deg: float


@dataclass(frozen=True)
class RadarZone:
    """The protected volume, for drawing only. Radius in metres, centre in ENU metres."""

    center_e_m: float
    center_n_m: float
    radius_m: float


@dataclass(frozen=True)
class RadarSnapshot:
    t_s: float
    targets: tuple[RadarTarget, ...]
    alarms: tuple[RadarAlarm, ...] = field(default_factory=tuple)
    scene_id: str | None = None  # which scenario is on screen right now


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


def source_descriptor(source: RadarTargetSource) -> dict[str, Any]:
    """The `started` payload for one source. Optional attributes default to "no".

    `alarms_enabled`, `zone`, `operating_point`, `scan_period_s` and `class_note` are
    read with `getattr` so an older source (or a future real-radar one) needs none of
    them and still works unchanged.
    """
    g = source.grid
    zone: RadarZone | None = getattr(source, "zone", None)
    op: dict[str, Any] | None = getattr(source, "operating_point", None)
    return {
        "source_name": source.name,
        "is_simulation": source.is_simulation,
        "alarms_enabled": bool(getattr(source, "alarms_enabled", False)),
        "scan_period_s": float(getattr(source, "scan_period_s", 0.0)) or None,
        "class_note": getattr(source, "class_note", None),
        # Which classifier named the targets, and what it measured. None means nothing did.
        "class_model": getattr(source, "class_model", None),
        "grid": {
            "range_max_m": g.range_max_m,
            "azimuth_min_deg": g.azimuth_min_deg,
            "azimuth_max_deg": g.azimuth_max_deg,
        },
        "zone": (
            None
            if zone is None
            else {
                "center_e_m": zone.center_e_m,
                "center_n_m": zone.center_n_m,
                "radius_m": zone.radius_m,
            }
        ),
        "operating_point": op,
    }


def snapshot_to_wire(
    source: RadarTargetSource, snap: RadarSnapshot, mode: StreamMode = "live"
) -> dict[str, Any]:
    return {
        "type": "snapshot",
        "mode": mode,
        "t_s": snap.t_s,
        "scene_id": snap.scene_id,
        "source_name": source.name,
        "is_simulation": source.is_simulation,
        "alarms_enabled": bool(getattr(source, "alarms_enabled", False)),
        "targets": [
            {
                "no": t.no,
                "cls": t.cls,
                "class_source": t.class_source,
                "class_confidence": (
                    None if t.class_confidence is None else round(t.class_confidence, 3)
                ),
                "class_n_obs": t.class_n_obs,
                "status": t.status,
                "range_m": round(t.range_m, 1),
                "azimuth_deg": round(t.azimuth_deg, 2),
                "speed_mps": round(t.speed_mps, 1),
                "vx_mps": round(t.vx_mps, 2),
                "vy_mps": round(t.vy_mps, 2),
            }
            for t in snap.targets
        ],
        "alarms": [
            {
                "level": a.level,
                "target_no": a.target_no,
                "range_m": round(a.range_m, 1),
                "tte_s": None if a.tte_s is None else round(a.tte_s, 1),
                "p_event": round(a.p_event, 4),
                "horizon_s": a.horizon_s,
                "cls": a.cls,
                "class_source": a.class_source,
            }
            for a in snap.alarms
        ],
    }
