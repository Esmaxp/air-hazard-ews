"""Hazard-event geometry on truth states (docs/knowledge/scenario-sim.md).

Shared by every scenario family this package builds, including the video
adapter in `video_adapter.py`: "Event labels (H1, H2) come from geometry on
truth states", computed here, never guessed or hard-coded per scenario.

Only H1 (protected-volume intrusion) is implemented so far -- it is the only
label the video adapter can produce from a single tracked entity. H2 (loss of
well-clear between two entities) needs a second entity (typically a manned
aircraft) and a configured separation standard; it belongs to the multi-entity
scenario families (S5) and is left for that task, not duplicated here with a
different entity set.

This module imports `contracts.truth`, so it may only live under
`src/airews/scenario/` (ADR-004, `TRUTH_ALLOWED`).
"""

from __future__ import annotations

from contracts.scenario import ProtectedVolume
from contracts.truth import EntityTruth


def _point_in_polygon_en(
    east: float, north: float, polygon_en_m: tuple[tuple[float, float], ...]
) -> bool:
    """Standard even-odd ray-casting point-in-polygon test, in (east, north)."""
    inside = False
    n = len(polygon_en_m)
    x1, y1 = polygon_en_m[-1]
    for i in range(n):
        x2, y2 = polygon_en_m[i]
        if (y1 > north) != (y2 > north):
            x_at_north = x1 + (north - y1) * (x2 - x1) / (y2 - y1)
            if east < x_at_north:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def point_in_volume(east_m: float, north_m: float, up_m: float, volume: ProtectedVolume) -> bool:
    """True iff the ENU point (east, north, up) lies inside `volume`.

    [A] Volumes are vertical extrusions (ContractModel.ProtectedVolume
    docstring): the z-bound check is independent of the horizontal shape.
    """
    if not (volume.z_min_m <= up_m <= volume.z_max_m):
        return False
    if volume.kind == "cylinder":
        center_east, center_north = volume.center_en_m
        dx, dy = east_m - center_east, north_m - center_north
        return dx * dx + dy * dy <= volume.radius_m * volume.radius_m
    return _point_in_polygon_en(east_m, north_m, volume.polygon_en_m)


def first_intrusion_time_s(entity: EntityTruth, volume: ProtectedVolume) -> float | None:
    """H1 label: first `t_s` at which `entity`'s truth position lies inside `volume`.

    Returns `None` if the entity never enters `volume` over its sampled truth
    time grid.

    [A] Evaluated only at the entity's own sampled time grid (no sub-step
    interpolation between samples); this is why the exam case in
    `docs/knowledge/scenario-sim.md` ("a hand-built intrusion gives `t_event`
    within one time step of the analytic value") allows up to one time step of
    slack rather than requiring an exact match. Callers needing sub-step
    precision should sample `entity.t_s` more finely upstream, not interpolate
    here.
    """
    states = entity.states_enu
    for i in range(states.shape[0]):
        east_m, north_m, up_m = float(states[i, 0]), float(states[i, 1]), float(states[i, 2])
        if point_in_volume(east_m, north_m, up_m, volume):
            return float(entity.t_s[i])
    return None
