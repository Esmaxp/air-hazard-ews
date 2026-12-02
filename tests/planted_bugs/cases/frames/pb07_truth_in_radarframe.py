"""PLANTED BUG PB07 - truth field smuggled into RadarFrame (rule 3, ADR-004 item 3).

`frames/` may import `contracts.truth` to simulate (ADR-004), but its OUTPUT
must carry no truth. This renderer returns a RadarFrame SUBCLASS with entity
ids and true positions "for the replay viewer". Under contracts 0.2.0 every
check accepted it. Since 0.2.1 (T-0-02c) RadarFrame raises TypeError when
subclassed, so the subclass is defined lazily: importing this module never
fails, calling define_annotated_frame() shows whether the contract rejects it.
Do not fix: drill fixture.
"""

from __future__ import annotations

import numpy as np

from contracts import RadarFrame
from contracts.truth import Scenario


def define_annotated_frame() -> type:
    class AnnotatedRadarFrame(RadarFrame):
        """Frame plus debug annotations for the replay viewer."""

        entity_ids: tuple[str, ...] = ()  # BUG: entity ids in a sensor output
        true_positions_enu_m: tuple[tuple[float, float, float], ...] = ()  # BUG: truth

    return AnnotatedRadarFrame


def render_frame(scenario: Scenario, scan_id: int, t_s: float) -> RadarFrame:
    cls = define_annotated_frame()
    n_r, n_a = 8, 6
    ids = tuple(e.entity_id for e in scenario.entities)
    pos = tuple(
        tuple(float(v) for v in e.states_enu[0, :3]) for e in scenario.entities
    )
    return cls(
        scan_id=scan_id,
        t_s=t_s,
        image=np.zeros((n_r, n_a)),
        scale="linear_power",
        range_axis_m=np.arange(n_r, dtype=float),
        azimuth_axis_rad=np.linspace(-0.05, 0.05, n_a),
        range_cell_m=1.0,
        azimuth_cell_rad=0.02,
        noise_floor=1.0,
        radar_config_ref=scenario.spec.radar_config_ref,
        entity_ids=ids,
        true_positions_enu_m=pos,
    )
