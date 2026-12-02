"""PLANTED PROBE PB14 - entity identity encoded in Plot.plot_id (rule 3, ADR-004 item 3).

`sensor/` may read truth to simulate, but its outputs must carry no entity
ids. Here the shortcut sensor encodes the entity index in `plot_id`
(entity_index * 1_000_000 + scan_id), so the tracker can "associate" by id
arithmetic. Every field is a legal int; no import or field-name check can see
this. Do not fix: drill fixture.
"""

from __future__ import annotations

import math

from contracts import Plot
from contracts.truth import Scenario

ID_STRIDE = 1_000_000


def shortcut_plots(scenario: Scenario, scan_id: int, k: int, t_s: float) -> list[Plot]:
    plots = []
    for i, ent in enumerate(scenario.entities):
        x, y, z = (float(v) for v in ent.states_enu[k, :3])
        plots.append(
            Plot(
                plot_id=i * ID_STRIDE + scan_id,  # BUG: entity index encoded in the id
                scan_id=scan_id,
                t_s=t_s,
                source="plot_shortcut",
                range_m=math.sqrt(x * x + y * y + z * z),
                azimuth_rad=math.atan2(x, y),
                snr_db=15.0,
            )
        )
    return plots
