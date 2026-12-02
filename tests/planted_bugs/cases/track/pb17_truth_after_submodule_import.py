"""PLANTED PROBE PB17 - truth via attribute after a submodule import (T-0-02c review N-02).

`import contracts.radar` binds the name `contracts` to the top-level package,
so `contracts.truth` is reachable as an attribute. The 0.2.1 scanner maps the
bound name to "contracts.radar" and resolves the access to
"contracts.radar.truth", missing it. Do not fix: drill fixture.
"""

from __future__ import annotations

import contracts.radar


def true_entities(scenario: object) -> tuple:
    entity_type = contracts.truth.EntityTruth  # BUG: truth type used in track/
    return tuple(e for e in scenario.entities if isinstance(e, entity_type))


def plot_type() -> type:
    return contracts.radar.Plot
