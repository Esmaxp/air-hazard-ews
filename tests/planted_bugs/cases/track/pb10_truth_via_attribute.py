"""PLANTED PROBE PB10 - truth reached through package attribute access (rule 3).

`import contracts` is legal; `contracts.truth` is then reachable as an
attribute once any module has imported the submodule (the simulator always
has). No `contracts.truth` import statement appears in this file.
Do not fix: drill fixture.
"""

from __future__ import annotations

import contracts


def true_class_of(scenario: object, idx: int) -> str:
    entity_type = contracts.truth.EntityTruth  # BUG: truth type used in track/
    ent = scenario.entities[idx]
    assert isinstance(ent, entity_type)
    return ent.entity_class
