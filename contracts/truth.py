"""Truth namespace: synthetic ground truth (ADR-004).

Only these packages may import this module (enforced by
tests/unit/test_truth_firewall.py):
- src/airews/scenario/  (produces truth)
- src/airews/sensor/, src/airews/frames/  (simulate sensor output from truth;
  their outputs carry no truth)
- src/airews/eval/  (labels, metrics, truth-overlay channel)

Assumptions:
- [A] Truth states are sampled on a common time grid per entity, ordered
  [x, y, z, vx, vy, vz] in ENU (m, m/s).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field, model_validator

from contracts._base import STATE_DIM, Array, ContractModel, EntityClass, HazardType
from contracts.scenario import ScenarioSpec


class EntityTruth(ContractModel):
    entity_id: str
    entity_class: EntityClass
    motion_model: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    t_s: Array
    states_enu: Array

    @model_validator(mode="after")
    def _check(self) -> EntityTruth:
        if self.t_s.ndim != 1 or self.t_s.size == 0:
            raise ValueError("t_s must be a non-empty 1-D array")
        if np.any(np.diff(self.t_s) <= 0):
            raise ValueError("t_s must be strictly increasing")
        if self.states_enu.shape != (self.t_s.size, STATE_DIM):
            raise ValueError(f"states_enu must have shape ({self.t_s.size}, {STATE_DIM})")
        return self


class HazardEvent(ContractModel):
    hazard_type: HazardType
    entity_ids: tuple[str, ...] = Field(min_length=1, max_length=2)
    t_event_s: float = Field(ge=0)
    volume_id: str | None = None
    geometry: dict[str, Any] = Field(default_factory=dict)


class Scenario(ContractModel):
    """Full scenario: public spec plus truth. Truth side readable per ADR-004 only."""

    spec: ScenarioSpec
    entities: tuple[EntityTruth, ...] = ()
    hazard_events: tuple[HazardEvent, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Scenario:
        ids = [e.entity_id for e in self.entities]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate entity_id")
        known_volumes = {v.volume_id for v in self.spec.protected_volumes}
        for ev in self.hazard_events:
            if not set(ev.entity_ids) <= set(ids):
                raise ValueError(f"hazard event refers to unknown entity {ev.entity_ids}")
            if ev.volume_id is not None and ev.volume_id not in known_volumes:
                raise ValueError(f"hazard event refers to unknown volume {ev.volume_id}")
            if ev.t_event_s > self.spec.duration_s:
                raise ValueError("t_event_s after scenario end")
        return self
