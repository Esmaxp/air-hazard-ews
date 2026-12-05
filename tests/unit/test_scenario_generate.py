"""Tests for the Track P scenario generator (`airews.scenario.generate`).

These guard the three properties the experiments depend on: the set is reproducible from the
config alone, the family contract holds (S1/S2 never produce an H1 event, S4 always does), and
the H1 labels agree with the project's intrusion oracle rather than with the generator's intent.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.scenario.generate import (
    FAMILIES,
    ScenarioSetConfig,
    generate_scenario,
    generate_set,
)
from airews.scenario.hazards import first_intrusion_time_s, point_in_volume

SMALL = ScenarioSetConfig(n_scenarios=24, duration_s=40.0)


def test_same_config_gives_identical_scenarios() -> None:
    a = generate_set(SMALL)
    b = generate_set(SMALL)
    assert [s.spec.scenario_id for s in a] == [s.spec.scenario_id for s in b]
    for x, y in zip(a, b, strict=True):
        assert x.spec.family == y.spec.family
        assert len(x.entities) == len(y.entities)
        for e, f in zip(x.entities, y.entities, strict=True):
            np.testing.assert_array_equal(e.states_enu, f.states_enu)


def test_a_different_seed_gives_different_trajectories() -> None:
    other = ScenarioSetConfig(n_scenarios=24, duration_s=40.0, seed=SMALL.seed + 1)
    a, b = generate_set(SMALL), generate_set(other)
    same = sum(
        1
        for x, y in zip(a, b, strict=True)
        if np.array_equal(x.entities[0].states_enu, y.entities[0].states_enu)
    )
    assert same == 0


def test_scenario_index_is_independent_of_set_size() -> None:
    """Scenario i must not change when n_scenarios does, or a short debug run is a different set."""
    big = ScenarioSetConfig(n_scenarios=50, duration_s=40.0)
    for i in (0, 7, 23):
        np.testing.assert_array_equal(
            generate_scenario(i, SMALL).entities[0].states_enu,
            generate_scenario(i, big).entities[0].states_enu,
        )


def test_family_contract_and_labels_match_the_oracle() -> None:
    volume = SMALL.protected_volume()
    seen = set()
    for s in generate_set(SMALL):
        seen.add(s.spec.family)
        labelled = {e.entity_ids[0] for e in s.hazard_events if e.hazard_type == "H1"}
        truth = {
            e.entity_id
            for e in s.entities
            if e.entity_class == "drone" and first_intrusion_time_s(e, volume) is not None
        }
        assert labelled == truth, f"{s.spec.scenario_id}: label and oracle disagree"
        if s.spec.family in ("S1", "S2"):
            assert not s.hazard_events
        if s.spec.family == "S4":
            assert s.hazard_events
    assert seen <= set(FAMILIES)


def test_non_drone_entities_never_carry_an_h1_label() -> None:
    """ADR-008: a bird in the volume is an H4 advisory, never an H1 intrusion."""
    for s in generate_set(SMALL):
        by_id = {e.entity_id: e for e in s.entities}
        for ev in s.hazard_events:
            assert by_id[ev.entity_ids[0]].entity_class == "drone"


def test_event_time_is_the_first_sample_inside_the_volume() -> None:
    volume = SMALL.protected_volume()
    checked = 0
    for s in generate_set(SMALL):
        by_id = {e.entity_id: e for e in s.entities}
        for ev in s.hazard_events:
            e = by_id[ev.entity_ids[0]]
            i = int(np.searchsorted(e.t_s, ev.t_event_s))
            assert point_in_volume(*e.states_enu[i, :3], volume)
            assert not any(point_in_volume(*e.states_enu[j, :3], volume) for j in range(i))
            checked += 1
    assert checked > 0


def test_entities_respect_their_class_speed_ceiling() -> None:
    from airews.scenario.generate import _CLASS_KINEMATICS

    for s in generate_set(SMALL):
        for e in s.entities:
            speed = np.linalg.norm(e.states_enu[:, 3:], axis=1)
            ceiling = _CLASS_KINEMATICS[e.entity_class].speed_mps[1]
            assert speed.max() <= ceiling * 1.05 + 1e-6, e.entity_class


def test_weights_must_match_families() -> None:
    with pytest.raises(ValueError):
        ScenarioSetConfig(families=("S1", "S4"), family_weights=(1.0,))
    with pytest.raises(ValueError):
        ScenarioSetConfig(families=("S1", "S4"), family_weights=(0.3, 0.3))


def test_config_hash_changes_with_the_geometry() -> None:
    a = ScenarioSetConfig()
    b = ScenarioSetConfig(volume_radius_m=a.volume_radius_m + 1.0)
    assert a.config_hash() != b.config_hash()
    assert a.config_hash() == ScenarioSetConfig().config_hash()
