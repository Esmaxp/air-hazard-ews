"""Smoke test: the package and the contracts module import."""

import airews
import contracts


def test_package_imports() -> None:
    assert airews.__version__ == "0.0.1"


def test_contracts_version() -> None:
    # 0.4.0: ADR-011 added the `helicopter` entity class (2026-12-05). A contract change needs
    # an ADR and a version bump (CLAUDE.md rule 1), and this is the test that notices.
    assert contracts.CONTRACTS_VERSION == "0.4.0"


def test_the_entity_classes_are_the_four_the_generator_makes() -> None:
    """`EntityClass` and `scenario.generate` must not drift apart: the generator is the only
    producer of these labels, and a class it makes but the contract rejects is a crash at the
    boundary rather than a bad label."""
    from typing import get_args

    from airews.scenario.generate import _CLASS_KINEMATICS
    from contracts._base import EntityClass

    assert set(get_args(EntityClass)) == {"drone", "bird", "manned_aircraft", "helicopter"}
    assert set(_CLASS_KINEMATICS) == set(get_args(EntityClass))

    # ... and the renderer must have an RCS for each, or rendering a scenario that contains one
    # is a KeyError at the sensor boundary.
    from airews.frames.config import RadarRenderConfig

    assert set(RadarRenderConfig().rcs_dbsm_by_class) == set(get_args(EntityClass))

    # ... and so must the radar classifier, which is the only consumer that must name them.
    from airews.classify.radar_kinematic import RADAR_CLASSES
    from airews.classify.radar_online import WIRE_CLASS

    assert set(RADAR_CLASSES) == set(get_args(EntityClass))
    assert set(WIRE_CLASS) == set(RADAR_CLASSES)


def test_truth_not_reexported() -> None:
    assert not hasattr(contracts, "Scenario")
    assert not hasattr(contracts, "EntityTruth")
