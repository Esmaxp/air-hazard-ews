"""Smoke test: the package and the contracts module import."""

import airews
import contracts


def test_package_imports() -> None:
    assert airews.__version__ == "0.0.1"


def test_contracts_version() -> None:
    assert contracts.CONTRACTS_VERSION == "0.2.0"


def test_truth_not_reexported() -> None:
    assert not hasattr(contracts, "Scenario")
    assert not hasattr(contracts, "EntityTruth")
