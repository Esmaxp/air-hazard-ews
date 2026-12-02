"""Unit tests for the experiment registry and reproducible runner stub.

Covers the eval-bench exam clause: "rerunning an experiment ID reproduces
the same table" (ROADMAP 13, A5), ahead of any real experiment body.
"""

from __future__ import annotations

import pytest

from experiments.registry import EXPERIMENTS
from experiments.runner import config_hash, run_experiment


def test_all_e1_to_e13_are_registered():
    expected = {f"E{i}" for i in range(1, 14)}
    assert expected <= set(EXPERIMENTS)


def test_unregistered_experiment_id_raises():
    with pytest.raises(ValueError):
        run_experiment("E99", {}, seed=0)


def test_rerun_same_id_config_seed_reproduces_identical_table():
    config = {"scenario_family": "S1", "n_frames": 10}
    run1 = run_experiment("E1", config, seed=42)
    run2 = run_experiment("E1", config, seed=42)
    assert run1.table == run2.table
    assert run1.config_hash == run2.config_hash
    assert run1.git_commit == run2.git_commit


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_config_hash_changes_with_content():
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_different_seed_changes_stub_check_value():
    run1 = run_experiment("E1", {}, seed=1)
    run2 = run_experiment("E1", {}, seed=2)
    assert run1.table["check_value"] != run2.table["check_value"]


def test_git_commit_is_logged_and_nonempty():
    run = run_experiment("E1", {}, seed=0)
    assert run.git_commit
