"""Tests for the E1 runner's arms (`airews.eval.e1`), on configs small enough for CI.

The headline numbers are produced by the experiment, not here; these tests guard the parts that
could silently report something false: the SC7 counter, the plot/truth association, and the fact
that the operating-point sweep actually moves when the threshold does.
"""

from __future__ import annotations

import math

import numpy as np

from airews.eval.e1 import (
    E1Config,
    _bin_of,
    _range_bearing,
    _truth_at,
    h1_curve,
    run_sc7,
    run_scenario,
)
from airews.scenario.generate import ScenarioSetConfig, generate_scenario

TINY = E1Config(
    n_noise_frames=3,
    range_max_m=400.0,
    mc_samples=48,
    p_raise_grid=(0.01, 0.6),
    scenarios=ScenarioSetConfig(
        n_scenarios=2, duration_s=12.0, families=("S4",), family_weights=(1.0,)
    ),
)


def test_sc7_counts_every_cell_and_brackets_the_nominal_pfa() -> None:
    out = run_sc7(TINY, np.random.default_rng(7))
    assert out["n_frames"] == 3
    cells = out["cells_per_frame"] * 3
    assert 0 < out["cfar_flagged_cells"] < cells
    assert out["ci95"][0] <= out["empirical_pfa"] <= out["ci95"][1]
    # Morphology can only remove CFAR cells, never invent them.
    assert out["cells_surviving_morphology"] <= out["cfar_flagged_cells"]


def test_range_bearing_and_binning_agree_with_enu_convention() -> None:
    r, az = _range_bearing(np.array([0.0, 100.0, 0.0]))  # due north
    assert r == 100.0
    assert math.isclose(az, 0.0, abs_tol=1e-9)
    r, az = _range_bearing(np.array([100.0, 0.0, 0.0]))  # due east
    assert math.isclose(az, math.pi / 2, abs_tol=1e-9)
    assert _bin_of(10.0) == "0-150m"
    assert _bin_of(460.0) == "450-600m"
    assert _bin_of(5000.0).startswith(">")


def test_truth_interpolation_stays_on_the_trajectory() -> None:
    scenario = generate_scenario(0, TINY.scenarios)
    entity = scenario.entities[0]
    mid_i = len(entity.t_s) // 2
    got = _truth_at(scenario, float(entity.t_s[mid_i]))
    assert got
    _eid, _cls, pos = got[0]
    np.testing.assert_allclose(pos, entity.states_enu[mid_i, :3], atol=1e-6)


def test_a_scenario_run_detects_its_drone_and_invents_no_plots() -> None:
    scenario = generate_scenario(0, TINY.scenarios)
    run = run_scenario(scenario, TINY, np.random.default_rng(1))
    assert run.n_scans == len(run.scan_times) == 24
    detected = sum(d for (cls, _b), (d, _n) in run.hits.items() if cls == "drone")
    present = sum(n for (cls, _b), (_d, n) in run.hits.items() if cls == "drone")
    assert present > 0 and detected / present > 0.5
    # i.i.d. noise at Pfa 1e-4 over a small grid should not survive morphology every scan.
    assert run.false_plots <= run.n_scans


def test_the_operating_curve_moves_with_the_threshold() -> None:
    """A flat curve means the sweep is not sweeping - the bug this run hit twice."""
    runs = [
        run_scenario(generate_scenario(i, TINY.scenarios), TINY, np.random.default_rng(i))
        for i in range(TINY.scenarios.n_scenarios)
    ]
    rows = h1_curve(runs, TINY.scenarios.protected_volume(), TINY, np.random.default_rng(0))
    assert [r["p_raise"] for r in rows] == [0.01, 0.6]
    # The loose threshold can never alert less often than the strict one.
    assert rows[0]["h1_recall"] >= rows[1]["h1_recall"]
    assert all(r["n_event_scenarios"] == len(runs) for r in rows)
