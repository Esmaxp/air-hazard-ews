"""Unit tests for H1 geometry on truth states (src/airews/scenario/hazards.py, T-1-02).

Exam case (docs/knowledge/scenario-sim.md): "a hand-built intrusion gives
`t_event` within one time step of the analytic value."
"""

from __future__ import annotations

import numpy as np

from contracts.scenario import ProtectedVolume
from contracts.truth import EntityTruth
from airews.scenario.hazards import first_intrusion_time_s, point_in_volume


def make_cylinder(**kw):
    args = dict(volume_id="v1", kind="cylinder", z_min_m=0.0, z_max_m=100.0,
                center_en_m=(0.0, 0.0), radius_m=50.0)
    args.update(kw)
    return ProtectedVolume(**args)


def make_polygon(**kw):
    args = dict(volume_id="v2", kind="polygon_prism", z_min_m=0.0, z_max_m=100.0,
                polygon_en_m=((-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)))
    args.update(kw)
    return ProtectedVolume(**args)


def make_straight_line_entity(vx_m_s: float, x0_m: float, y_m: float, z_m: float,
                               t_end_s: float, n: int) -> EntityTruth:
    """Constant-velocity straight line along east, at fixed north/up."""
    t_s = np.linspace(0.0, t_end_s, n)
    x_m = x0_m + vx_m_s * t_s
    states = np.zeros((n, 6))
    states[:, 0] = x_m
    states[:, 1] = y_m
    states[:, 2] = z_m
    states[:, 3] = vx_m_s
    return EntityTruth(entity_id="e1", entity_class="drone", motion_model="cv",
                       parameters={}, t_s=t_s, states_enu=states)


# ---------- point_in_volume ----------


def test_point_in_cylinder():
    vol = make_cylinder()
    assert point_in_volume(0.0, 0.0, 50.0, vol)          # center, mid-height
    assert not point_in_volume(0.0, 0.0, 150.0, vol)     # above z_max
    assert not point_in_volume(100.0, 0.0, 50.0, vol)    # outside radius
    assert point_in_volume(50.0, 0.0, 50.0, vol)         # exactly on the boundary


def test_point_in_polygon_prism():
    vol = make_polygon()
    assert point_in_volume(0.0, 0.0, 10.0, vol)
    assert not point_in_volume(100.0, 100.0, 10.0, vol)
    assert not point_in_volume(0.0, 0.0, -1.0, vol)      # below z_min


# ---------- first_intrusion_time_s: hand-computed case ----------


def test_first_intrusion_time_hand_computed_case():
    # Entity starts 100 m east, flies west at 20 m/s, north=0, up=50 m, for 10 s,
    # sampled once per second (t = 0, 1, ..., 10). x(t) = 100 - 20t.
    # Cylinder radius 50 m centred at the origin => entity is "inside" (|x|<=50,
    # since y=0) once x(t) <= 50, i.e. analytically at t = 2.5 s.
    # At the 1 s sample grid the first sampled point with x <= 50 is t = 3 s
    # (x(3) = 40); that is within one time step (1 s) of the analytic value,
    # per the scenario-sim exam criterion.
    entity = make_straight_line_entity(vx_m_s=-20.0, x0_m=100.0, y_m=0.0, z_m=50.0,
                                        t_end_s=10.0, n=11)
    vol = make_cylinder()
    t_event = first_intrusion_time_s(entity, vol)
    assert t_event == 3.0
    analytic_t_event = 2.5
    assert abs(t_event - analytic_t_event) <= 1.0  # one time step


def test_first_intrusion_time_none_when_entity_never_enters():
    entity = make_straight_line_entity(vx_m_s=20.0, x0_m=1000.0, y_m=0.0, z_m=50.0,
                                        t_end_s=10.0, n=11)
    vol = make_cylinder()
    assert first_intrusion_time_s(entity, vol) is None
