"""Radar track classification: what the features may see, what survives the chain, and the split.

The owner declined the shortcut of printing the scenario's own class and asked for a trained
classifier, so the whole value of this code is that its input provably cannot contain the
answer. These tests pin that, and they pin the three measurements that decided which features
exist at all.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from airews.classify.radar_kinematic import (
    FEATURE_NAMES,
    RADAR_CLASSES,
    BaselineConfig,
    KinematicBaseline,
    RangeCorrection,
    TrackObservation,
    extract_features,
    feature_vector,
    rcs_from_snr,
)
from airews.eval.radar_class_dataset import (
    ASSOCIATION_GATE_M,
    ASSOCIATION_GATE_PER_MPS_S,
    MAX_AMBIGUOUS_FRACTION,
    MIN_PURITY,
    split_by_scenario,
)


def _snr_db_for(rcs_dbsm: float, range_m: float) -> float:
    """The renderer's own SNR for an RCS at a range, so a synthetic track is self-consistent.

    A fixed SNR would be wrong: the target MOVES, so its range changes by up to 100 m over a
    20-scan track, and the range-corrected RCS would drift. That mistake broke two of these
    tests on their first run and is exactly what the feature is designed to remove.
    """
    from airews.frames.config import RadarRenderConfig
    from airews.frames.grid import snr_linear_from_radar_equation

    return 10.0 * math.log10(
        snr_linear_from_radar_equation(range_m, rcs_dbsm, RadarRenderConfig())
    )


def _straight(speed=10.0, alt=60.0, rcs=-15.0, n=20, dt=0.5, turn_deg_s=0.0, r0=300.0):
    obs, hdg, x, y = [], 0.0, r0, 0.0
    for i in range(n):
        hdg += math.radians(turn_deg_s) * dt
        vx, vy = speed * math.cos(hdg), speed * math.sin(hdg)
        x += vx * dt
        y += vy * dt
        obs.append(
            TrackObservation(i * dt, (x, y, alt, vx, vy, 0.0), _snr_db_for(rcs, math.hypot(x, y)))
        )
    return obs


# ------------------------------------------------------------------- the firewall, by type


def test_the_feature_input_type_cannot_carry_the_answer():
    """`TrackObservation` has three fields and none of them is a class, an entity id or a
    truth field. The firewall here is structural, not a convention."""
    fields = set(TrackObservation.__dataclass_fields__)
    assert fields == {"t_s", "state_mean", "snr_db"}
    for name in fields:
        assert not any(
            bad in name for bad in ("truth", "entity", "label", "class", "true_")
        ), name


def test_the_features_are_exactly_the_named_ones():
    f = extract_features(_straight(), hits=20, age_scans=20)
    assert tuple(f) == FEATURE_NAMES
    assert feature_vector(f).shape == (len(FEATURE_NAMES),)


def test_altitude_and_climb_are_not_features_because_they_are_not_measured():
    """Measured, not assumed: the radar frame is range x azimuth with no elevation, so a
    track's z and vz never leave their initialisation. Two features were removed after this
    was found; re-adding them would feed a model two constant-zero columns dressed up as the
    cleanest separator in the generator's table."""
    assert not [n for n in FEATURE_NAMES if "altitude" in n or "climb" in n]
    high = extract_features(_straight(alt=400.0), hits=20, age_scans=20)
    low = extract_features(_straight(alt=10.0), hits=20, age_scans=20)
    assert high == low, "nothing may depend on an altitude the chain cannot observe"


# ---------------------------------------------------------- the one cue that does survive


def test_the_rcs_estimate_inverts_the_renderer_exactly():
    """`rcs_from_snr` must be the exact inverse of `frames/grid.snr_linear_from_radar_equation`,
    because that is the only reason it recovers a class cue at all."""
    from airews.frames.config import RadarRenderConfig
    from airews.frames.grid import snr_linear_from_radar_equation

    cfg = RadarRenderConfig()
    corr = RangeCorrection(cfg.ref_range_m, cfg.ref_rcs_dbsm, cfg.ref_snr_db)
    for rcs in (-20.0, -15.0, 10.0):
        for range_m in (120.0, 300.0, 430.0, 1000.0):
            snr_db = 10.0 * math.log10(snr_linear_from_radar_equation(range_m, rcs, cfg))
            assert rcs_from_snr(snr_db, range_m, corr) == pytest.approx(rcs, abs=1e-9)


def test_the_rcs_feature_tracks_the_class_and_ignores_range():
    """A drone at 400 m and a drone at 150 m must look alike; a bird must not."""
    from airews.frames.config import RadarRenderConfig
    from airews.frames.grid import snr_linear_from_radar_equation

    cfg = RadarRenderConfig()

    assert cfg and snr_linear_from_radar_equation  # the helper above uses both

    def feat(rcs, r):
        return extract_features(_straight(rcs=rcs, r0=r), hits=20, age_scans=20)[
            "rcs_hat_mean_dbsm"
        ]

    near, far = feat(-15.0, 150.0), feat(-15.0, 400.0)
    assert near == pytest.approx(-15.0, abs=1e-6)
    assert far == pytest.approx(-15.0, abs=1e-6)
    assert abs(near - far) < 1e-6, "range must cancel exactly for the same class"
    assert feat(-20.0, 300.0) < feat(-15.0, 300.0) < feat(10.0, 300.0)


def test_no_snr_gives_no_rcs_and_no_preference():
    """NaN, not 0 dB: "no SNR was joined" is not "the SNR was zero", and the baseline must
    answer "no evidence" rather than invent one."""
    f = extract_features(
        [TrackObservation(i * 0.5, (300.0, 0.0, 0.0, 10.0, 0.0, 0.0), None) for i in range(8)],
        hits=8,
        age_scans=8,
    )
    assert math.isnan(f["rcs_hat_mean_dbsm"]) and math.isnan(f["snr_mean_db"])
    p = KinematicBaseline().predict_proba(f)
    assert p["drone"] == pytest.approx(p["bird"]), "without RCS there is no drone/bird evidence"


def test_the_turn_rate_is_measured_and_wraps_correctly():
    f = extract_features(_straight(turn_deg_s=30.0), hits=20, age_scans=20)
    assert f["turn_rate_abs_p90_deg_s"] == pytest.approx(30.0, abs=0.5)
    # a heading crossing +-pi must not read as a ~360 deg/s turn
    f2 = extract_features(_straight(turn_deg_s=170.0, n=8), hits=8, age_scans=8)
    assert f2["turn_rate_abs_p90_deg_s"] <= 360.0


# ------------------------------------------------------------------------- the baseline


def test_the_baseline_separates_manned_by_speed_and_the_small_pair_by_rcs():
    b = KinematicBaseline()
    drone = extract_features(_straight(speed=10.0, rcs=-15.0), hits=20, age_scans=20)
    bird = extract_features(_straight(speed=10.0, rcs=-20.0), hits=20, age_scans=20)
    manned = extract_features(_straight(speed=90.0, rcs=10.0), hits=20, age_scans=20)
    assert b.predict(manned) == "manned_aircraft"
    assert b.predict(drone) == "drone"
    assert b.predict(bird) == "bird"
    for f in (drone, bird, manned):
        p = b.predict_proba(f)
        assert set(p) == set(RADAR_CLASSES)
        assert sum(p.values()) == pytest.approx(1.0)
        assert all(0.0 <= v <= 1.0 for v in p.values())


def test_a_big_rcs_alone_cannot_make_a_slow_target_manned():
    """Otherwise a close drone would be called an airliner. Speed has to agree."""
    b = KinematicBaseline()
    slow_bright = extract_features(_straight(speed=8.0, rcs=10.0), hits=20, age_scans=20)
    assert b.predict(slow_bright) != "manned_aircraft"


def test_the_baseline_is_not_fitted():
    """Rule 9's bar must not itself be tuned on anything, or beating it means nothing."""
    b = KinematicBaseline()
    assert not hasattr(b, "fit")
    assert b.as_dict()["config"] == vars(BaselineConfig())


# ---------------------------------------------------------------- association and the split


def test_the_association_gate_is_horizontal_and_grows_with_speed():
    """A 3-D gate silently rejected every manned aircraft - a track at (340, 157, 0) against
    truth at (244, 118, 260) is 281 m away in 3-D and 104 m in the plane - and a fixed gate
    rejected it again on tracker lag alone, since 90 m/s covers 45 m in one 2 Hz scan."""
    assert ASSOCIATION_GATE_M == 60.0
    assert ASSOCIATION_GATE_PER_MPS_S > 0.0
    gate_at_90 = ASSOCIATION_GATE_M + ASSOCIATION_GATE_PER_MPS_S * 90.0
    assert gate_at_90 > 104.0, "must admit the measured horizontal lag of a manned track"


def test_only_pure_and_unambiguous_tracks_are_trainable():
    assert MIN_PURITY == 1.0
    assert MAX_AMBIGUOUS_FRACTION == 0.0


def test_the_split_is_by_scenario_and_nothing_spans_two_parts():
    rows = [
        {"scenario_id": f"S{i:03d}", "family": ["S1", "S2", "S3", "S4"][i % 4], "track_id": t}
        for i in range(40)
        for t in range(3)
    ]
    parts = split_by_scenario(rows, seed=20261205)
    assert sum(len(v) for v in parts.values()) == len(rows)
    seen: dict[str, str] = {}
    for name, part in parts.items():
        for r in part:
            assert seen.setdefault(r["scenario_id"], name) == name
    # every track of a scenario lands in the same part, which is the point of rule 6
    for name, part in parts.items():
        for sid in {r["scenario_id"] for r in part}:
            assert sum(1 for r in part if r["scenario_id"] == sid) == 3, name


def test_the_split_is_deterministic_for_a_seed():
    rows = [{"scenario_id": f"S{i:03d}", "family": "S1"} for i in range(30)]
    a = split_by_scenario(rows, seed=7)
    b = split_by_scenario(rows, seed=7)
    assert {k: [r["scenario_id"] for r in v] for k, v in a.items()} == {
        k: [r["scenario_id"] for r in v] for k, v in b.items()
    }


def test_an_ood_family_can_be_held_out_whole():
    """Rule 12's cross-family requirement: the splitter must be able to remove a motion family
    from training entirely, not sprinkle it across the parts."""
    rows = [
        {"scenario_id": f"S{i:03d}", "family": ["S1", "S2", "S3", "S4"][i % 4]}
        for i in range(40)
    ]
    parts = split_by_scenario(rows, seed=3, ood_families=("S4",))
    assert "ood" in parts and parts["ood"], "the held-out family must have its own part"
    for name, part in parts.items():
        if name == "ood":
            assert {r["family"] for r in part} == {"S4"}
        else:
            assert "S4" not in {r["family"] for r in part}


def test_extract_features_refuses_an_empty_track():
    with pytest.raises(ValueError, match="at least one observation"):
        extract_features([], hits=0, age_scans=0)


def test_features_are_order_independent_in_time():
    obs = _straight()
    shuffled = list(np.random.default_rng(0).permutation(np.array(obs, dtype=object)))
    assert extract_features(obs, hits=20, age_scans=20) == extract_features(
        list(shuffled), hits=20, age_scans=20
    )


# ---------------------------------------------------- four classes (ADR-011, 2026-12-05)


def _f(speed: float, rcs: float | None) -> dict[str, float]:
    """A feature dict with only the two features the baseline reads."""
    return {
        "speed_mean_mps": speed,
        "rcs_hat_mean_dbsm": float("nan") if rcs is None else rcs,
    }


def test_every_generator_class_is_named_from_its_own_table_row():
    """Each class, fed the midpoint of its own speed range and its own RCS, gets its own name.

    The numbers come from `scenario.generate._CLASS_KINEMATICS` and
    `frames.config.rcs_dbsm_by_class`, not from any run: drone 4-16 m/s at -15 dBsm, bird 5-15
    at -20, helicopter 25-75 at +5, fixed-wing 60-120 at +10.
    """
    b = KinematicBaseline()
    assert b.predict(_f(10.0, -15.0)) == "drone"
    assert b.predict(_f(10.0, -20.0)) == "bird"
    assert b.predict(_f(50.0, 5.0)) == "helicopter"
    assert b.predict(_f(90.0, 10.0)) == "manned_aircraft"


def test_the_four_scores_are_a_distribution():
    b = KinematicBaseline()
    for speed in (5.0, 16.0, 20.0, 25.0, 60.0, 75.0, 120.0):
        for rcs in (-20.0, -15.0, 0.0, 5.0, 10.0, None):
            p = b.predict_proba(_f(speed, rcs))
            assert set(p) == set(RADAR_CLASSES)
            assert abs(sum(p.values()) - 1.0) < 1e-9, (speed, rcs)
            assert all(0.0 <= v <= 1.0 for v in p.values())


def test_the_powered_split_is_decisive_across_the_band_the_generator_leaves_empty():
    """16-25 m/s is empty in the generator, and the slope is derived from that width.

    This is why `powered_speed_slope_mps` is 2.5 and not the 10 it was when the empty band ran
    16-60: at 10 m/s of slope a 10 m/s drone came out 27% powered.
    """
    b = KinematicBaseline()
    slow = b.predict_proba(_f(16.0, -15.0))
    powered = b.predict_proba(_f(25.0, 5.0))
    assert slow["drone"] + slow["bird"] > 0.8, slow
    assert powered["helicopter"] + powered["manned_aircraft"] > 0.8, powered
    # And a plainly slow drone is not 27% powered any more.
    clear = b.predict_proba(_f(10.0, -15.0))
    assert clear["helicopter"] + clear["manned_aircraft"] < 0.05, clear


def test_within_the_powered_pair_rcs_decides_and_so_does_being_too_fast_for_a_helicopter():
    b = KinematicBaseline()
    # Same speed, 5 dB apart: RCS alone must pick the side.
    assert b.predict(_f(65.0, 5.0)) == "helicopter"
    assert b.predict(_f(65.0, 10.0)) == "manned_aircraft"
    # Above 75 m/s only fixed-wing exists in the generator, so speed is a second, independent
    # cue - a helicopter-sized RCS at 110 m/s is still named fixed-wing.
    assert b.predict(_f(110.0, 5.0)) == "manned_aircraft"
    # Exactly between the two RCS values the call is nearly a coin flip, and says so.
    mid = b.predict_proba(_f(65.0, 7.5))
    assert abs(mid["helicopter"] - mid["manned_aircraft"]) < 0.15, mid


def test_a_big_rcs_alone_cannot_make_a_slow_target_a_helicopter_either():
    """The companion of the existing fixed-wing test: evidence of size is not evidence of
    being powered."""
    b = KinematicBaseline()
    p = b.predict_proba(_f(8.0, 10.0))
    assert p["helicopter"] < 0.5 and p["manned_aircraft"] < 0.5, p


def test_the_tracker_speed_artefact_now_lands_on_helicopter_and_that_is_documented():
    """A known, measured consequence of ADR-011, pinned so nobody "fixes" it silently.

    41.7% of drone tracks were measured carrying a mean speed outside the generator's whole
    4-16 m/s drone range (`experiments/E-radar-class-abstain-v1`). That band used to be empty
    and is helicopter territory now, so an inflated-speed drone reads as a helicopter. The
    repair belongs in the tracker; the classifier is behaving exactly as its table says.
    """
    b = KinematicBaseline()
    assert b.predict(_f(50.0, -14.0)) == "helicopter"
