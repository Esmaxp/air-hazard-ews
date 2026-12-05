"""Naming a live radar track: the gate, the NaN, and the frozen learned arm.

What these tests are really guarding, in the order it matters:

* a name is withheld until the track is as long as a training row was (the live twin of
  T-6-13's empty-sky finding: a closed-set classifier will always answer, so the *caller* has
  to be the one that declines to ask);
* a coasting scan contributes a NaN SNR, never a 0 dB reading - 0 dB is a measurement and
  "no plot this scan" is not;
* `FrozenLinearModel` reproduces the scikit-learn pipeline it is a copy of, so freezing the
  learned arm as plain numbers cannot quietly change what was measured.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from airews.classify.radar_kinematic import FEATURE_NAMES, RADAR_CLASSES
from airews.classify.radar_online import (
    WIRE_CLASS,
    FrozenLinearModel,
    OnlineRadarClassifier,
)


class _Spy:
    """A predictor that records the features it was handed and answers deterministically."""

    def __init__(self, winner: str = "drone") -> None:
        self.seen: list[dict[str, float]] = []
        self.winner = winner

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        self.seen.append(dict(features))
        return {c: (0.6 if c == self.winner else 0.2) for c in RADAR_CLASSES}


def _feed(clf: OnlineRadarClassifier, n: int, *, snr: float | None = 12.0, track_id: int = 7):
    for k in range(n):
        clf.observe(
            track_id=track_id,
            t_s=0.5 * k,
            state_mean=(100.0 + 10.0 * k, 200.0, 0.0, 10.0, 0.0, 0.0),
            hits=k + 1,
            age_scans=k + 1,
            snr_db=snr,
        )


def test_every_generator_class_has_a_wire_name():
    assert set(WIRE_CLASS) == set(RADAR_CLASSES)
    # ADR-011 split helicopter out of the manned class on the owner's instruction, so all four
    # names reach the page. The collapsed name "manned" is gone from the wire; what makes the
    # split honest is the per-class measurement, not the mapping - the radar chain still has no
    # rotor micro-Doppler and separates the two by speed and 5 dB of RCS alone.
    assert WIRE_CLASS["manned_aircraft"] == "airplane"
    assert WIRE_CLASS["helicopter"] == "helicopter"
    assert "manned" not in set(WIRE_CLASS.values())


def test_no_name_before_min_observations_and_a_name_after():
    spy = _Spy()
    clf = OnlineRadarClassifier(spy, arm="baseline", min_observations=4, experiment_id="E-x")
    _feed(clf, 3)
    assert clf.opinion(7) is None, "a 3-scan track must stay unnamed when 4 are required"
    assert spy.seen == [], "the predictor must not even be consulted before the gate opens"
    assert clf.n_obs(7) == 3

    _feed(clf, 1)
    op = clf.opinion(7)
    assert op is not None
    assert op.cls == "drone" and op.n_obs == 4
    assert op.confidence == pytest.approx(0.6)
    assert op.margin == pytest.approx(0.4)
    assert op.source == "baseline"
    assert set(op.probs) == set(WIRE_CLASS.values())


def test_unknown_track_has_no_opinion_and_no_observations():
    clf = OnlineRadarClassifier(_Spy(), arm="baseline", min_observations=1, experiment_id="E-x")
    assert clf.opinion(999) is None
    assert clf.n_obs(999) == 0


def test_a_coasting_scan_gives_nan_snr_not_zero():
    spy = _Spy()
    clf = OnlineRadarClassifier(spy, arm="baseline", min_observations=1, experiment_id="E-x")
    _feed(clf, 3, snr=None)
    assert clf.opinion(7) is not None
    f = spy.seen[-1]
    assert math.isnan(f["snr_mean_db"]), "no plot this scan must not read as 0 dB"
    assert math.isnan(f["rcs_hat_mean_dbsm"])
    # ... and a scan WITH a plot must produce a finite one, or the NaN above proves nothing.
    spy2 = _Spy()
    clf2 = OnlineRadarClassifier(spy2, arm="baseline", min_observations=1, experiment_id="E-x")
    _feed(clf2, 3, snr=12.0)
    assert clf2.opinion(7) is not None
    assert math.isfinite(spy2.seen[-1]["snr_mean_db"])


def test_prune_forgets_tracks_the_tracker_dropped():
    clf = OnlineRadarClassifier(_Spy(), arm="baseline", min_observations=1, experiment_id="E-x")
    _feed(clf, 2, track_id=1)
    _feed(clf, 2, track_id=2)
    clf.prune([1])
    assert clf.n_obs(1) == 2
    assert clf.n_obs(2) == 0, "a dropped track must not keep accumulating memory for a session"


def test_a_foreign_label_raises_instead_of_reaching_the_wire():
    class Foreign:
        def predict_proba(self, features):  # noqa: ANN001, ANN202
            return {"ufo": 1.0}

    clf = OnlineRadarClassifier(Foreign(), arm="baseline", min_observations=1, experiment_id="E")
    _feed(clf, 1)
    with pytest.raises(ValueError, match="unknown class"):
        clf.opinion(7)


def test_frozen_linear_model_matches_the_sklearn_pipeline_it_copies():
    """The freeze path must not change the model. Compared against the real pipeline."""
    sk_pipeline = pytest.importorskip("sklearn.pipeline")
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(20261205)
    # Built exactly as `experiments/E-radar-class-v1/run.py:_matrix` builds it: the 13 features,
    # then a 0/1 column saying whether any of them was missing. Filling that last column with
    # anything else would compare two different models and prove nothing.
    feats = rng.normal(size=(120, len(FEATURE_NAMES)))
    feats[::7, 7] = np.nan  # a column with missing values, so the imputer has work to do
    missing = np.isnan(feats).any(axis=1).astype(float).reshape(-1, 1)
    x = np.hstack([feats, missing])
    y = np.asarray([RADAR_CLASSES[i % 3] for i in range(120)])

    pipe = sk_pipeline.make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=0, C=1.0, max_iter=2000, class_weight="balanced"),
    ).fit(x, y)

    imputer, scaler, logreg = pipe[0], pipe[1], pipe[2]
    frozen = FrozenLinearModel(
        classes=tuple(str(c) for c in logreg.classes_),
        feature_names=tuple(FEATURE_NAMES),
        medians=tuple(float(v) for v in imputer.statistics_),
        mean=tuple(float(v) for v in scaler.mean_),
        scale=tuple(float(v) for v in scaler.scale_),
        coef=tuple(tuple(float(v) for v in row) for row in logreg.coef_),
        intercept=tuple(float(v) for v in logreg.intercept_),
    )

    for row in (x[0], x[7], x[42]):
        features = {n: float(v) for n, v in zip(FEATURE_NAMES, row[:-1], strict=True)}
        got = frozen.predict_proba(features)
        want = dict(zip(logreg.classes_, pipe.predict_proba(row.reshape(1, -1))[0], strict=True))
        for cls_name in logreg.classes_:
            assert got[cls_name] == pytest.approx(want[cls_name], abs=1e-9)


def test_frozen_linear_model_refuses_a_feature_list_that_drifted():
    frozen = FrozenLinearModel(
        classes=("drone", "bird"),
        feature_names=("speed_mean_mps",),
        medians=(0.0, 0.0, 0.0),  # three columns for a two-column vector
        mean=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        coef=((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
        intercept=(0.0, 0.0),
    )
    with pytest.raises(ValueError, match="diverged"):
        frozen.predict_proba({"speed_mean_mps": 5.0})


def test_min_observations_must_be_positive():
    with pytest.raises(ValueError, match="min_observations"):
        OnlineRadarClassifier(_Spy(), arm="baseline", min_observations=0, experiment_id="E")
