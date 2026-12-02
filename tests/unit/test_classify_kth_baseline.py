"""Unit tests for the real-trained KTH drone/bird baseline (T-6-13).

These run without the dataset: the feature tables are synthetic, so the tests
exercise the metric, aggregation, control and guard logic rather than the KTH
file. The one real-data test is marked and skips cleanly without the cache.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.classify import kth_baseline as kb
from airews.classify.kth_features import (
    CLASS_NAMES,
    FEATURE_NAMES,
    FeatureTable,
    KthFeatureError,
    class_index_for_raw_label,
    extract_split,
    inject_noise,
    load_feature_table,
    segment_level_power,
    subsample_per_recording,
)

N_FEATURES = len(FEATURE_NAMES)


def make_table(
    spec: list[tuple[int, int, int]],
    *,
    rng: np.random.Generator | None = None,
    separable: bool = True,
    raw_labels: dict[int, str] | None = None,
    mixed: set[int] | None = None,
) -> FeatureTable:
    """`spec` is a list of `(recording_id, class, n_segments)`."""
    rng = rng or np.random.default_rng(0)
    xs, ys, rids, sidx, raws, mix = [], [], [], [], [], []
    for rid, cls, n in spec:
        x = rng.normal(0.0, 1.0, (n, N_FEATURES))
        if separable:
            # feature 0 carries the class, with a margin.
            x[:, 0] = cls * 10.0 + rng.normal(0.0, 0.5, n)
        xs.append(x)
        ys.append(np.full(n, cls, dtype=np.int8))
        rids.append(np.full(n, rid, dtype=np.int32))
        sidx.append(np.arange(n, dtype=np.int32))
        label = (raw_labels or {}).get(rid, "D1" if cls == 1 else "seagull")
        raws.append(np.array([label] * n, dtype=object))
        mix.append(np.full(n, rid in (mixed or set()), dtype=bool))
    return FeatureTable(
        x=np.vstack(xs),
        y=np.concatenate(ys),
        recording_id=np.concatenate(rids),
        segment_idx=np.concatenate(sidx),
        raw_label=np.concatenate(raws),
        mixed_species=np.concatenate(mix),
    )


# --------------------------------------------------------------------------- #
# Label map and ADR-002 refusals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("D1", 1),
        ("D6", 1),
        ("seagull", 0),
        ("black-headed gull", 0),
        ("pigeon", 0),
        ("raven", 0),
        ("heron", 0),
        ("seagull and black-headed gull", 0),
    ],
)
def test_label_map_follows_adr_002(raw: str, expected: int) -> None:
    assert class_index_for_raw_label(raw) == expected
    assert CLASS_NAMES[expected] in ("bird", "drone")


@pytest.mark.parametrize("raw", ["human_walk", "human_run", "CR"])
def test_non_classifier_labels_are_refused_not_mapped(raw: str) -> None:
    """Human (frozen OOD) and CR (calibration) must never reach the model."""
    with pytest.raises(KthFeatureError, match="no classifier class"):
        class_index_for_raw_label(raw)


def test_unknown_label_raises() -> None:
    with pytest.raises(Exception, match="label map"):
        class_index_for_raw_label("quadcopter")


# --------------------------------------------------------------------------- #
# Rule 11: the test split is not reachable from this module
# --------------------------------------------------------------------------- #


def test_extract_split_refuses_the_test_split() -> None:
    with pytest.raises(KthFeatureError, match="rule 11"):
        extract_split("test")


def test_extract_split_refuses_an_unknown_split_name() -> None:
    from airews.eval.kth_split import KthSplitError

    with pytest.raises((KthSplitError, KthFeatureError)):
        extract_split("ood")


def test_the_baseline_module_never_names_the_test_split() -> None:
    """A grep-level guard: no literal "test" split request in either module."""
    from pathlib import Path

    import airews.classify.kth_baseline as mod
    import airews.classify.kth_features as fmod

    for module in (mod, fmod):
        src = Path(module.__file__).read_text(encoding="utf-8")
        assert 'load_kth_split("test")' not in src
        assert "load_kth_split('test')" not in src


# --------------------------------------------------------------------------- #
# FeatureTable
# --------------------------------------------------------------------------- #


def test_table_rejects_a_wrong_feature_count() -> None:
    with pytest.raises(ValueError, match="expected"):
        FeatureTable(
            x=np.zeros((3, 4)),
            y=np.zeros(3, dtype=np.int8),
            recording_id=np.zeros(3, dtype=np.int32),
            segment_idx=np.arange(3, dtype=np.int32),
            raw_label=np.array(["D1"] * 3, dtype=object),
            mixed_species=np.zeros(3, dtype=bool),
        )


def test_table_rejects_non_finite_features() -> None:
    t = make_table([(1, 1, 3)])
    x = t.x.copy()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        FeatureTable(
            x=x,
            y=t.y,
            recording_id=t.recording_id,
            segment_idx=t.segment_idx,
            raw_label=t.raw_label,
            mixed_species=t.mixed_species,
        )


def test_label_of_recording_rejects_a_mixed_recording() -> None:
    t = make_table([(1, 1, 4)])
    y = t.y.copy()
    y[0] = 0
    bad = FeatureTable(
        x=t.x,
        y=y,
        recording_id=t.recording_id,
        segment_idx=t.segment_idx,
        raw_label=t.raw_label,
        mixed_species=t.mixed_species,
    )
    with pytest.raises(ValueError, match="more than one class"):
        bad.label_of_recording()


def test_select_only_and_without_recordings() -> None:
    t = make_table([(1, 1, 5), (2, 0, 7), (3, 0, 2)])
    assert t.recordings == (1, 2, 3)
    assert t.only_recordings([2]).recordings == (2,)
    assert len(t.only_recordings([2])) == 7
    assert t.without_recordings([2]).recordings == (1, 3)
    assert t.class_counts() == {"bird": 9, "drone": 5}
    assert t.recording_class_counts() == {"bird": 2, "drone": 1}


def test_table_round_trips_through_npz(tmp_path) -> None:
    t = make_table([(1, 1, 5), (2, 0, 3)], mixed={2})
    t.meta["split"] = "train"
    back = load_feature_table(t.save(tmp_path / "t.npz"))
    assert np.allclose(back.x, t.x)
    assert np.array_equal(back.y, t.y)
    assert np.array_equal(back.recording_id, t.recording_id)
    assert list(back.raw_label) == list(t.raw_label)
    assert np.array_equal(back.mixed_species, t.mixed_species)
    assert back.meta["split"] == "train"
    assert back.feature_names == FEATURE_NAMES


# --------------------------------------------------------------------------- #
# Per-recording subsample
# --------------------------------------------------------------------------- #


def test_subsample_caps_every_recording_and_keeps_them_all() -> None:
    t = make_table([(1, 1, 500), (2, 0, 30), (3, 1, 200)])
    s = subsample_per_recording(t, 100)
    assert s.recordings == (1, 2, 3)  # no recording is dropped
    counts = {r: int(np.sum(s.recording_id == r)) for r in s.recordings}
    assert counts == {1: 100, 2: 30, 3: 100}
    assert s.meta["subsample_per_recording"] == 100


def test_subsample_is_deterministic_and_rng_free() -> None:
    t = make_table([(1, 1, 500)])
    a = subsample_per_recording(t, 50)
    b = subsample_per_recording(t, 50)
    assert np.array_equal(a.segment_idx, b.segment_idx)
    # evenly strided: first and last segment of the recording are kept
    assert a.segment_idx[0] == 0
    assert a.segment_idx[-1] == 499


def test_subsample_with_non_positive_cap_is_a_no_op() -> None:
    t = make_table([(1, 1, 20)])
    assert len(subsample_per_recording(t, 0)) == 20


# --------------------------------------------------------------------------- #
# Noise injection (SNR sweep)
# --------------------------------------------------------------------------- #


def test_inject_noise_adds_the_requested_power() -> None:
    rng = np.random.default_rng(5)
    data = (rng.normal(size=(5, 256)) + 1j * rng.normal(size=(5, 256))).astype(
        np.complex128
    )
    level = segment_level_power(data, (2,))
    out, report = inject_noise(data, 10.0, np.random.default_rng(1), range_cells=(2,))
    assert report["added_power"] == pytest.approx(level * 10.0)
    added = out - data
    measured = float(np.mean(np.abs(added) ** 2))
    assert measured == pytest.approx(report["added_power"], rel=0.1)


def test_inject_noise_is_reproducible_from_its_generator() -> None:
    rng = np.random.default_rng(5)
    data = (rng.normal(size=(5, 256)) + 1j * rng.normal(size=(5, 256))).astype(
        np.complex128
    )
    a, _ = inject_noise(data, 3.0, np.random.default_rng(77))
    b, _ = inject_noise(data, 3.0, np.random.default_rng(77))
    c, _ = inject_noise(data, 3.0, np.random.default_rng(78))
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_inject_noise_never_consumes_the_global_rng() -> None:
    """CLAUDE.md rule 5: explicit generators only."""
    rng = np.random.default_rng(5)
    data = (rng.normal(size=(5, 256)) + 1j * rng.normal(size=(5, 256))).astype(
        np.complex128
    )
    before = np.random.get_state()[1][:5].copy()  # noqa: NPY002 - reading, not seeding
    inject_noise(data, 1.0, np.random.default_rng(3))
    after = np.random.get_state()[1][:5]  # noqa: NPY002
    assert np.array_equal(before, after)


def test_inject_noise_refuses_real_input() -> None:
    with pytest.raises(ValueError, match="complex"):
        inject_noise(np.zeros((5, 256)), 1.0, np.random.default_rng(0))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_segment_metrics_against_a_hand_computed_confusion() -> None:
    # 4 bird (3 right), 6 drone (3 right)
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    m = kb.segment_metrics(y_true, y_pred)
    assert m["confusion_matrix"] == [[3, 1], [3, 3]]
    assert m["per_class"]["bird"]["recall"] == pytest.approx(3 / 4)
    assert m["per_class"]["bird"]["precision"] == pytest.approx(3 / 6)
    assert m["per_class"]["drone"]["recall"] == pytest.approx(3 / 6)
    assert m["per_class"]["drone"]["precision"] == pytest.approx(3 / 4)
    f1_bird = 2 * (3 / 6) * (3 / 4) / ((3 / 6) + (3 / 4))
    f1_drone = 2 * (3 / 4) * (3 / 6) / ((3 / 4) + (3 / 6))
    assert m["macro_f1"] == pytest.approx((f1_bird + f1_drone) / 2)
    assert m["balanced_accuracy"] == pytest.approx((3 / 4 + 3 / 6) / 2)
    assert m["accuracy"] == pytest.approx(6 / 10)


def test_confusion_is_additive_over_recordings() -> None:
    """What the fast bootstrap relies on: matrices sum, metrics do not."""
    t = make_table([(1, 1, 30), (2, 0, 20), (3, 1, 10)])
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 2, len(t))
    total = kb.confusion(t.y, pred)
    parts = sum(
        kb.confusion(t.y[t.recording_id == r], pred[t.recording_id == r])
        for r in t.recordings
    )
    assert np.array_equal(total, parts)
    assert kb.metrics_from_confusion(total) == kb.segment_metrics(t.y, pred)


def test_confusion_rejects_out_of_range_labels() -> None:
    with pytest.raises(ValueError, match="labels must be"):
        kb.confusion(np.array([0, 1, 2]), np.array([0, 1, 1]))


def test_a_class_with_no_support_is_none_not_zero() -> None:
    """An absent class must not silently drag macro-F1 down (T-6-11 issue 1)."""
    m = kb.segment_metrics(np.ones(5, dtype=int), np.ones(5, dtype=int))
    assert m["per_class"]["bird"]["support"] == 0
    assert m["per_class"]["bird"]["f1"] is None
    assert m["macro_f1"] == pytest.approx(1.0)


def test_macro_f1_punishes_the_majority_predictor() -> None:
    """The point of the headline metric: accuracy looks good, macro-F1 does not."""
    y_true = np.array([1] * 95 + [0] * 5)
    y_pred = np.ones(100, dtype=int)
    m = kb.segment_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.95)
    assert m["macro_f1"] < 0.5
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_recording_scores_aggregates_per_recording_not_per_segment() -> None:
    t = make_table([(1, 1, 100), (2, 0, 4)])
    # Every drone segment is called bird except a confident few; the long
    # recording must still count as exactly one unit.
    p = np.where(t.recording_id == 1, 0.9, 0.1)
    rec = kb.recording_scores(t, p)
    assert rec["recording_ids"] == [1, 2]
    assert rec["n_segments"] == [100, 4]
    assert list(rec["y_true"]) == [1, 0]
    assert list(rec["y_pred_mean_proba"]) == [1, 0]
    assert list(rec["y_pred_majority_vote"]) == [1, 0]


def test_mean_proba_and_majority_vote_can_disagree() -> None:
    t = make_table([(1, 1, 4)])
    # three segments just below the threshold, one very high: the mean says
    # drone, the vote says bird.
    p = np.array([0.45, 0.45, 0.45, 1.0])
    rec = kb.recording_scores(t, p)
    assert rec["y_pred_mean_proba"][0] == 1
    assert rec["y_pred_majority_vote"][0] == 0


def test_recording_scores_rejects_a_wrong_length_probability_vector() -> None:
    t = make_table([(1, 1, 4)])
    with pytest.raises(ValueError, match="expected"):
        kb.recording_scores(t, np.zeros(3))


def test_ece_is_near_zero_for_a_calibrated_predictor() -> None:
    rng = np.random.default_rng(42)
    p = rng.uniform(0.0, 1.0, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    out = kb.expected_calibration_error(y, p)
    assert out["ece"] < 0.02


def test_ece_is_near_one_for_a_confidently_wrong_predictor() -> None:
    y = np.array([0] * 100 + [1] * 100)
    p = np.array([1.0] * 100 + [0.0] * 100)
    out = kb.expected_calibration_error(y, p)
    assert out["ece"] == pytest.approx(1.0)
    assert out["accuracy"] == 0.0


def test_ece_bins_account_for_every_sample() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(size=500)
    y = rng.integers(0, 2, 500)
    out = kb.expected_calibration_error(y, p, n_bins=8)
    assert sum(b["n"] for b in out["bins"]) == 500


# --------------------------------------------------------------------------- #
# Bootstrap: the resampling unit is the recording
# --------------------------------------------------------------------------- #


def test_bootstrap_point_estimate_matches_the_full_sample_metric() -> None:
    t = make_table([(1, 1, 50), (2, 0, 40), (3, 1, 30), (4, 0, 20)])
    pred = t.y.copy()
    point, lo, hi = kb.bootstrap_recording_ci(
        t, pred, np.random.default_rng(0), n_resamples=200
    )
    assert point == pytest.approx(1.0)
    assert lo <= point <= hi


def test_bootstrap_over_recordings_is_wider_than_over_segments() -> None:
    """The reason T-6-11 insisted on it: one bad recording moves the metric.

    Here one of four recordings is entirely misclassified. Resampling
    recordings must produce a CI that is wide (the bad recording is sometimes
    drawn 0 times, sometimes twice); a segment-level bootstrap would be
    narrow. We compare against a segment-level bootstrap computed inline.
    """
    t = make_table([(1, 1, 200), (2, 0, 200), (3, 1, 200), (4, 0, 200)])
    pred = t.y.copy()
    pred[t.recording_id == 4] = 1  # recording 4 fully wrong
    _, lo_rec, hi_rec = kb.bootstrap_recording_ci(
        t, pred, np.random.default_rng(0), n_resamples=400
    )
    rng = np.random.default_rng(0)
    seg_widths = []
    for _ in range(400):
        idx = rng.integers(0, len(t), len(t))
        seg_widths.append(
            kb.segment_metrics(t.y[idx], pred[idx])["macro_f1"]
        )
    lo_seg, hi_seg = np.quantile(seg_widths, [0.025, 0.975])
    assert (hi_rec - lo_rec) > 5 * (hi_seg - lo_seg)


def test_bootstrap_is_reproducible_and_leaves_the_global_rng_alone() -> None:
    t = make_table([(1, 1, 20), (2, 0, 20), (3, 1, 20)])
    pred = t.y.copy()
    before = np.random.get_state()[1][:5].copy()  # noqa: NPY002
    a = kb.bootstrap_recording_ci(t, pred, np.random.default_rng(7), n_resamples=100)
    b = kb.bootstrap_recording_ci(t, pred, np.random.default_rng(7), n_resamples=100)
    after = np.random.get_state()[1][:5]  # noqa: NPY002
    assert a == b
    assert np.array_equal(before, after)


def test_recording_level_bootstrap_needs_recording_predictions() -> None:
    t = make_table([(1, 1, 5), (2, 0, 5)])
    with pytest.raises(ValueError, match="recording_pred"):
        kb.bootstrap_recording_ci(
            t, t.y, np.random.default_rng(0), level="recording"
        )


# --------------------------------------------------------------------------- #
# Trivial baselines
# --------------------------------------------------------------------------- #


def test_majority_classifier_predicts_the_training_majority() -> None:
    t = make_table([(1, 1, 90), (2, 0, 10)])
    m = kb.MajorityClassifier().fit(t.x, t.y)
    assert m.majority_ == 1
    assert np.all(m.predict(t.x) == 1)
    assert m.predict_proba(t.x)[0, 1] == pytest.approx(0.9)
    metrics = kb.segment_metrics(t.y, m.predict(t.x))
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)


def test_single_feature_threshold_finds_the_separating_feature() -> None:
    t = make_table([(1, 1, 50), (2, 0, 50)], separable=True)
    m = kb.SingleFeatureThreshold().fit(t.x, t.y)
    assert m.feature_name_ == FEATURE_NAMES[0]
    assert m.train_balanced_accuracy_ > 0.95
    assert kb.segment_metrics(t.y, m.predict(t.x))["macro_f1"] > 0.95
    assert m.ranking_[0]["feature"] == FEATURE_NAMES[0]
    assert len(m.ranking_) == N_FEATURES


def test_single_feature_threshold_uses_balanced_accuracy_not_accuracy() -> None:
    """On a 19:1 table a plain-accuracy search would just predict drone."""
    t = make_table([(1, 1, 950), (2, 0, 50)], separable=True)
    m = kb.SingleFeatureThreshold().fit(t.x, t.y)
    pred = m.predict(t.x)
    assert kb.segment_metrics(t.y, pred)["per_class"]["bird"]["recall"] > 0.9


def test_single_feature_probabilities_are_empirical_rates() -> None:
    t = make_table([(1, 1, 50), (2, 0, 50)], separable=True)
    m = kb.SingleFeatureThreshold().fit(t.x, t.y)
    proba = m.predict_proba(t.x)
    assert proba.shape == (100, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_unfitted_estimators_raise() -> None:
    with pytest.raises(RuntimeError):
        kb.MajorityClassifier().predict(np.zeros((2, N_FEATURES)))
    with pytest.raises(RuntimeError):
        kb.SingleFeatureThreshold().predict(np.zeros((2, N_FEATURES)))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def test_build_model_knows_its_names_and_refuses_others() -> None:
    for name in kb.MODEL_NAMES:
        assert kb.build_model(name, 0) is not None
    with pytest.raises(ValueError, match="unknown model"):
        kb.build_model("transformer", 0)


def test_a_fitted_pipeline_scales_inside_itself() -> None:
    """The scaler must be fitted on train only, i.e. live inside the model."""
    t = make_table([(r, r % 2, 60) for r in range(1, 11)])
    model = kb.build_model("logreg", 1, calibrate=False)
    model.fit(t.x, t.y)
    assert "scaler" in dict(model.named_steps)
    p = kb.drone_probability(model, t.x)
    assert p.shape == (len(t),)
    assert kb.segment_metrics(t.y, (p >= 0.5).astype(int))["macro_f1"] > 0.9


def test_calibrated_model_fits_with_recording_groups() -> None:
    t = make_table([(r, r % 2, 60) for r in range(1, 11)])
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    p = kb.drone_probability(model, t.x)
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_calibration_folds_never_split_a_recording() -> None:
    """The grouping is the point: no recording may appear in two folds."""
    t = make_table([(r, r % 2, 60) for r in range(1, 11)])
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    assert len(model.folds_) == 5
    for train_idx, test_idx in model.folds_:
        train_recs = set(t.recording_id[train_idx].tolist())
        test_recs = set(t.recording_id[test_idx].tolist())
        assert not (train_recs & test_recs)
    seen = [set(t.recording_id[te].tolist()) for _, te in model.folds_]
    assert set().union(*seen) == set(t.recordings)


def test_calibration_caps_n_splits_at_the_recording_count() -> None:
    t = make_table([(1, 1, 40), (2, 0, 40), (3, 1, 40), (4, 0, 40)])
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    assert len(model.folds_) == 4  # 4 recordings, so 4 folds, not 5
    for train_idx, _ in model.folds_:
        assert np.unique(t.y[train_idx]).size == 2


def test_calibration_refuses_a_partition_it_cannot_fold() -> None:
    t = make_table([(1, 1, 40), (2, 1, 40), (3, 0, 40)])
    with pytest.raises(ValueError, match="calibration folds"):
        kb.fit_model(kb.build_model("logreg", 1), t)


def test_every_calibration_fold_keeps_both_classes_in_training() -> None:
    """A 15:1-like imbalance must not produce a single-class training fold."""
    spec = [(r, 1, 300) for r in range(1, 12)] + [(r, 0, 20) for r in range(20, 28)]
    t = make_table(spec)
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    for train_idx, _ in model.folds_:
        assert np.unique(t.y[train_idx]).size == 2


def test_drone_probability_reads_the_class_1_column() -> None:
    t = make_table([(r, 1 - r % 2, 40) for r in range(1, 9)])
    model = kb.build_model("logreg", 1, calibrate=False).fit(t.x, t.y)
    p = kb.drone_probability(model, t.x)
    # drone rows must score higher than bird rows
    assert p[t.y == 1].mean() > p[t.y == 0].mean()


def test_evaluate_reports_both_levels_and_a_recording_resampled_ci() -> None:
    t = make_table([(r, r % 2, 60) for r in range(1, 11)])
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    ev = kb.evaluate("logreg", model, t, np.random.default_rng(0), n_resamples=100)
    d = ev.as_dict()
    assert d["segment"]["n"] == len(t)
    assert d["recording_mean_proba"]["n"] == len(t.recordings)
    assert d["confidence_intervals"]["segment_macro_f1"]["resample_unit"] == "recording"
    assert d["confidence_intervals"]["recording_macro_f1"]["n_recordings"] == 10
    assert 0.0 <= d["calibration"]["ece"] <= 1.0


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #


def test_label_shuffle_relabels_whole_recordings() -> None:
    t = make_table([(r, r % 2, 30) for r in range(1, 11)])
    s = kb.label_shuffle(t, np.random.default_rng(3))
    # every recording still carries exactly one label
    labels = s.label_of_recording()
    assert len(labels) == 10
    # the class balance is preserved (a permutation, not a resample)
    assert s.class_counts()["drone"] + s.class_counts()["bird"] == len(t)
    assert sum(labels.values()) == sum(t.label_of_recording().values())
    assert s.meta["label_shuffle"]["unit"] == "recording"


def test_label_shuffle_actually_changes_labels_and_is_reproducible() -> None:
    t = make_table([(r, r % 2, 30) for r in range(1, 21)])
    a = kb.label_shuffle(t, np.random.default_rng(11))
    b = kb.label_shuffle(t, np.random.default_rng(11))
    assert np.array_equal(a.y, b.y)
    assert a.meta["label_shuffle"]["n_recordings_relabelled"] > 0


def test_label_shuffle_destroys_a_perfectly_separable_signal() -> None:
    """The control's whole purpose: after shuffling, the model cannot win."""
    train = make_table([(r, r % 2, 40) for r in range(1, 21)], separable=True)
    val = make_table([(r, r % 2, 40) for r in range(100, 112)], separable=True)
    clean = kb.fit_model(kb.build_model("logreg", 1), train)
    assert kb.evaluate(
        "clean", clean, val, np.random.default_rng(0), with_ci=False
    ).segment["macro_f1"] > 0.95
    shuffled = kb.fit_model(
        kb.build_model("logreg", 1), kb.label_shuffle(train, np.random.default_rng(2))
    )
    ev = kb.evaluate("shuffled", shuffled, val, np.random.default_rng(0), with_ci=False)
    assert ev.segment["balanced_accuracy"] < 0.75


def test_drone_types_in_lists_only_drone_recordings() -> None:
    t = make_table(
        [(1, 1, 10), (2, 1, 10), (3, 0, 10)],
        raw_labels={1: "D1", 2: "D2", 3: "seagull"},
    )
    assert kb.drone_types_in(t) == {"D1": [1], "D2": [2]}


def test_mixed_species_recordings_are_found_from_the_flag() -> None:
    t = make_table([(1, 0, 10), (2, 0, 10), (3, 1, 10)], mixed={2})
    assert kb.mixed_species_recordings(t) == [2]


def test_summarise_table_counts_recordings_and_segments_separately() -> None:
    t = make_table(
        [(1, 1, 1000), (2, 0, 50), (3, 0, 50)],
        raw_labels={1: "D6", 2: "seagull", 3: "heron"},
    )
    s = kb.summarise_table(t)
    assert s["n_segments"] == 1100
    assert s["n_recordings"] == 3
    assert s["segments_by_class"] == {"bird": 100, "drone": 1000}
    assert s["recordings_by_class"] == {"bird": 2, "drone": 1}
    assert s["recordings_by_raw_label"] == {"D6": 1, "heron": 1, "seagull": 1}


def test_feature_summary_flags_a_constant_feature() -> None:
    t = make_table([(1, 1, 20), (2, 0, 20)])
    x = t.x.copy()
    x[:, 6] = 0.0  # sideband_extent_hz, T-6-12's flagged feature
    flat = FeatureTable(
        x=x,
        y=t.y,
        recording_id=t.recording_id,
        segment_idx=t.segment_idx,
        raw_label=t.raw_label,
        mixed_species=t.mixed_species,
    )
    rows = {r["feature"]: r for r in kb.feature_summary(flat)}
    assert rows["sideband_extent_hz"]["constant"] is True
    assert rows["sideband_extent_hz"]["zero_fraction"] == 1.0
    assert rows["peak_excess_db"]["constant"] is False


def test_permutation_importance_blames_the_informative_feature() -> None:
    t = make_table([(r, r % 2, 40) for r in range(1, 13)], separable=True)
    model = kb.fit_model(kb.build_model("logreg", 1), t)
    imp = kb.permutation_importance_macro_f1(
        model, t, np.random.default_rng(0), n_repeats=2
    )
    assert imp[0]["feature"] == FEATURE_NAMES[0]
    assert imp[0]["macro_f1_drop_mean"] > 0.1


def test_cpu_latency_reports_both_batch_modes() -> None:
    t = make_table([(1, 1, 60), (2, 0, 60)])
    model = kb.build_model("logreg", 1, calibrate=False).fit(t.x, t.y)
    out = kb.cpu_latency(model, t.x, n=20)
    assert out["n_samples"] == 20
    assert out["ms_per_sample_batch1"] > 0
    assert out["ms_per_sample_batched"] > 0


def test_pure_noise_table_is_rng_driven_and_reproducible() -> None:
    a = kb.pure_noise_table(3, np.random.default_rng(4))
    b = kb.pure_noise_table(3, np.random.default_rng(4))
    assert np.allclose(a.x, b.x)
    assert len(a) == 3
    assert np.all(a.recording_id == -1)


# --------------------------------------------------------------------------- #
# Real data (skips without the KTH cache)
# --------------------------------------------------------------------------- #


def _cache_available() -> bool:
    try:
        from airews.data.kth import cache_dir_for, load_index, resolve_data_root

        load_index(cache_dir_for(resolve_data_root()))
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cache_available(), reason="KTH cache not present")
def test_real_validation_recording_yields_finite_features() -> None:
    from airews.classify.kth_features import extract_recording
    from airews.eval.kth_split import load_kth_split

    rid = load_kth_split("val")[0]
    t = extract_recording(rid)
    assert len(t) > 0
    assert np.all(np.isfinite(t.x))
    assert t.recordings == (rid,)
    assert len(set(t.y.tolist())) == 1
