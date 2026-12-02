"""Handcrafted-feature drone/bird baseline on the real KTH recordings (T-6-13).

This is the **deliverable** classifier of Step 1K's real-trained arm (ADR-006
Section 4a; CLAUDE.md rule 9 makes it the bar a learned model must clear). It
consumes T-6-12's 15 handcrafted features through
`airews.classify.kth_features.FeatureTable` and produces calibrated
probabilities per segment plus a per-recording decision.

Why both kinds of metric exist here
-----------------------------------
A KTH recording is one pass of one target, so its segments are strongly
correlated: validation holds 10,109 segments but only 15 independent targets,
and only 630 of those segments are bird (8 passes). A per-segment number is
therefore not a per-target number, and a segment-level confidence interval is
far too narrow. Every function in this module is explicit about which it
reports, and `bootstrap_recording_ci` resamples **recordings**.

Assumptions
-----------
[A] Class encoding `0 = bird`, `1 = drone` (`kth_features.CLASS_NAMES`).
[A] Headline metric is macro-F1 (equivalently reported with balanced
    accuracy), never plain accuracy: the segment imbalance is about 15:1 on
    train and 15:1 on validation, so accuracy is dominated by drone segments.
[A] Per-recording decision rule: the mean of the per-segment drone
    probabilities over the recording's segments, thresholded at
    `DECISION_THRESHOLD`. The majority-vote rule is computed alongside and
    reported, so the choice is visible rather than implicit.
[A] `DECISION_THRESHOLD = 0.5`. It is *not* tuned: thresholds would have to
    be chosen on validation and frozen (rule 11), and 0.5 is what calibration
    is for. The validation sweep of the threshold is reported as a diagnostic
    only, and the frozen configuration keeps 0.5.
[A] Features are standardised with a scaler fitted on **train only**.
[A] Class weights are `balanced` wherever the estimator supports it, instead
    of resampling: T-6-21 measured that a balanced sampler did not help the
    visual classifier, and class weights keep every segment visible.
[A] Probability calibration is `CalibratedClassifierCV` over
    `StratifiedGroupKFold(5)` folds grouped by `recording_id`, fitted inside
    train. Grouping by recording is what keeps the calibration fold from
    seeing segments of a recording it calibrates on.

Rule 5: every stochastic entry point takes an explicit
`numpy.random.Generator` or an integer seed that is logged; nothing in this
module touches a global RNG.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from airews.classify.kth_features import CLASS_NAMES, FEATURE_NAMES, FeatureTable
from airews.eval.metrics import bootstrap_ci

__all__ = [
    "DECISION_THRESHOLD",
    "MODEL_NAMES",
    "GroupCalibratedClassifier",
    "MajorityClassifier",
    "SingleFeatureThreshold",
    "bootstrap_recording_ci",
    "build_model",
    "evaluate",
    "expected_calibration_error",
    "label_shuffle",
    "metrics_from_confusion",
    "recording_scores",
    "segment_metrics",
]

#: [A] Not tuned; see the module notes.
DECISION_THRESHOLD = 0.5

MODEL_NAMES: tuple[str, ...] = (
    "majority",
    "single_feature",
    "logreg",
    "linear_svm",
    "rbf_svm",
    "random_forest",
    "hist_gb",
)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """`(2, 2)` counts, rows = true class, columns = predicted class.

    Vectorised with `bincount` rather than a Python loop: the recording-level
    bootstrap calls this 2,000 times per statistic over ~10,000 pooled
    segments, and the loop version made one model's evaluation take minutes.
    """
    k = len(CLASS_NAMES)
    t = np.asarray(y_true, dtype=np.intp).ravel()
    p = np.asarray(y_pred, dtype=np.intp).ravel()
    if t.shape != p.shape:
        raise ValueError(f"y_true {t.shape} and y_pred {p.shape} differ in length")
    if t.size and (t.min() < 0 or t.max() >= k or p.min() < 0 or p.max() >= k):
        raise ValueError(f"labels must be in 0..{k - 1} ({CLASS_NAMES})")
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k).astype(np.int64)


def segment_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Macro-F1, balanced accuracy, accuracy and per-class P/R/F1.

    Implemented from the confusion matrix (not sklearn) only so that a class
    with zero support is reported as `None` rather than silently as 0.0, which
    would drag macro-F1 down for a class the split does not contain.
    """
    return metrics_from_confusion(confusion(y_true, y_pred))


def metrics_from_confusion(m: np.ndarray) -> dict[str, Any]:
    """The same metrics straight from a confusion matrix.

    Separate from `segment_metrics` because a confusion matrix is **additive
    over recordings**: the recording-level bootstrap sums the per-recording
    matrices of a resample instead of re-pooling tens of thousands of labels,
    which is what makes 2,000 resamples affordable.
    """
    m = np.asarray(m)
    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    for i, name in enumerate(CLASS_NAMES):
        tp = int(m[i, i])
        support = int(m[i].sum())
        predicted = int(m[:, i].sum())
        precision = tp / predicted if predicted else None
        recall = tp / support if support else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        elif support == 0:
            f1 = None
        else:
            f1 = 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": predicted,
        }
        if f1 is not None:
            f1s.append(f1)
        if recall is not None:
            recalls.append(recall)
    total = int(m.sum())
    return {
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "accuracy": float(np.trace(m) / total) if total else None,
        "per_class": per_class,
        "confusion_matrix": m.tolist(),
        "confusion_matrix_axes": {
            "rows": "true " + "/".join(CLASS_NAMES),
            "cols": "predicted " + "/".join(CLASS_NAMES),
        },
        "n": total,
    }


def recording_scores(
    table: FeatureTable,
    drone_proba: np.ndarray,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate per-segment probabilities to one decision per recording.

    Returns the per-recording truth, the mean-probability decision, the
    majority-vote decision and the mean probability itself, all ordered by
    recording id.
    """
    drone_proba = np.asarray(drone_proba, dtype=float)
    if drone_proba.shape != (len(table),):
        raise ValueError(
            f"drone_proba has shape {drone_proba.shape}, expected {(len(table),)}"
        )
    truth = table.label_of_recording()
    ids = table.recordings
    mean_p, vote, y_true, n_seg = [], [], [], []
    for rid in ids:
        sel = table.recording_id == rid
        p = drone_proba[sel]
        mean_p.append(float(p.mean()))
        vote.append(int(np.mean(p >= threshold) >= 0.5))
        y_true.append(truth[rid])
        n_seg.append(int(sel.sum()))
    return {
        "recording_ids": list(ids),
        "y_true": np.array(y_true, dtype=np.int8),
        "mean_proba": np.array(mean_p, dtype=float),
        "y_pred_mean_proba": (np.array(mean_p) >= threshold).astype(np.int8),
        "y_pred_majority_vote": np.array(vote, dtype=np.int8),
        "n_segments": n_seg,
    }


def expected_calibration_error(
    y_true: np.ndarray, drone_proba: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    """ECE of the predicted-class confidence, plus the reliability bins.

    Binary problem: confidence is `max(p, 1 - p)` for the predicted class and
    the bin's accuracy is the fraction of correct predictions in it. This is
    the standard equal-width-bin ECE (SC4 target 0.05).
    """
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(drone_proba, dtype=float)
    if p.shape != y_true.shape:
        raise ValueError("y_true and drone_proba must have the same shape")
    if y_true.size == 0:
        raise ValueError("no samples")
    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1.0 - p)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo) & (conf <= hi)
        k = int(sel.sum())
        if k == 0:
            bins.append(
                {"lo": float(lo), "hi": float(hi), "n": 0, "confidence": None, "accuracy": None}
            )
            continue
        c = float(conf[sel].mean())
        a = float(correct[sel].mean())
        ece += k / conf.size * abs(a - c)
        bins.append(
            {"lo": float(lo), "hi": float(hi), "n": k, "confidence": c, "accuracy": a}
        )
    return {
        "ece": float(ece),
        "n_bins": n_bins,
        "bins": bins,
        "mean_confidence": float(conf.mean()),
        "accuracy": float(correct.mean()),
    }


def bootstrap_recording_ci(
    table: FeatureTable,
    y_pred_segment: np.ndarray,
    rng: np.random.Generator,
    *,
    statistic: str = "macro_f1",
    level: str = "segment",
    n_resamples: int = 2000,
    recording_pred: np.ndarray | None = None,
) -> tuple[float | None, float, float]:
    """`(point, lo, hi)` for a metric, resampling **recordings** with replacement.

    `level="segment"` pools the segments of the resampled recordings and
    recomputes the segment-level metric; `level="recording"` recomputes the
    recording-level metric from `recording_pred` (required then). Either way
    the resampling unit is the recording, because that is the independent
    unit (T-6-11 open issue 2). `eval.metrics.bootstrap_ci` does the
    resampling, with the recording **index** as the value array.
    """
    ids = np.array(table.recordings)
    truth = table.label_of_recording()
    per_rec_true = np.array([truth[int(r)] for r in ids], dtype=np.int8)
    if level == "recording" and recording_pred is None:
        raise ValueError("level='recording' needs recording_pred")

    # One confusion matrix per recording; a resample is their sum.
    k = len(CLASS_NAMES)
    per_recording = np.empty((ids.size, k, k), dtype=np.int64)
    for i, rid in enumerate(ids):
        if level == "recording":
            assert recording_pred is not None
            per_recording[i] = confusion(
                per_rec_true[i : i + 1], np.asarray(recording_pred)[i : i + 1]
            )
        else:
            sel = table.recording_id == rid
            per_recording[i] = confusion(
                table.y[sel], np.asarray(y_pred_segment)[sel]
            )

    def stat(index_sample: np.ndarray) -> float:
        idx = index_sample.astype(int)
        value = metrics_from_confusion(per_recording[idx].sum(axis=0))[statistic]
        return float("nan") if value is None else float(value)

    point, lo, hi = bootstrap_ci(
        np.arange(len(ids), dtype=float),
        rng,
        statistic=stat,
        n_resamples=n_resamples,
    )
    return (None if math.isnan(point) else point), lo, hi


# --------------------------------------------------------------------------- #
# Trivial baselines
# --------------------------------------------------------------------------- #


class MajorityClassifier:
    """Predicts the most frequent training class for everything.

    The floor every other row of the baseline table has to clear. Its
    `predict_proba` is the training class prior, so it also has an ECE.
    """

    def __init__(self) -> None:
        self.prior_: np.ndarray | None = None
        self.majority_: int | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> MajorityClassifier:
        counts = np.array([np.sum(y == i) for i in range(len(CLASS_NAMES))], float)
        self.prior_ = counts / counts.sum()
        self.majority_ = int(np.argmax(counts))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.prior_ is None:
            raise RuntimeError("not fitted")
        return np.tile(self.prior_, (np.asarray(x).shape[0], 1))

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.majority_ is None:
            raise RuntimeError("not fitted")
        return np.full(np.asarray(x).shape[0], self.majority_, dtype=np.int8)


class SingleFeatureThreshold:
    """Best single feature with a threshold, chosen on the training split.

    The honest "could one number have done this?" baseline. The search is over
    every feature, both polarities, and the candidate thresholds are the
    midpoints of 64 quantiles of the training values; the winner maximises
    **balanced accuracy** on train (not accuracy, which the 15:1 imbalance
    would win by predicting drone). `predict_proba` reports the empirical
    training class rate on each side of the threshold, so the baseline has a
    calibration number too rather than a hard 0/1.
    """

    def __init__(self, n_quantiles: int = 64) -> None:
        self.n_quantiles = n_quantiles
        self.feature_index_: int | None = None
        self.feature_name_: str | None = None
        self.threshold_: float | None = None
        self.sign_: int = 1
        self.train_balanced_accuracy_: float | None = None
        self.proba_above_: float | None = None
        self.proba_below_: float | None = None
        self.ranking_: list[dict[str, Any]] = []

    @staticmethod
    def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
        out = []
        for i in range(len(CLASS_NAMES)):
            sel = y == i
            if sel.any():
                out.append(float(np.mean(pred[sel] == i)))
        return float(np.mean(out)) if out else 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> SingleFeatureThreshold:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        qs = np.linspace(0.0, 1.0, self.n_quantiles + 2)[1:-1]
        best = (-1.0, 0, 0.0, 1)
        ranking = []
        for j in range(x.shape[1]):
            col = x[:, j]
            cands = np.unique(np.quantile(col, qs))
            local_best = (-1.0, 0.0, 1)
            for thr in cands:
                for sign in (1, -1):
                    pred = ((col >= thr) if sign == 1 else (col < thr)).astype(int)
                    score = self._balanced_accuracy(y, pred)
                    if score > local_best[0]:
                        local_best = (score, float(thr), sign)
            ranking.append(
                {
                    "feature": FEATURE_NAMES[j],
                    "train_balanced_accuracy": local_best[0],
                    "threshold": local_best[1],
                    "sign": local_best[2],
                }
            )
            if local_best[0] > best[0]:
                best = (local_best[0], j, local_best[1], local_best[2])
        self.train_balanced_accuracy_, self.feature_index_ = best[0], int(best[1])
        self.threshold_, self.sign_ = float(best[2]), int(best[3])
        self.feature_name_ = FEATURE_NAMES[self.feature_index_]
        self.ranking_ = sorted(
            ranking, key=lambda r: -r["train_balanced_accuracy"]
        )
        pred = self.predict(x)
        self.proba_above_ = float(np.mean(y[pred == 1] == 1)) if np.any(pred == 1) else 0.5
        self.proba_below_ = float(np.mean(y[pred == 0] == 1)) if np.any(pred == 0) else 0.5
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.feature_index_ is None or self.threshold_ is None:
            raise RuntimeError("not fitted")
        col = np.asarray(x, dtype=float)[:, self.feature_index_]
        hit = (col >= self.threshold_) if self.sign_ == 1 else (col < self.threshold_)
        return hit.astype(np.int8)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        pred = self.predict(x)
        p = np.where(pred == 1, self.proba_above_, self.proba_below_).astype(float)
        return np.column_stack([1.0 - p, p])


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def _base_estimator(name: str, seed: int) -> Any:
    if name == "logreg":
        return LogisticRegression(
            max_iter=5000, class_weight="balanced", random_state=seed
        )
    if name == "linear_svm":
        return SVC(
            kernel="linear", C=1.0, class_weight="balanced", random_state=seed
        )
    if name == "rbf_svm":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=seed,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=200, class_weight="balanced", random_state=seed
        )
    raise ValueError(f"unknown model {name!r}; known: {MODEL_NAMES}")


class GroupCalibratedClassifier:
    """`CalibratedClassifierCV` whose folds are grouped by `recording_id`.

    Why it exists rather than `CalibratedClassifierCV(cv=GroupKFold(5))`:
    sklearn 1.9 does not route a `groups=` argument from
    `CalibratedClassifierCV.fit` down to its splitter unless metadata routing
    is enabled globally, and with `groups=None` `GroupKFold.split` raises. The
    folds are therefore computed here and handed over as an explicit list of
    `(train_idx, test_idx)` pairs -- which also makes the grouping something a
    test can read off `folds_` instead of trusting. The splitter is
    `StratifiedGroupKFold`, and `n_splits` is lowered until every fold has
    both classes in its training part: with the real 15:1 imbalance and only
    8 bird recordings in a partition, a plain `GroupKFold` fold can be
    single-class, which every sklearn solver refuses.

    Grouping matters: an ungrouped fold would calibrate on segments of the
    same recording it was fitted on, and the probabilities would look better
    calibrated than they are.
    """

    def __init__(self, estimator: Any, *, n_splits: int = 5, method: str = "sigmoid"):
        self.estimator = estimator
        self.n_splits = n_splits
        self.method = method
        self.inner_: CalibratedClassifierCV | None = None
        self.folds_: list[tuple[np.ndarray, np.ndarray]] = []
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> GroupCalibratedClassifier:
        groups = np.asarray(groups)
        n_groups = int(np.unique(groups).size)
        wanted = max(2, min(self.n_splits, n_groups))
        folds: list[tuple[np.ndarray, np.ndarray]] | None = None
        for n_splits in range(wanted, 1, -1):
            # Stratified *and* grouped: with a 15:1 segment imbalance a plain
            # GroupKFold can hand a fold a single-class training part, which
            # every sklearn solver then refuses.
            candidate = list(
                StratifiedGroupKFold(n_splits=n_splits, shuffle=False).split(
                    x, y, groups
                )
            )
            if all(np.unique(y[tr]).size >= 2 for tr, _ in candidate):
                folds = candidate
                break
        if folds is None:
            raise ValueError(
                f"cannot build calibration folds: {n_groups} recordings with "
                f"class counts {np.bincount(np.asarray(y, int)).tolist()} do "
                "not allow a grouped fold with both classes in training. "
                "Fit with calibrate=False for a partition this small."
            )
        self.folds_ = folds
        self.inner_ = CalibratedClassifierCV(
            self.estimator, method=self.method, cv=self.folds_
        ).fit(x, y)
        self.classes_ = self.inner_.classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.inner_ is None:
            raise RuntimeError("not fitted")
        return self.inner_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.inner_ is None:
            raise RuntimeError("not fitted")
        return self.inner_.predict(x)


def build_model(name: str, seed: int, *, calibrate: bool = True) -> Any:
    """An unfitted estimator for `name`; fit it through `fit_model`.

    Scaling is inside the pipeline, so it is fitted on the training fold only.
    `calibrate=True` wraps the estimator in `GroupCalibratedClassifier`.
    """
    if name == "majority":
        return MajorityClassifier()
    if name == "single_feature":
        return SingleFeatureThreshold()
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", _base_estimator(name, seed))]
    )
    if not calibrate:
        return pipe
    return GroupCalibratedClassifier(pipe)


def fit_model(model: Any, table: FeatureTable) -> Any:
    """Fit `model` on `table`, passing recording groups when it takes them."""
    if isinstance(model, GroupCalibratedClassifier):
        return model.fit(table.x, table.y, groups=table.recording_id)
    return model.fit(table.x, table.y)


def drone_probability(model: Any, x: np.ndarray) -> np.ndarray:
    """`P(drone)` per row, for any of the estimators built here."""
    proba = model.predict_proba(x)
    classes = getattr(model, "classes_", None)
    if classes is not None:
        col = int(np.where(np.asarray(classes) == 1)[0][0])
    else:
        col = 1
    return np.asarray(proba, dtype=float)[:, col]


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #


def label_shuffle(table: FeatureTable, rng: np.random.Generator) -> FeatureTable:
    """Permute the class labels **across recordings**, keeping segments intact.

    Shuffling per segment would leave every recording's label distribution
    intact and let a model exploit recording identity through the features,
    i.e. the shuffle control would leak exactly the way a segment-level split
    does. Here each recording keeps one label and the labels are permuted
    between recordings, so the control destroys the only signal that matters.
    """
    ids = np.array(table.recordings)
    truth = table.label_of_recording()
    labels = np.array([truth[int(r)] for r in ids], dtype=np.int8)
    permuted = labels[rng.permutation(len(labels))]
    mapping = {int(r): int(v) for r, v in zip(ids, permuted, strict=True)}
    y = np.array([mapping[int(r)] for r in table.recording_id], dtype=np.int8)
    meta = dict(table.meta)
    meta["label_shuffle"] = {
        "unit": "recording",
        "mapping": mapping,
        "n_recordings_relabelled": int(np.sum(labels != permuted)),
    }
    return FeatureTable(
        x=table.x,
        y=y,
        recording_id=table.recording_id,
        segment_idx=table.segment_idx,
        raw_label=table.raw_label,
        mixed_species=table.mixed_species,
        feature_names=table.feature_names,
        meta=meta,
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Evaluation:
    """Everything measured for one fitted model on one table."""

    name: str
    segment: dict[str, Any]
    recording_mean_proba: dict[str, Any]
    recording_majority_vote: dict[str, Any]
    calibration: dict[str, Any]
    ci: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "segment": self.segment,
            "recording_mean_proba": self.recording_mean_proba,
            "recording_majority_vote": self.recording_majority_vote,
            "calibration": self.calibration,
            "confidence_intervals": self.ci,
            **({"extra": self.extra} if self.extra else {}),
        }


def evaluate(
    name: str,
    model: Any,
    table: FeatureTable,
    rng: np.random.Generator,
    *,
    threshold: float = DECISION_THRESHOLD,
    n_resamples: int = 2000,
    with_ci: bool = True,
) -> Evaluation:
    """Score a fitted model on `table` at segment and recording level."""
    p = drone_probability(model, table.x)
    y_pred = (p >= threshold).astype(np.int8)
    seg = segment_metrics(table.y, y_pred)
    rec = recording_scores(table, p, threshold=threshold)
    rec_mean = segment_metrics(rec["y_true"], rec["y_pred_mean_proba"])
    rec_vote = segment_metrics(rec["y_true"], rec["y_pred_majority_vote"])
    cal = expected_calibration_error(table.y, p)
    ci: dict[str, Any] = {}
    if with_ci:
        for stat in ("macro_f1", "balanced_accuracy"):
            point, lo, hi = bootstrap_recording_ci(
                table, y_pred, rng, statistic=stat, n_resamples=n_resamples
            )
            ci[f"segment_{stat}"] = {
                "point": point,
                "ci95": [lo, hi],
                "resample_unit": "recording",
                "n_recordings": len(table.recordings),
            }
            point, lo, hi = bootstrap_recording_ci(
                table,
                y_pred,
                rng,
                statistic=stat,
                level="recording",
                recording_pred=rec["y_pred_mean_proba"],
                n_resamples=n_resamples,
            )
            ci[f"recording_{stat}"] = {
                "point": point,
                "ci95": [lo, hi],
                "resample_unit": "recording",
                "n_recordings": len(table.recordings),
            }
    rec_out = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rec.items()
    }
    return Evaluation(
        name=name,
        segment=seg,
        recording_mean_proba={**rec_mean, "decisions": rec_out},
        recording_majority_vote=rec_vote,
        calibration=cal,
        ci=ci,
    )


def permutation_importance_macro_f1(
    model: Any,
    table: FeatureTable,
    rng: np.random.Generator,
    *,
    n_repeats: int = 5,
    threshold: float = DECISION_THRESHOLD,
) -> list[dict[str, Any]]:
    """Drop in segment macro-F1 when one feature column is permuted.

    "Which features carried the decision", measured on the table given (so:
    on validation, after the model is frozen). Permutation is **within the
    column**, which keeps the marginal distribution and breaks the link to
    the label.
    """
    base = segment_metrics(
        table.y, (drone_probability(model, table.x) >= threshold).astype(np.int8)
    )["macro_f1"]
    out = []
    for j, name in enumerate(table.feature_names):
        drops = []
        for _ in range(n_repeats):
            x = table.x.copy()
            x[:, j] = x[rng.permutation(x.shape[0]), j]
            m = segment_metrics(
                table.y, (drone_probability(model, x) >= threshold).astype(np.int8)
            )["macro_f1"]
            drops.append((base or 0.0) - (m or 0.0))
        out.append(
            {
                "feature": name,
                "macro_f1_drop_mean": float(np.mean(drops)),
                "macro_f1_drop_std": float(np.std(drops)),
                "n_repeats": n_repeats,
            }
        )
    return sorted(out, key=lambda r: -r["macro_f1_drop_mean"])


def cpu_latency(
    model: Any,
    x: np.ndarray,
    *,
    n: int = 200,
    extra_stage: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Milliseconds per sample for `predict_proba` one row at a time."""
    x = np.asarray(x, dtype=float)
    rows = min(n, x.shape[0])
    model.predict_proba(x[:1])  # warm up
    t0 = time.perf_counter()
    for i in range(rows):
        model.predict_proba(x[i : i + 1])
        if extra_stage is not None:
            extra_stage(i)
    single = (time.perf_counter() - t0) / rows * 1000.0
    t0 = time.perf_counter()
    model.predict_proba(x[:rows])
    batch = (time.perf_counter() - t0) / rows * 1000.0
    return {
        "ms_per_sample_batch1": single,
        "ms_per_sample_batched": batch,
        "n_samples": rows,
    }


def feature_summary(table: FeatureTable) -> list[dict[str, Any]]:
    """Per feature: medians by class, and whether it is constant on this table.

    This is how T-6-12's caveats get checked instead of trusted (its handoff
    flags `sideband_extent_hz` as always 0 and `cadence_strength` as possibly
    measuring body-line AM).
    """
    out = []
    for j, name in enumerate(table.feature_names):
        col = table.x[:, j]
        row: dict[str, Any] = {
            "feature": name,
            "median_all": float(np.median(col)),
            "std_all": float(np.std(col)),
            "n_unique": int(np.unique(col).size),
            "constant": bool(np.unique(col).size == 1),
            "zero_fraction": float(np.mean(col == 0.0)),
        }
        for i, cls in enumerate(CLASS_NAMES):
            sel = table.y == i
            row[f"median_{cls}"] = float(np.median(col[sel])) if sel.any() else None
        out.append(row)
    return out


def drone_types_in(table: FeatureTable) -> dict[str, list[int]]:
    """`{raw drone label: recording ids}` present in a table (for LODTO)."""
    out: dict[str, list[int]] = {}
    for rid in table.recordings:
        sel = table.recording_id == rid
        if int(table.y[sel][0]) != 1:
            continue
        raw = str(table.raw_label[sel][0])
        out.setdefault(raw, []).append(int(rid))
    return {k: sorted(v) for k, v in sorted(out.items())}


def mixed_species_recordings(table: FeatureTable) -> list[int]:
    """Recording ids flagged `mixed_species` (ADR-002 Section 2a)."""
    return sorted(
        {
            int(r)
            for r in np.unique(table.recording_id[table.mixed_species])
        }
    )


def summarise_table(table: FeatureTable) -> dict[str, Any]:
    """The counts a report has to state next to every metric."""
    by_label: dict[str, int] = {}
    for rid in table.recordings:
        raw = str(table.raw_label[table.recording_id == rid][0])
        by_label[raw] = by_label.get(raw, 0) + 1
    return {
        "n_segments": len(table),
        "n_recordings": len(table.recordings),
        "segments_by_class": table.class_counts(),
        "recordings_by_class": table.recording_class_counts(),
        "recordings_by_raw_label": dict(sorted(by_label.items())),
        "mixed_species_recordings": mixed_species_recordings(table),
        "meta": table.meta,
    }


def pure_noise_table(
    n: int,
    rng: np.random.Generator,
    *,
    reference: Sequence[float] | None = None,
) -> FeatureTable:
    """Features of `n` noise-only segments, labelled drone=0 as a placeholder.

    The knowledge pack's "pure-noise input -> unknown or low confidence"
    control. The label array is meaningless here (there is no target); only
    the predicted probabilities are read. `reference` scales the noise power
    so it sits in the same range as real segments.
    """
    from airews.imgproc.features import analyze_block, feature_vector

    scale = float(reference[0]) if reference else 1.0
    rows = []
    for _ in range(n):
        data = (
            rng.normal(0.0, math.sqrt(scale / 2.0), (5, 256))
            + 1j * rng.normal(0.0, math.sqrt(scale / 2.0), (5, 256))
        )
        rows.append(feature_vector(analyze_block(data).features))
    x = np.vstack(rows)
    return FeatureTable(
        x=x,
        y=np.zeros(n, dtype=np.int8),
        recording_id=np.full(n, -1, dtype=np.int32),
        segment_idx=np.arange(n, dtype=np.int32),
        raw_label=np.array(["noise"] * n, dtype=object),
        mixed_species=np.zeros(n, dtype=bool),
        meta={"synthetic": "complex Gaussian noise, no target", "scale": scale},
    )
