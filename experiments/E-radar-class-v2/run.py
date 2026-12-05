"""E-radar-class-v2: the same comparison, with the bootstrap statistic repaired.

    python experiments/E-radar-class-v2/run.py --out experiments/E-radar-class-v2/final.json

Implements `PREREGISTRATION.md` in this folder literally. One function changes against
`../E-radar-class-v1/run.py`: the bootstrap statistic is macro-F1 **over the classes with
non-zero true support in that resample**, because `macro_f1` scoring an absent class 0.0 is what
decided the previous two runs (a perfect classifier reads 3/4 on a resample missing one of four
classes). On the full split every class is present, so the point estimates are unchanged by
construction - and that is asserted here, not hoped for.

The test split is scored **only** for the learned arm and **only if it ships** (the baseline's
single test score was spent in `../E-radar-class-heli/`). If it ships, its fitted pipeline is
written out as plain numbers so the demo needs no pickle and no scikit-learn at serve time.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from airews.classify.radar_kinematic import (
    FEATURE_NAMES,
    RADAR_CLASSES,
    KinematicBaseline,
)
from airews.eval.e1 import E1Config, config_hash, git_commit
from airews.eval.radar_class_dataset import build_dataset, split_by_scenario
from airews.scenario.generate import ScenarioSetConfig

SEED = 20261205
FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}
LEARNED = {"C": 1.0, "max_iter": 2000, "class_weight": "balanced"}
DECISION_BAR = 0.03
N_BOOTSTRAP = 2000
DIAGNOSTIC_INDICES = tuple(range(10))


def _f1(y_true: np.ndarray, y_pred: np.ndarray, c: str) -> float:
    tp = int(np.sum((y_true == c) & (y_pred == c)))
    fp = int(np.sum((y_true != c) & (y_pred == c)))
    fn = int(np.sum((y_true == c) & (y_pred != c)))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The original statistic: an absent class counts as 0.0. Kept for comparability."""
    return float(np.mean([_f1(y_true, y_pred, c) for c in RADAR_CLASSES]))


def macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The corrected statistic: average over the classes this sample actually contains."""
    present = [c for c in RADAR_CLASSES if bool(np.any(y_true == c))]
    if not present:  # pragma: no cover - a resample of an empty set
        return 0.0
    return float(np.mean([_f1(y_true, y_pred, c) for c in present]))


def per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for c in RADAR_CLASSES:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {
            "precision": p,
            "recall": r,
            "f1": 0.0 if tp == 0 else 2 * p * r / (p + r),
            "support": tp + fn,
            "predicted": tp + fp,
        }
    return out


def bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scenarios: list[str],
    rng: np.random.Generator,
    statistic,
) -> dict[str, Any]:
    """CI over SCENARIOS, and a count of how often a class went missing from a resample."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scenarios):
        groups.setdefault(s, []).append(i)
    keys = sorted(groups)
    scores: list[float] = []
    dropped = {c: 0 for c in RADAR_CLASSES}
    for _ in range(N_BOOTSTRAP):
        picked = rng.integers(0, len(keys), size=len(keys))
        idx = [i for k in picked for i in groups[keys[k]]]
        if not idx:
            continue
        yt = y_true[idx]
        for c in RADAR_CLASSES:
            if not bool(np.any(yt == c)):
                dropped[c] += 1
        scores.append(statistic(yt, y_pred[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {
        "ci95": [float(lo), float(hi)],
        "n_resamples": len(scores),
        "resamples_missing_class": dropped,
    }


def _matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    x = np.asarray([[r["features"][n] for n in FEATURE_NAMES] for r in rows], dtype=float)
    missing = np.isnan(x).any(axis=1).astype(float).reshape(-1, 1)
    return np.hstack([x, missing])


def score(rows, pred, rng) -> dict[str, Any]:
    y = np.asarray([r["label"] for r in rows])
    s = [r["scenario_id"] for r in rows]
    boot_present = bootstrap(y, pred, s, rng, macro_f1_present)
    boot_plain = bootstrap(y, pred, s, rng, macro_f1)
    return {
        "macro_f1_present": macro_f1_present(y, pred),
        "macro_f1_present_ci95": boot_present["ci95"],
        "macro_f1_plain": macro_f1(y, pred),
        "macro_f1_plain_ci95": boot_plain["ci95"],
        "resamples_missing_class": boot_present["resamples_missing_class"],
        "per_class": per_class(y, pred),
        "n_tracks": int(len(y)),
        "n_scenarios": len(set(s)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-scenarios", type=int, default=200)
    ap.add_argument("--scan-hz", type=float, default=2.0)
    a = ap.parse_args()
    t0 = time.time()

    set_cfg = ScenarioSetConfig(
        n_scenarios=a.n_scenarios, set_id="P2-radar-centre-v1", volume_center_en_m=(0.0, 0.0)
    )
    cfg = E1Config(scenarios=set_cfg, scan_hz=a.scan_hz)
    print(f"building the dataset over {a.n_scenarios} demo-geometry scenarios...")
    data = build_dataset(set_cfg, cfg)
    trainable = [r for r in data["tracks"] if r["trainable"]]
    parts = split_by_scenario(trainable, SEED, FRACTIONS)
    print(f"{len(trainable)} trainable; split {dict((k, len(v)) for k, v in parts.items())}")

    rows_path = a.out.parent / "dataset_rows.json.gz"
    with gzip.open(rows_path, "wt", encoding="utf-8") as fh:
        json.dump({"counts": data["counts"], "tracks": data["tracks"]}, fh)
    print(f"rows -> {rows_path.name}")

    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(SEED)
    baseline = KinematicBaseline()
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=SEED, **LEARNED),
    ).fit(_matrix(parts["train"]), np.asarray([r["label"] for r in parts["train"]]))

    out: dict[str, Any] = {
        "exp_id": "E-radar-class-v2",
        "git_commit": git_commit(),
        "scenario_set_hash": set_cfg.config_hash(),
        "scenario_set_id": set_cfg.set_id,
        "config": {
            "seed": SEED,
            "fractions": FRACTIONS,
            "learned": LEARNED,
            "decision_bar": DECISION_BAR,
            "n_bootstrap": N_BOOTSTRAP,
            "features": list(FEATURE_NAMES),
            "classes": list(RADAR_CLASSES),
            "scan_hz": a.scan_hz,
            "n_scenarios": a.n_scenarios,
            "statistic": "macro_f1_present (classes with non-zero true support in the sample)",
        },
        "dataset_counts": data["counts"],
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "arms": {},
    }
    out["config_hash"] = config_hash(out["config"])

    val = parts["val"]
    out["arms"]["baseline"] = {
        "val": score(val, np.asarray([baseline.predict(r["features"]) for r in val]), rng)
    }
    out["arms"]["learned"] = {"val": score(val, model.predict(_matrix(val)), rng)}

    b = out["arms"]["baseline"]["val"]
    lrn = out["arms"]["learned"]["val"]
    beats = (lrn["macro_f1_present"] - b["macro_f1_present"] >= DECISION_BAR) and (
        lrn["macro_f1_present_ci95"][0] > b["macro_f1_present"]
    )
    out["decision"] = {
        "rule": (
            "the learned arm ships only if it beats the baseline on VALIDATION by >= "
            f"{DECISION_BAR} macro_f1_present AND its bootstrap CI lower bound (same "
            "statistic) exceeds the baseline's point estimate"
        ),
        "baseline_val": b["macro_f1_present"],
        "learned_val": lrn["macro_f1_present"],
        "margin": lrn["macro_f1_present"] - b["macro_f1_present"],
        "learned_ci_low": lrn["macro_f1_present_ci95"][0],
        "learned_ships": bool(beats),
        "shipped_arm": "learned" if beats else "baseline",
    }

    # Prediction 1 of the pre-registration, asserted rather than eyeballed: a repaired interval
    # must not move the point estimate.
    out["point_estimates_unchanged"] = {
        "note": (
            "macro_f1_plain equals macro_f1_present on the full split because every class is "
            "present there; this is the check that the fix changed only the interval"
        ),
        "baseline_plain": b["macro_f1_plain"],
        "baseline_present": b["macro_f1_present"],
        "learned_plain": lrn["macro_f1_plain"],
        "learned_present": lrn["macro_f1_present"],
        "equal": bool(
            abs(b["macro_f1_plain"] - b["macro_f1_present"]) < 1e-12
            and abs(lrn["macro_f1_plain"] - lrn["macro_f1_present"]) < 1e-12
        ),
    }

    if beats:
        # The learned arm's FIRST and ONLY test evaluation (pre-registered).
        test = parts["test"]
        keep = [
            r
            for r in test
            if not any(r["scenario_id"].endswith(f"{i:04d}") for i in DIAGNOSTIC_INDICES)
        ]
        out["test_once"] = {
            "all_test_scenarios": score(test, model.predict(_matrix(test)), rng),
            "excluding_diagnostic_scenarios": score(
                keep, model.predict(_matrix(keep)), rng
            ),
            "n_excluded_tracks": len(test) - len(keep),
            "why_twice": (
                "feature selection ran on scenario indices 0-9 as a diagnostic; reported twice "
                "following the project's precedent for KTH recording 3"
            ),
        }
        imputer, scaler, logreg = model[0], model[1], model[2]
        out["linear_model"] = {
            "classes": [str(c) for c in logreg.classes_],
            "feature_names": list(FEATURE_NAMES),
            "medians": [float(v) for v in imputer.statistics_],
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
            "coef": [[float(v) for v in row] for row in logreg.coef_],
            "intercept": [float(v) for v in logreg.intercept_],
            "note": (
                "serialised for airews.classify.radar_online.FrozenLinearModel, which replays "
                "impute -> scale -> softmax in that order; a test pins it against this "
                "pipeline to 1e-9"
            ),
        }

    out["runtime_s"] = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"\nstatistic: {out['config']['statistic']}")
    for name, arm in (("baseline", b), ("learned", lrn)):
        print(
            f"{name:9s} present {arm['macro_f1_present']:.4f} "
            f"CI {arm['macro_f1_present_ci95']} | plain {arm['macro_f1_plain']:.4f} "
            f"CI {arm['macro_f1_plain_ci95']}"
        )
        for c, v in arm["per_class"].items():
            print(
                f"    {c:16s} P {v['precision']:.3f} R {v['recall']:.3f} "
                f"F1 {v['f1']:.3f} n {v['support']} pred {v['predicted']}"
            )
    print(f"\npoint estimates unchanged: {out['point_estimates_unchanged']['equal']}")
    print(
        f"decision: margin {out['decision']['margin']:+.4f}, learned CI low "
        f"{out['decision']['learned_ci_low']:.4f} vs baseline {out['decision']['baseline_val']:.4f}"
        f" -> ships the {out['decision']['shipped_arm'].upper()} arm"
    )
    if beats:
        t = out["test_once"]["all_test_scenarios"]
        print(f"TEST (once, learned) {t['macro_f1_present']:.4f} CI {t['macro_f1_present_ci95']}")
        print(
            "TEST excluding diagnostic scenarios: "
            f"{out['test_once']['excluding_diagnostic_scenarios']['macro_f1_present']:.4f}"
        )
    print(f"wrote {a.out} in {out['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
