"""E-radar-class-v1: the classical baseline against one learned arm, on tracker output alone.

Run: `python experiments/E-radar-class-v1/run.py --out experiments/E-radar-class-v1/final.json`

Everything decided in advance is in PREREGISTRATION.md next to this file, which was written
before any model was fitted. This script implements that document literally: the split, the
features, the learned arm's hyperparameters, the +0.03 decision bar and the shuffle control are
all read from constants here and none is chosen from a result.

The test split is scored exactly once, at the end, and only to report - the choice between arms
is made on validation.
"""

from __future__ import annotations

import argparse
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
FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}  # key order matters; see the splitter
LEARNED = {"C": 1.0, "max_iter": 2000, "class_weight": "balanced"}
DECISION_BAR = 0.03
N_SHUFFLE = 20
N_BOOTSTRAP = 2000
# Scenario indices the feature-selection diagnostics saw (PREREGISTRATION Section 6). The test
# metric is reported twice: over all test scenarios, and over test minus these.
DIAGNOSTIC_INDICES = tuple(range(10))


def _matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Feature matrix, labels and scenario ids. A missing RCS becomes its own indicator column."""
    x = np.asarray(
        [[r["features"][n] for n in FEATURE_NAMES] for r in rows], dtype=float
    )
    missing = np.isnan(x).any(axis=1).astype(float).reshape(-1, 1)
    x = np.hstack([x, missing])
    return x, np.asarray([r["label"] for r in rows]), [r["scenario_id"] for r in rows]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in RADAR_CLASSES:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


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
        }
    return out


def bootstrap_over_scenarios(
    y_true: np.ndarray, y_pred: np.ndarray, scenarios: list[str], rng: np.random.Generator
) -> list[float]:
    """CI over SCENARIOS, never over tracks: two tracks of one scenario share everything."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scenarios):
        groups.setdefault(s, []).append(i)
    keys = sorted(groups)
    scores = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.integers(0, len(keys), size=len(keys))
        idx = [i for k in picked for i in groups[keys[k]]]
        if not idx:
            continue
        scores.append(macro_f1(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def fit_learned(x: np.ndarray, y: np.ndarray) -> Any:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=SEED, **LEARNED),
    ).fit(x, y)


def score(y_true, y_pred, scenarios, rng) -> dict[str, Any]:
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci95_over_scenarios": bootstrap_over_scenarios(
            y_true, y_pred, scenarios, rng
        ),
        "per_class": per_class(y_true, y_pred),
        "n_tracks": int(len(y_true)),
        "n_scenarios": len(set(scenarios)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-scenarios", type=int, default=200)
    ap.add_argument("--scan-hz", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    # Added 2026-12-05, AFTER the first run and before the second (PREREGISTRATION amendment).
    # Every default reproduces the first run's command exactly, so `--out ... ` alone still
    # re-runs run 1; the demo's geometry is reached by passing the flags.
    ap.add_argument("--exp-id", default="E-radar-class-v1")
    ap.add_argument("--set-id", default=None, help="scenario set id, e.g. P2-radar-centre-v1")
    ap.add_argument(
        "--volume-center",
        type=float,
        nargs=2,
        default=None,
        metavar=("E_M", "N_M"),
        help="protected volume centre in ENU metres; the demo uses 0 0",
    )
    a = ap.parse_args()
    t0 = time.time()

    overrides: dict[str, Any] = {"n_scenarios": a.n_scenarios}
    if a.set_id is not None:
        overrides["set_id"] = a.set_id
    if a.volume_center is not None:
        overrides["volume_center_en_m"] = (float(a.volume_center[0]), float(a.volume_center[1]))
    set_cfg = ScenarioSetConfig(**overrides)
    cfg = E1Config(scenarios=set_cfg, scan_hz=a.scan_hz)
    print(f"building the dataset over {a.n_scenarios} scenarios at {a.scan_hz} Hz...")
    data = build_dataset(set_cfg, cfg)
    trainable = [r for r in data["tracks"] if r["trainable"]]
    print(f"{len(data['tracks'])} tracks, {len(trainable)} trainable: {data['counts']}")

    parts = split_by_scenario(trainable, SEED, FRACTIONS)
    rng = np.random.default_rng(SEED)
    baseline = KinematicBaseline()

    out: dict[str, Any] = {
        "exp_id": a.exp_id,
        "scenario_set_id": set_cfg.set_id,
        "git_commit": git_commit(),
        "scenario_set_hash": set_cfg.config_hash(),
        "config": {
            "seed": SEED,
            "fractions": FRACTIONS,
            "learned": LEARNED,
            "decision_bar": DECISION_BAR,
            "n_shuffle": N_SHUFFLE,
            "features": list(FEATURE_NAMES),
            "scan_hz": a.scan_hz,
            "n_scenarios": a.n_scenarios,
        },
        "dataset_counts": data["counts"],
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "arms": {},
    }
    out["config_hash"] = config_hash(out["config"])

    x_tr, y_tr, _s_tr = _matrix(parts["train"])
    model = fit_learned(x_tr, y_tr)

    for split in ("train", "val"):
        rows = parts[split]
        x, y, s = _matrix(rows)
        out["arms"].setdefault("baseline", {})[split] = score(
            y, np.asarray([baseline.predict(r["features"]) for r in rows]), s, rng
        )
        out["arms"].setdefault("learned", {})[split] = score(y, model.predict(x), s, rng)

    b_val = out["arms"]["baseline"]["val"]["macro_f1"]
    l_val = out["arms"]["learned"]["val"]
    beats = (l_val["macro_f1"] - b_val >= DECISION_BAR) and (
        l_val["macro_f1_ci95_over_scenarios"][0] > b_val
    )
    out["decision"] = {
        "rule": (
            "the learned arm ships only if it beats the baseline on VALIDATION by >= "
            f"{DECISION_BAR} macro-F1 AND its bootstrap CI lower bound exceeds the "
            "baseline's point estimate (CLAUDE.md rule 9)"
        ),
        "baseline_val_macro_f1": b_val,
        "learned_val_macro_f1": l_val["macro_f1"],
        "margin": l_val["macro_f1"] - b_val,
        "learned_ships": bool(beats),
        "shipped_arm": "learned" if beats else "baseline",
    }

    # Shuffle control on the chosen arm: permute labels within train, refit, score on val.
    shuffle_scores = []
    if beats:
        for i in range(N_SHUFFLE):
            perm = np.random.default_rng([SEED, i]).permutation(len(y_tr))
            m = fit_learned(x_tr, y_tr[perm])
            xv, yv, _ = _matrix(parts["val"])
            shuffle_scores.append(macro_f1(yv, m.predict(xv)))
        out["shuffle_control"] = {
            "n": N_SHUFFLE,
            "scores": shuffle_scores,
            "max": max(shuffle_scores),
            "true_score": l_val["macro_f1"],
            "n_reaching_true": sum(1 for s in shuffle_scores if s >= l_val["macro_f1"]),
        }
    else:
        out["shuffle_control"] = {
            "skipped": "the baseline ships and is not fitted, so there is nothing to shuffle"
        }

    # ---- the test split, scored once, reported twice (PREREGISTRATION Section 6)
    rows = parts["test"]
    x, y, s = _matrix(rows)
    pred = (
        model.predict(x) if beats else np.asarray([baseline.predict(r["features"]) for r in rows])
    )
    diag_ids = {f"{i:03d}" for i in DIAGNOSTIC_INDICES}
    keep = [i for i, sid in enumerate(s) if not any(sid.endswith(d) for d in diag_ids)]
    out["test"] = {
        "all_test_scenarios": score(y, pred, s, rng),
        "excluding_diagnostic_scenarios": (
            score(y[keep], pred[keep], [s[i] for i in keep], rng) if keep else None
        ),
        "n_excluded_tracks": len(s) - len(keep),
        "why_twice": (
            "feature selection ran on scenario indices 0-9 as a diagnostic (aggregate "
            "statistics only, no threshold fitted). Reported twice following the project's "
            "own precedent for KTH recording 3."
        ),
    }
    out["limits"] = [
        "rule 12: generator and model share every assumption, and the 5 dB drone/bird gap is a "
        "CONSTANT the simulator assigns per class. A method demonstration, not a statement "
        "about real drones and birds.",
        "altitude is not observable in this chain (no elevation measurement), so the "
        "generator's cleanest separator is unavailable",
        "turn rate is ~1 deg/s for every class because families S1-S4 are straight-line",
        "no OOD arm: no family is held out in v1",
        "the class never reaches the risk engine (rule 7); the alarm stays class-agnostic",
    ]
    out["runtime_s"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nsplit sizes: {out['split_sizes']}")
    for arm in ("baseline", "learned"):
        v = out["arms"][arm]["val"]
        print(f"{arm:9s} val macro-F1 {v['macro_f1']:.4f} CI {v['macro_f1_ci95_over_scenarios']}")
        for c, m in v["per_class"].items():
            print(f"    {c:16s} P {m['precision']:.3f} R {m['recall']:.3f} "
                  f"F1 {m['f1']:.3f} n {m['support']}")
    d = out["decision"]
    print(f"\ndecision: margin {d['margin']:+.4f} -> ships the {d['shipped_arm'].upper()} arm")
    t = out["test"]["all_test_scenarios"]
    print(f"TEST (once) macro-F1 {t['macro_f1']:.4f} CI {t['macro_f1_ci95_over_scenarios']}")
    e = out["test"]["excluding_diagnostic_scenarios"]
    if e:
        print(f"TEST excluding diagnostic scenarios: {e['macro_f1']:.4f} "
              f"({out['test']['n_excluded_tracks']} tracks removed)")
    print(f"\nwrote {a.out} in {out['runtime_s']} s")


if __name__ == "__main__":
    main()
