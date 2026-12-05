"""E-radar-class-abstain-v1: does withholding the name in the generator's speed gap help?

    python experiments/E-radar-class-abstain-v1/run.py
        --out experiments/E-radar-class-abstain-v1/final.json

Implements `PREREGISTRATION.md` in this folder literally. The band [16, 60] m/s is the
generator's own empty range between bird's 15 max and manned's 60 min; it is not searched.

**The test split is never touched here.** The arm is chosen on validation, and the dataset rows
are saved next to the results so a later question about this split costs no rebuild.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from airews.classify.radar_kinematic import RADAR_CLASSES, KinematicBaseline
from airews.eval.e1 import E1Config, git_commit
from airews.eval.radar_class_dataset import build_dataset, split_by_scenario
from airews.scenario.generate import ScenarioSetConfig

SEED = 20261205  # the same split as E-radar-class-v1, so "validation" means the same tracks
FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}
SPEED_GAP_MPS = (16.0, 60.0)  # the generator's empty band; fixed in the pre-registration
MIN_COVERAGE = 0.70
MIN_GAIN = 0.03


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in RADAR_CLASSES:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def bootstrap_ci(y_true, y_pred, scenarios, rng, n: int = 2000) -> list[float]:
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scenarios):
        groups.setdefault(s, []).append(i)
    keys = sorted(groups)
    scores = []
    for _ in range(n):
        picked = rng.integers(0, len(keys), size=len(keys))
        idx = [i for k in picked for i in groups[keys[k]]]
        if idx:
            scores.append(macro_f1(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def in_gap(features: dict[str, float]) -> bool:
    lo, hi = SPEED_GAP_MPS
    return lo < float(features["speed_mean_mps"]) < hi


def evaluate(rows: list[dict[str, Any]], predict, rng) -> dict[str, Any]:
    """Score with and without the abstention band on the same rows."""
    y = np.asarray([r["label"] for r in rows])
    s = [r["scenario_id"] for r in rows]
    pred = np.asarray([predict(r["features"]) for r in rows])
    named = np.asarray([not in_gap(r["features"]) for r in rows])

    withheld_by_class = {
        c: int(np.sum((y == c) & ~named)) for c in RADAR_CLASSES
    }
    support = {c: int(np.sum(y == c)) for c in RADAR_CLASSES}
    out: dict[str, Any] = {
        "all_tracks": {
            "macro_f1": macro_f1(y, pred),
            "macro_f1_ci95_over_scenarios": bootstrap_ci(y, pred, s, rng),
            "n_tracks": int(len(y)),
        },
        "coverage": float(np.mean(named)),
        "n_named": int(np.sum(named)),
        "withheld_by_class": withheld_by_class,
        "support_by_class": support,
        "withheld_fraction_by_class": {
            c: (withheld_by_class[c] / support[c] if support[c] else 0.0) for c in RADAR_CLASSES
        },
    }
    if np.any(named):
        yn, pn = y[named], pred[named]
        sn = [sc for sc, keep in zip(s, named, strict=True) if keep]
        out["named_tracks"] = {
            "macro_f1": macro_f1(yn, pn),
            "macro_f1_ci95_over_scenarios": bootstrap_ci(yn, pn, sn, rng),
            "n_tracks": int(len(yn)),
            "per_class": {
                c: {
                    "recall": (
                        float(np.sum((yn == c) & (pn == c)) / np.sum(yn == c))
                        if np.sum(yn == c)
                        else 0.0
                    ),
                    "precision": (
                        float(np.sum((yn == c) & (pn == c)) / np.sum(pn == c))
                        if np.sum(pn == c)
                        else 0.0
                    ),
                    "support": int(np.sum(yn == c)),
                }
                for c in RADAR_CLASSES
            },
        }
    return out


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
    print(f"{len(trainable)} trainable tracks; split {{k: len(v)}} = "
          f"{ {k: len(v) for k, v in parts.items()} }")

    # Saved so the next question about this split costs no 13-minute rebuild.
    rows_path = a.out.parent / "dataset_rows.json.gz"
    with gzip.open(rows_path, "wt", encoding="utf-8") as fh:
        json.dump({"counts": data["counts"], "tracks": data["tracks"]}, fh)
    print(f"rows -> {rows_path.name}")

    rng = np.random.default_rng(SEED)
    baseline = KinematicBaseline()
    val = parts["val"]

    out: dict[str, Any] = {
        "exp_id": "E-radar-class-abstain-v1",
        "git_commit": git_commit(),
        "scenario_set_hash": set_cfg.config_hash(),
        "scenario_set_id": set_cfg.set_id,
        "config": {
            "seed": SEED,
            "fractions": FRACTIONS,
            "speed_gap_mps": list(SPEED_GAP_MPS),
            "min_coverage": MIN_COVERAGE,
            "min_gain": MIN_GAIN,
            "data_role": "validation only; the test split is not scored in this experiment",
        },
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "baseline_val": evaluate(val, baseline.predict, rng),
    }

    # The learned arm, for the record: it scored 1.000 on this split and lost the decision rule
    # only on its CI lower bound, so what abstention does to it is worth knowing.
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from airews.classify.radar_kinematic import FEATURE_NAMES

        def matrix(rows):
            x = np.asarray([[r["features"][n] for n in FEATURE_NAMES] for r in rows], dtype=float)
            miss = np.isnan(x).any(axis=1).astype(float).reshape(-1, 1)
            return np.hstack([x, miss])

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(random_state=SEED, C=1.0, max_iter=2000, class_weight="balanced"),
        ).fit(matrix(parts["train"]), np.asarray([r["label"] for r in parts["train"]]))
        preds = model.predict(matrix(val))
        y = np.asarray([r["label"] for r in val])
        s = [r["scenario_id"] for r in val]
        named = np.asarray([not in_gap(r["features"]) for r in val])
        learned: dict[str, Any] = {
            "all_tracks": {
                "macro_f1": macro_f1(y, preds),
                "macro_f1_ci95_over_scenarios": bootstrap_ci(y, preds, s, rng),
                "n_tracks": int(len(y)),
            },
            "coverage": float(np.mean(named)),
        }
        if np.any(named):
            sn = [sc for sc, keep in zip(s, named, strict=True) if keep]
            learned["named_tracks"] = {
                "macro_f1": macro_f1(y[named], preds[named]),
                "macro_f1_ci95_over_scenarios": bootstrap_ci(y[named], preds[named], sn, rng),
                "n_tracks": int(np.sum(named)),
            }
        out["learned_val"] = learned
    except ImportError:  # pragma: no cover
        out["learned_val"] = {"skipped": "scikit-learn not available"}

    b = out["baseline_val"]
    gain = b.get("named_tracks", {}).get("macro_f1", 0.0) - b["all_tracks"]["macro_f1"]
    ships = bool(gain >= MIN_GAIN and b["coverage"] >= MIN_COVERAGE)
    out["decision"] = {
        "rule": (
            f"the abstention ships if macro-F1 over NAMED tracks rises by >= {MIN_GAIN} and "
            f"coverage stays >= {MIN_COVERAGE}"
        ),
        "macro_f1_all_tracks": b["all_tracks"]["macro_f1"],
        "macro_f1_named_tracks": b.get("named_tracks", {}).get("macro_f1"),
        "gain": gain,
        "coverage": b["coverage"],
        "abstention_ships": ships,
    }
    out["runtime_s"] = time.time() - t0

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"\nbaseline, all val tracks   macro-F1 {b['all_tracks']['macro_f1']:.4f}")
    if "named_tracks" in b:
        print(f"baseline, NAMED val tracks macro-F1 {b['named_tracks']['macro_f1']:.4f} "
              f"(coverage {b['coverage']:.3f}, {b['n_named']}/{b['all_tracks']['n_tracks']})")
    print(f"withheld by class: {b['withheld_fraction_by_class']}")
    print(f"\ndecision: gain {gain:+.4f}, coverage {b['coverage']:.3f} -> "
          f"{'SHIPS' if ships else 'does NOT ship'}")
    print(f"wrote {a.out} in {out['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
