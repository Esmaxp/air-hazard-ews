"""Run T-6-13's gated CNN stretch and compare it with the handcrafted baseline.

    python scripts/train_kth_cnn.py --work-dir <dir>                  # seeds + controls
    python scripts/train_kth_cnn.py --work-dir <dir> --stage sweep    # SNR sweep

The comparison that decides the kill criterion (CLAUDE.md rule 9, ADR-005
Section 6) is CNN vs handcrafted baseline on the **same** validation
recordings, scored by the **same** metric code, clean and under the SNR sweep.
Nothing here reads the test split.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from airews.classify import kth_baseline as kb  # noqa: E402
from airews.classify import kth_cnn as kc  # noqa: E402
from airews.classify.kth_features import (  # noqa: E402
    load_feature_table,
    subsample_per_recording,
)
from airews.classify.kth_images import load_image_table  # noqa: E402
from experiments.runner import config_hash, git_commit  # noqa: E402

EXPERIMENT_ID = "E4-kth-cnn-v1"
SEEDS = (11, 22, 33, 42, 7)
NOISE_LEVELS = (0.0, 5.0, 10.0, 15.0, 20.0)
BASELINE_MODEL = "hist_gb"
CAP = 200
#: Set by `main`; "global_avg" is the architecture the first runs used and
#: "time_avg_keep_doppler" is the same-size corrected variant (see
#: `kth_cnn`'s module notes on the pooling flaw).
POOLING = "global_avg"

#: 5-seed means measured by the `main` stage, kept here only so the
#: shuffle-null file can cross-reference the arm it belongs to. Update these
#: if the `main` stage is re-run; they are not measured by the null stage.
TRUE_LABEL_MACRO_F1_BY_POOLING = {
    "global_avg": 0.9326,
    "time_avg_keep_doppler": 0.9771,
}


def _suffix() -> str:
    return "" if POOLING == "global_avg" else f"_{POOLING}"


def _env() -> dict[str, Any]:
    import sklearn
    import torch

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
    }


def _write(path: Path, payload: dict[str, Any], config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "experiment_id": EXPERIMENT_ID,
        "git_commit": git_commit(REPO_ROOT),
        "config_hash": config_hash(config),
        "config": config,
        "environment": _env(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate": (
            "ADR-006 Section 4a: this is the stretch. The handcrafted baseline "
            "in experiments/E4-kth-baseline-v1 is the deliverable."
        ),
        **payload,
    }
    path.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print(f"wrote {path.name}")


def _baseline_model(work: Path) -> Any:
    train = subsample_per_recording(load_feature_table(work / "features_train.npz"), CAP)
    return kb.fit_model(kb.build_model(BASELINE_MODEL, SEEDS[0]), train), train


def stage_main(work: Path, results: Path, epochs: int) -> None:
    train_img = load_image_table(work / "images_train.npz")
    val_img = load_image_table(work / "images_val.npz")
    val_feat = load_feature_table(work / "features_val.npz")

    runs = []
    best_run = None
    for seed in SEEDS:
        cfg = kc.CnnConfig(
            seed=seed, epochs=epochs, max_per_recording=CAP, pooling=POOLING
        )
        print(f"--- CNN seed {seed} ---", flush=True)
        run = kc.train_cnn(train_img, val_img, cfg)
        ev = kc.evaluate_cnn(
            f"cnn_seed{seed}", run, val_img, np.random.default_rng([seed, 21])
        )
        runs.append(
            {
                "seed": seed,
                "config": cfg.as_dict(),
                "n_parameters": run.n_parameters,
                "best_epoch": run.best_epoch,
                "train_seconds": run.train_seconds,
                "history": run.history,
                "segment_macro_f1": ev["segment"]["macro_f1"],
                "segment_macro_f1_ci95": ev["confidence_intervals"][
                    "segment_macro_f1"
                ]["ci95"],
                "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
                "bird_recall": ev["segment"]["per_class"]["bird"]["recall"],
                "bird_precision": ev["segment"]["per_class"]["bird"]["precision"],
                "drone_recall": ev["segment"]["per_class"]["drone"]["recall"],
                "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
                "confusion_matrix": ev["segment"]["confusion_matrix"],
                "ece": ev["calibration"]["ece"],
            }
        )
        print(
            f"seed {seed}: seg macro-F1 {runs[-1]['segment_macro_f1']:.4f} "
            f"rec {runs[-1]['recording_macro_f1']:.4f} ECE {runs[-1]['ece']:.4f}",
            flush=True,
        )
        if best_run is None or run.best_val_macro_f1 > best_run.best_val_macro_f1:
            best_run = run

    assert best_run is not None

    # --- label-shuffle control, same unit as the baseline's ----------------- #
    shuffles = []
    for s in (101, 202):
        shuffled = kc.shuffle_image_labels(train_img, np.random.default_rng([s, 22]))
        cfg = kc.CnnConfig(
            seed=SEEDS[0], epochs=epochs, max_per_recording=CAP, pooling=POOLING
        )
        run = kc.train_cnn(shuffled, val_img, cfg, verbose=False)
        ev = kc.evaluate_cnn(
            f"cnn_shuffle{s}", run, val_img, np.random.default_rng([s, 23]), n_resamples=500
        )
        shuffles.append(
            {
                "shuffle_seed": s,
                "n_recordings_relabelled": shuffled.meta["label_shuffle"][
                    "n_recordings_relabelled"
                ],
                "segment_macro_f1": ev["segment"]["macro_f1"],
                "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
                "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
                "confusion_matrix": ev["segment"]["confusion_matrix"],
            }
        )
        print(
            f"shuffle {s}: bal acc {shuffles[-1]['segment_balanced_accuracy']:.4f}",
            flush=True,
        )

    # --- the baseline arm, re-measured here so both numbers share a run ----- #
    model, train_feat = _baseline_model(work)
    base = kb.evaluate(
        BASELINE_MODEL, model, val_feat, np.random.default_rng([SEEDS[0], 24])
    ).as_dict()

    macro = [r["segment_macro_f1"] for r in runs]
    _write(
        results / f"cnn_vs_baseline{_suffix()}.json",
        {
            "question": (
                "does a small CNN on the spectrogram image beat the "
                "handcrafted-feature baseline on validation (rule 9)"
            ),
            "train_images": len(train_img),
            "train_images_after_cap": len(train_img.subsample_per_recording(CAP)),
            "val_images": len(val_img),
            "cnn_runs": runs,
            "cnn_seed_spread": {
                "segment_macro_f1_mean": float(np.mean(macro)),
                "segment_macro_f1_std": float(np.std(macro)),
                "segment_macro_f1_values": macro,
                "n_seeds": len(SEEDS),
            },
            "cnn_label_shuffle": shuffles,
            "baseline_arm": {
                "model": BASELINE_MODEL,
                "train_rows": len(train_feat),
                "segment_macro_f1": base["segment"]["macro_f1"],
                "segment_macro_f1_ci95": base["confidence_intervals"][
                    "segment_macro_f1"
                ]["ci95"],
                "segment_balanced_accuracy": base["segment"]["balanced_accuracy"],
                "bird_recall": base["segment"]["per_class"]["bird"]["recall"],
                "drone_recall": base["segment"]["per_class"]["drone"]["recall"],
                "recording_macro_f1": base["recording_mean_proba"]["macro_f1"],
                "ece": base["calibration"]["ece"],
            },
        },
        {
            "experiment": EXPERIMENT_ID,
            "seeds": list(SEEDS),
            "epochs": epochs,
            "cap": CAP,
            "baseline_model": BASELINE_MODEL,
            "cnn_config": kc.CnnConfig(epochs=epochs, pooling=POOLING).as_dict(),
        },
    )


def stage_sweep(work: Path, results: Path, epochs: int) -> None:
    train_img = load_image_table(work / "images_train.npz")
    val_img = load_image_table(work / "images_val.npz")
    cfg = kc.CnnConfig(
        seed=SEEDS[0], epochs=epochs, max_per_recording=CAP, pooling=POOLING
    )
    run = kc.train_cnn(train_img, val_img, cfg)
    model, _ = _baseline_model(work)

    rows = []
    for level in (None, *NOISE_LEVELS):
        if level is None:
            img, feat, tag = val_img, work / "features_val.npz", "clean"
        else:
            img_path = work / f"images_val_noise{level:+g}.npz"
            feat = work / f"features_val_noise{level:+g}.npz"
            if not img_path.is_file() or not feat.is_file():
                print(f"missing tables for {level:+g} dB; skipping")
                continue
            img, tag = load_image_table(img_path), f"{level:+g} dB"
        ev_cnn = kc.evaluate_cnn(
            f"cnn:{tag}", run, img, np.random.default_rng([SEEDS[0], 25]), n_resamples=500
        )
        feat_table = load_feature_table(feat)
        ev_base = kb.evaluate(
            f"baseline:{tag}",
            model,
            feat_table,
            np.random.default_rng([SEEDS[0], 26]),
            n_resamples=500,
        ).as_dict()
        rows.append(
            {
                "noise_rel_db": level,
                "median_peak_excess_db": float(np.median(feat_table.x[:, 0])),
                "cnn_segment_macro_f1": ev_cnn["segment"]["macro_f1"],
                "cnn_segment_balanced_accuracy": ev_cnn["segment"]["balanced_accuracy"],
                "cnn_recording_macro_f1": ev_cnn["recording_mean_proba"]["macro_f1"],
                "cnn_ece": ev_cnn["calibration"]["ece"],
                "baseline_segment_macro_f1": ev_base["segment"]["macro_f1"],
                "baseline_segment_balanced_accuracy": ev_base["segment"][
                    "balanced_accuracy"
                ],
                "baseline_recording_macro_f1": ev_base["recording_mean_proba"][
                    "macro_f1"
                ],
                "baseline_ece": ev_base["calibration"]["ece"],
                "cnn_minus_baseline_macro_f1": (
                    ev_cnn["segment"]["macro_f1"] - ev_base["segment"]["macro_f1"]
                ),
            }
        )
        print(
            f"{tag:>8s}: CNN {rows[-1]['cnn_segment_macro_f1']:.4f} vs baseline "
            f"{rows[-1]['baseline_segment_macro_f1']:.4f} "
            f"(delta {rows[-1]['cnn_minus_baseline_macro_f1']:+.4f})",
            flush=True,
        )

    _write(
        results / f"cnn_snr_sweep{_suffix()}.json",
        {
            "question": (
                "does the CNN beat the handcrafted baseline under the SNR "
                "sweep (the knowledge pack's kill criterion)"
            ),
            "cnn_seed": SEEDS[0],
            "cnn_best_epoch": run.best_epoch,
            "rows": rows,
        },
        {
            "experiment": EXPERIMENT_ID + "-sweep",
            "pooling": POOLING,
            "seed": SEEDS[0],
            "epochs": epochs,
            "cap": CAP,
            "baseline_model": BASELINE_MODEL,
            "noise_levels": list(NOISE_LEVELS),
        },
    )


def stage_shuffle_null(work: Path, results: Path, epochs: int, n_shuffles: int) -> None:
    """The CNN's label-shuffle null distribution, with retained agreement.

    Needed because the two shuffles in `stage_main` came out at balanced
    accuracy 0.332 and 0.700, and 0.700 is above the *baseline's* 20-draw null
    maximum of 0.612. With two draws that is unresolved, and an unresolved
    above-chance control reads as possible leakage. This stage measures the
    CNN's own null with the retained agreement of each permutation printed
    next to its score, using the **same generator as the baseline's**
    (`default_rng([seed, 5])`) so the two arms' draws are comparable.
    """
    train_img = load_image_table(work / "images_train.npz")
    val_img = load_image_table(work / "images_val.npz")
    truth = train_img.label_of_recording()
    rows = []
    for i in range(n_shuffles):
        s = 1000 + i
        shuffled = kc.shuffle_image_labels(train_img, np.random.default_rng([s, 5]))
        after = shuffled.label_of_recording()
        agree = float(np.mean([after[r] == v for r, v in truth.items()]))
        run = kc.train_cnn(
            shuffled,
            val_img,
            kc.CnnConfig(
                seed=SEEDS[0],
                epochs=epochs,
                max_per_recording=CAP,
                pooling=POOLING,
            ),
            verbose=False,
        )
        ev = kc.evaluate_cnn(
            f"cnn_shuffle_null{s}",
            run,
            val_img,
            np.random.default_rng([s, 27]),
            n_resamples=200,
        )
        rows.append(
            {
                "shuffle_seed": s,
                "retained_agreement": agree,
                "best_epoch": run.best_epoch,
                "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
                "segment_macro_f1": ev["segment"]["macro_f1"],
                "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
            }
        )
        print(
            f"cnn shuffle {s}: agreement {agree:.3f} -> bal acc "
            f"{rows[-1]['segment_balanced_accuracy']:.4f} macro-F1 "
            f"{rows[-1]['segment_macro_f1']:.4f}",
            flush=True,
        )
    bal = np.array([r["segment_balanced_accuracy"] for r in rows])
    f1 = np.array([r["segment_macro_f1"] for r in rows])
    _write(
        results / f"cnn_shuffle_null{_suffix()}.json",
        {
            "question": (
                "is the CNN's label-shuffle control at chance, or did the two "
                "draws in cnn_vs_baseline.json indicate leakage"
            ),
            "note": (
                "the same permutation generator as the baseline's "
                "shuffle_null_distribution.json, so draws with the same seed "
                "are the same relabelling"
            ),
            "comparison_note": (
                "cnn_true_label_macro_f1_for_comparison is a cross-reference "
                "to the 5-seed mean measured in cnn_vs_baseline*.json for the "
                "same pooling, not a measurement of this stage"
            ),
            "runs": rows,
            "null_summary": {
                "balanced_accuracy": {
                    "mean": float(bal.mean()),
                    "std": float(bal.std()),
                    "min": float(bal.min()),
                    "max": float(bal.max()),
                },
                "macro_f1": {
                    "mean": float(f1.mean()),
                    "std": float(f1.std()),
                    "min": float(f1.min()),
                    "max": float(f1.max()),
                },
            },
            "cnn_true_label_macro_f1_for_comparison": (
                TRUE_LABEL_MACRO_F1_BY_POOLING[POOLING]
            ),
        },
        {
            "experiment": EXPERIMENT_ID + "-shuffle-null",
            "seed": SEEDS[0],
            "epochs": epochs,
            "cap": CAP,
            "n_shuffles": n_shuffles,
        },
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "experiments" / EXPERIMENT_ID))
    p.add_argument(
        "--stage", default="main", choices=["main", "sweep", "shuffle-null"]
    )
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-shuffles", type=int, default=6)
    p.add_argument(
        "--pooling", default="global_avg",
        choices=["global_avg", "time_avg_keep_doppler"],
    )
    args = p.parse_args(argv)
    global POOLING  # noqa: PLW0603 - one process-wide run configuration
    POOLING = args.pooling
    work, results = Path(args.work_dir), Path(args.results_dir)
    if args.stage == "main":
        stage_main(work, results, args.epochs)
    elif args.stage == "sweep":
        stage_sweep(work, results, args.epochs)
    else:
        stage_shuffle_null(work, results, args.epochs, args.n_shuffles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
