"""Run T-6-13's real-trained KTH drone/bird baseline and all of its controls.

Stages (each writes one JSON under `--results-dir`, which is
`experiments/E4-kth-baseline-v1/` for the committed evidence):

    select    every candidate trained on train, scored on validation
    final     the chosen model over several seeds, calibration, importance,
              latency, and the threshold diagnostic
    controls  label shuffle, leave-one-drone-type-out, mixed-gull sensitivity
    sweep     the SNR sweep over the pre-extracted noisy validation tables
    noise     the pure-noise rejection control
    addenda   end-to-end latency, the binomial interval for the per-recording
              result, and the seed spread of a stochastic model
    shuffle-null  the label-shuffle control's null distribution over many
              permutations, with each draw's retained agreement

Feature tables come from `scripts/extract_kth_features.py` and live in
`--work-dir` (an artefact directory, never committed, never under `data/`).

Nothing here reads the test split: `extract_split` refuses it and this script
never names it.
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
from airews.classify.kth_features import (  # noqa: E402
    load_feature_table,
    subsample_per_recording,
)
from experiments.runner import config_hash, git_commit  # noqa: E402

EXPERIMENT_ID = "E4-kth-baseline-v1"

#: [A] Frozen training configuration. Chosen before any validation number was
#: read, except where the report says otherwise, and not re-tuned afterwards.
FROZEN = {
    "experiment_id": EXPERIMENT_ID,
    "split_manifest": "src/airews/data/manifests/kth_split_v1.json",
    "train_split": "train",
    "selection_split": "val",
    "max_per_recording": 200,
    "decision_threshold": kb.DECISION_THRESHOLD,
    "calibration": "CalibratedClassifierCV(method=sigmoid, cv=GroupKFold(5) by recording_id)",
    "scaler": "StandardScaler fitted on train only",
    "class_weight": "balanced",
    "include_edge_segments": False,
    "feature_set": "airews.imgproc.features.FEATURE_NAMES (15, T-6-12)",
    "recording_decision_rule": "mean of per-segment P(drone) >= threshold",
    "seeds": [11, 22, 33, 42, 7],
    "bootstrap_resamples": 2000,
    "bootstrap_unit": "recording",
}

NOISE_LEVELS = (0.0, 5.0, 10.0, 15.0, 20.0)


def _env() -> dict[str, Any]:
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _stamp(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "git_commit": git_commit(REPO_ROOT),
        "config_hash": config_hash(FROZEN),
        "frozen_config": FROZEN,
        "environment": _env(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_stamp(payload), indent=2, default=str), encoding="utf-8")
    print(f"wrote {path.name}")
    return path


def _tables(work: Path, cap: int | None = None) -> tuple[Any, Any]:
    train = load_feature_table(work / "features_train.npz")
    val = load_feature_table(work / "features_val.npz")
    cap = FROZEN["max_per_recording"] if cap is None else cap
    return subsample_per_recording(train, int(cap)), val


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def stage_select(work: Path, results: Path, seed: int) -> None:
    train, val = _tables(work)
    rows = []
    for name in kb.MODEL_NAMES:
        t0 = time.perf_counter()
        model = kb.fit_model(kb.build_model(name, seed), train)
        fit_s = time.perf_counter() - t0
        ev = kb.evaluate(
            name, model, val, np.random.default_rng([seed, 1]), n_resamples=1000
        )
        row = ev.as_dict()
        row["train_seconds"] = round(fit_s, 2)
        if name == "single_feature":
            row["chosen_feature"] = {
                "feature": model.feature_name_,
                "threshold": model.threshold_,
                "sign": model.sign_,
                "train_balanced_accuracy": model.train_balanced_accuracy_,
                "ranking_top5": model.ranking_[:5],
            }
        rows.append(row)
        print(
            f"{name:15s} seg macro-F1 {row['segment']['macro_f1']:.4f}  "
            f"rec macro-F1 {row['recording_mean_proba']['macro_f1']:.4f}  "
            f"ECE {row['calibration']['ece']:.4f}  {fit_s:.1f} s"
        )
    _write(
        results / "selection.json",
        {
            "question": "which classical model, selected on validation only",
            "seed": seed,
            "train_summary": kb.summarise_table(train),
            "val_summary": kb.summarise_table(val),
            "train_feature_summary": kb.feature_summary(train),
            "val_feature_summary": kb.feature_summary(val),
            "models": rows,
        },
    )


def stage_final(work: Path, results: Path, model_name: str) -> None:
    train, val = _tables(work)
    runs = []
    best_model = None
    for seed in FROZEN["seeds"]:
        t0 = time.perf_counter()
        model = kb.fit_model(kb.build_model(model_name, seed), train)
        fit_s = time.perf_counter() - t0
        ev = kb.evaluate(model_name, model, val, np.random.default_rng([seed, 2]))
        row = ev.as_dict()
        row["seed"] = seed
        row["train_seconds"] = round(fit_s, 2)
        runs.append(row)
        print(
            f"seed {seed}: seg macro-F1 {row['segment']['macro_f1']:.4f}  "
            f"rec macro-F1 {row['recording_mean_proba']['macro_f1']:.4f}  "
            f"ECE {row['calibration']['ece']:.4f}"
        )
        if seed == FROZEN["seeds"][0]:
            best_model = model

    assert best_model is not None
    rng = np.random.default_rng([20261202, 3])
    importance = kb.permutation_importance_macro_f1(best_model, val, rng)
    latency = kb.cpu_latency(best_model, val.x, n=200)

    # Threshold diagnostic: reported, never used to move the frozen 0.5.
    p = kb.drone_probability(best_model, val.x)
    thresholds = []
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        seg = kb.segment_metrics(val.y, (p >= thr).astype(np.int8))
        rec = kb.recording_scores(val, p, threshold=float(thr))
        thresholds.append(
            {
                "threshold": float(thr),
                "segment_macro_f1": seg["macro_f1"],
                "segment_balanced_accuracy": seg["balanced_accuracy"],
                "recording_macro_f1": kb.segment_metrics(
                    rec["y_true"], rec["y_pred_mean_proba"]
                )["macro_f1"],
            }
        )

    # Uncapped-train sensitivity: is the per-recording cap doing the work?
    full_train = load_feature_table(work / "features_train.npz")
    uncapped = None
    if model_name != "rbf_svm":
        t0 = time.perf_counter()
        m2 = kb.fit_model(kb.build_model(model_name, FROZEN["seeds"][0]), full_train)
        ev2 = kb.evaluate(
            model_name + "_uncapped",
            m2,
            val,
            np.random.default_rng([20261202, 4]),
            n_resamples=500,
        )
        uncapped = ev2.as_dict()
        uncapped["train_seconds"] = round(time.perf_counter() - t0, 2)

    macro = [r["segment"]["macro_f1"] for r in runs]
    rec_macro = [r["recording_mean_proba"]["macro_f1"] for r in runs]
    _write(
        results / "final.json",
        {
            "question": "the deliverable baseline on validation, over seeds",
            "model": model_name,
            "n_seeds": len(FROZEN["seeds"]),
            "train_summary": kb.summarise_table(train),
            "val_summary": kb.summarise_table(val),
            "runs": runs,
            "seed_spread": {
                "segment_macro_f1_mean": float(np.mean(macro)),
                "segment_macro_f1_std": float(np.std(macro)),
                "segment_macro_f1_values": macro,
                "recording_macro_f1_mean": float(np.mean(rec_macro)),
                "recording_macro_f1_std": float(np.std(rec_macro)),
                "recording_macro_f1_values": rec_macro,
            },
            "permutation_importance_val": importance,
            "cpu_latency_predict_only": latency,
            "threshold_diagnostic_val": thresholds,
            "threshold_note": (
                "diagnostic only; the frozen configuration keeps "
                f"{kb.DECISION_THRESHOLD} (rule 11: no threshold is tuned here "
                "and then reused on test)"
            ),
            "uncapped_train_sensitivity": uncapped,
        },
    )


def stage_controls(work: Path, results: Path, model_name: str) -> None:
    train, val = _tables(work)
    seed0 = FROZEN["seeds"][0]

    # --- control 1: label shuffle, at recording level, several seeds -------- #
    shuffles = []
    for s in (101, 202, 303):
        rng = np.random.default_rng([s, 5])
        shuffled = kb.label_shuffle(train, rng)
        model = kb.fit_model(kb.build_model(model_name, seed0), shuffled)
        ev = kb.evaluate(
            f"label_shuffle_seed{s}",
            model,
            val,
            np.random.default_rng([s, 6]),
            n_resamples=500,
        )
        row = ev.as_dict()
        row["shuffle_seed"] = s
        row["shuffle_meta"] = shuffled.meta["label_shuffle"]
        shuffles.append(row)
        print(
            f"shuffle {s}: seg macro-F1 {row['segment']['macro_f1']:.4f}  "
            f"bal acc {row['segment']['balanced_accuracy']:.4f}"
        )

    # --- control 2: leave-one-drone-type-out -------------------------------- #
    types = kb.drone_types_in(train)
    lodto = []
    for raw, ids in types.items():
        held = train.only_recordings(ids)
        rest = train.without_recordings(ids)
        if len(rest.recording_class_counts()) < 2 or rest.recording_class_counts()["drone"] == 0:
            continue
        model = kb.fit_model(kb.build_model(model_name, seed0), rest)
        p_held = kb.drone_probability(model, held.x)
        pred_held = (p_held >= kb.DECISION_THRESHOLD).astype(np.int8)
        rec_held = kb.recording_scores(held, p_held)
        ev_val = kb.evaluate(
            f"lodto_{raw}_val",
            model,
            val,
            np.random.default_rng([seed0, 7]),
            n_resamples=500,
        ).as_dict()
        lodto.append(
            {
                "held_out_type": raw,
                "held_out_recording_ids": ids,
                "held_out_segments": len(held),
                "train_recordings_left": len(rest.recordings),
                "held_out_segment_recall": float(np.mean(pred_held == 1)),
                "held_out_recording_recall": float(
                    np.mean(rec_held["y_pred_mean_proba"] == 1)
                ),
                "held_out_mean_drone_proba": float(np.mean(p_held)),
                "val_segment_macro_f1": ev_val["segment"]["macro_f1"],
                "val_bird_recall": ev_val["segment"]["per_class"]["bird"]["recall"],
                "val_drone_recall": ev_val["segment"]["per_class"]["drone"]["recall"],
            }
        )
        print(
            f"LODTO {raw}: held-out drone recall per segment "
            f"{lodto[-1]['held_out_segment_recall']:.4f}, per recording "
            f"{lodto[-1]['held_out_recording_recall']:.4f}"
        )

    # --- control 3: mixed-gull sensitivity ---------------------------------- #
    mixed_ids = kb.mixed_species_recordings(train)
    mixed_val_ids = kb.mixed_species_recordings(val)
    without = train.without_recordings(mixed_ids) if mixed_ids else train
    model_with = kb.fit_model(kb.build_model(model_name, seed0), train)
    model_without = kb.fit_model(kb.build_model(model_name, seed0), without)
    mixed = {
        "mixed_species_recordings_in_train": mixed_ids,
        "mixed_species_recordings_in_val": mixed_val_ids,
        "note": (
            "ADR-002 Section 2a asks for metrics with and without mixed-gull "
            "recordings. The frozen val split contains none of them, so the "
            "sensitivity that can be measured here is to their presence in "
            "*training*: the same validation set, scored by a model trained "
            "with and without them."
        ),
        "with_mixed_in_train": kb.evaluate(
            "with_mixed", model_with, val, np.random.default_rng([seed0, 8]), n_resamples=500
        ).as_dict(),
        "without_mixed_in_train": kb.evaluate(
            "without_mixed",
            model_without,
            val,
            np.random.default_rng([seed0, 8]),
            n_resamples=500,
        ).as_dict(),
        "train_summary_without_mixed": kb.summarise_table(without),
    }
    print(
        "mixed-gull sensitivity: with "
        f"{mixed['with_mixed_in_train']['segment']['macro_f1']:.4f} vs without "
        f"{mixed['without_mixed_in_train']['segment']['macro_f1']:.4f}"
    )

    _write(
        results / "controls.json",
        {
            "question": "the three ADR-002 / knowledge-pack controls",
            "model": model_name,
            "label_shuffle": {
                "chance_macro_f1_note": (
                    "chance for a 2-class problem with a balanced metric is "
                    "about 0.5 balanced accuracy; macro-F1 at chance is lower "
                    "than 0.5 on an imbalanced set because the minority class "
                    "F1 collapses"
                ),
                "runs": shuffles,
            },
            "leave_one_drone_type_out": {
                "drone_types_in_train": types,
                "runs": lodto,
            },
            "mixed_gull_sensitivity": mixed,
        },
    )


def stage_sweep(work: Path, results: Path, model_name: str) -> None:
    train, val = _tables(work)
    seed0 = FROZEN["seeds"][0]
    model = kb.fit_model(kb.build_model(model_name, seed0), train)
    baseline_sf = kb.fit_model(kb.build_model("single_feature", seed0), train)
    rows = []
    for level in (None, *NOISE_LEVELS):
        if level is None:
            table, tag = val, "clean"
        else:
            path = work / f"features_val_noise{level:+g}.npz"
            if not path.is_file():
                print(f"missing {path.name}; skipping")
                continue
            table, tag = load_feature_table(path), f"{level:+g} dB"
        for name, m in (("model", model), ("single_feature", baseline_sf)):
            ev = kb.evaluate(
                f"{tag}:{name}",
                m,
                table,
                np.random.default_rng([seed0, 9]),
                n_resamples=500,
            ).as_dict()
            rows.append(
                {
                    "noise_rel_db": level,
                    "arm": name if name != "model" else model_name,
                    "median_peak_excess_db": float(np.median(table.x[:, 0])),
                    "segment_macro_f1": ev["segment"]["macro_f1"],
                    "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
                    "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
                    "bird_recall": ev["segment"]["per_class"]["bird"]["recall"],
                    "drone_recall": ev["segment"]["per_class"]["drone"]["recall"],
                    "ece": ev["calibration"]["ece"],
                    "ci_segment_macro_f1": ev["confidence_intervals"][
                        "segment_macro_f1"
                    ]["ci95"],
                }
            )
            print(
                f"{tag:>8s} {rows[-1]['arm']:15s} seg macro-F1 "
                f"{rows[-1]['segment_macro_f1']:.4f}  peak_excess median "
                f"{rows[-1]['median_peak_excess_db']:.1f} dB"
            )
    _write(
        results / "snr_sweep.json",
        {
            "question": "how the baseline degrades as noise is injected",
            "model": model_name,
            "sweep_parameter": (
                "noise_rel_db: added complex Gaussian noise power relative to "
                "the segment's own median |x|^2 (see kth_features.inject_noise); "
                "the measured consequence is the median peak_excess_db column"
            ),
            "noise_seed": 20261202,
            "rows": rows,
        },
    )


def stage_noise(work: Path, results: Path, model_name: str) -> None:
    train, val = _tables(work)
    seed0 = FROZEN["seeds"][0]
    model = kb.fit_model(kb.build_model(model_name, seed0), train)
    rng = np.random.default_rng([20261202, 10])
    noise_table = kb.pure_noise_table(300, rng)
    p = kb.drone_probability(model, noise_table.x)
    conf = np.maximum(p, 1.0 - p)
    _write(
        results / "pure_noise_control.json",
        {
            "question": (
                "does the baseline reject target-free input, or is it "
                "confidently wrong on noise (knowledge pack control 4)"
            ),
            "model": model_name,
            "n_segments": len(noise_table),
            "mean_drone_proba": float(np.mean(p)),
            "median_drone_proba": float(np.median(p)),
            "fraction_called_drone": float(np.mean(p >= kb.DECISION_THRESHOLD)),
            "mean_confidence": float(np.mean(conf)),
            "fraction_confidence_above_0_9": float(np.mean(conf > 0.9)),
            "note": (
                "the baseline is 2-class and has no reject option, so this is "
                "a measurement of over-confidence, not a pass/fail test"
            ),
            "val_mean_confidence_for_comparison": float(
                np.mean(
                    np.maximum(
                        kb.drone_probability(model, val.x),
                        1.0 - kb.drone_probability(model, val.x),
                    )
                )
            ),
        },
    )


def stage_shuffle_null(work: Path, results: Path, model_name: str, n_shuffles: int) -> None:
    """The label-shuffle control's **null distribution**, not three draws of it.

    Why this stage exists. A recording-level label shuffle permutes 31 drone
    and 40 bird labels over 71 recordings, so the shuffled labelling keeps the
    true label of a random subset of recordings: the expected agreement is
    (31^2 + 40^2) / 71^2 = 0.508, and the count of correctly-relabelled drone
    recordings is hypergeometric with standard deviation about 2.6 of 31. A
    single shuffle therefore carries real residual signal - positive or
    negative - and its balanced accuracy is **not** an estimate of chance.

    This was found the hard way: the CNN stretch's second shuffle reached
    balanced accuracy 0.700, which looks like leakage until the retained
    agreement of that particular permutation (55%) is read off. So the control
    is reported here as a distribution over `n_shuffles` permutations, with
    each draw's retained agreement next to its score, and the true-label
    result is judged against that distribution the way a permutation test
    should be.
    """
    train, val = _tables(work)
    seed0 = FROZEN["seeds"][0]
    truth = train.label_of_recording()
    rows = []
    for i in range(n_shuffles):
        s = 1000 + i
        rng = np.random.default_rng([s, 5])
        shuffled = kb.label_shuffle(train, rng)
        after = shuffled.label_of_recording()
        agree = float(
            np.mean([after[r] == v for r, v in truth.items()])
        )
        model = kb.fit_model(kb.build_model(model_name, seed0), shuffled)
        ev = kb.evaluate(
            f"shuffle{s}", model, val, np.random.default_rng([s, 6]), with_ci=False
        ).as_dict()
        rows.append(
            {
                "shuffle_seed": s,
                "n_recordings_relabelled": shuffled.meta["label_shuffle"][
                    "n_recordings_relabelled"
                ],
                "retained_agreement": agree,
                "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
                "segment_macro_f1": ev["segment"]["macro_f1"],
                "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
            }
        )
        print(
            f"shuffle {s}: agreement {agree:.3f} -> bal acc "
            f"{rows[-1]['segment_balanced_accuracy']:.4f} macro-F1 "
            f"{rows[-1]['segment_macro_f1']:.4f}",
            flush=True,
        )

    bal = np.array([r["segment_balanced_accuracy"] for r in rows])
    f1 = np.array([r["segment_macro_f1"] for r in rows])
    agr = np.array([r["retained_agreement"] for r in rows])
    true_model = kb.fit_model(kb.build_model(model_name, seed0), train)
    true_ev = kb.evaluate(
        model_name, true_model, val, np.random.default_rng([seed0, 7]), with_ci=False
    ).as_dict()
    true_f1 = float(true_ev["segment"]["macro_f1"])
    true_bal = float(true_ev["segment"]["balanced_accuracy"])
    _write(
        results / "shuffle_null_distribution.json",
        {
            "question": (
                "what is the label-shuffle control's null distribution, and "
                "does the true-label result lie outside it"
            ),
            "model": model_name,
            "n_shuffles": n_shuffles,
            "expected_agreement_by_arithmetic": (31**2 + 40**2) / 71**2,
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
                "retained_agreement": {
                    "mean": float(agr.mean()),
                    "std": float(agr.std()),
                    "min": float(agr.min()),
                    "max": float(agr.max()),
                },
                "correlation_agreement_vs_balanced_accuracy": float(
                    np.corrcoef(agr, bal)[0, 1]
                ),
            },
            "true_labels": {
                "segment_macro_f1": true_f1,
                "segment_balanced_accuracy": true_bal,
            },
            "permutation_test": {
                "n_shuffles_at_or_above_true_macro_f1": int(np.sum(f1 >= true_f1)),
                "n_shuffles_at_or_above_true_balanced_accuracy": int(
                    np.sum(bal >= true_bal)
                ),
                "p_value_upper_bound_macro_f1": float(
                    (np.sum(f1 >= true_f1) + 1) / (n_shuffles + 1)
                ),
            },
        },
    )


def stage_addenda(work: Path, results: Path, model_name: str) -> None:
    """Three numbers the other stages cannot produce on their own.

    1. End-to-end CPU latency on real segments: the spectrogram + CFAR +
       morphology + feature chain **plus** the classifier, which is what the
       demo would pay. `final.json`'s latency is the classifier alone.
    2. A Clopper-Pearson interval for the per-recording result. A bootstrap
       over 15 recordings that are all correct returns the degenerate
       [1.0, 1.0]; the binomial interval is the honest statement of what
       15/15 supports.
    3. The seed spread of a **stochastic** model. The chosen
       `HistGradientBoostingClassifier` is deterministic at this training size
       (its automatic early-stopping split only switches on above 10,000
       samples, and the capped train split has 9,511), so its 5-seed std of
       0.0 measures determinism rather than robustness. The random forest is
       genuinely stochastic, so its spread is a real seed-variance number for
       the same features and the same split.
    """
    import numpy as np

    from airews.data.kth import (
        cache_dir_for,
        iter_segments,
        load_index,
        resolve_data_root,
    )
    from airews.eval.metrics import clopper_pearson_interval
    from airews.imgproc.features import analyze_segment, feature_vector

    train, val = _tables(work)
    seed0 = FROZEN["seeds"][0]
    model = kb.fit_model(kb.build_model(model_name, seed0), train)

    # --- 1. end-to-end latency on real validation segments ----------------- #
    cache_dir = cache_dir_for(resolve_data_root())
    index = load_index(cache_dir)
    rid = val.recordings[-1]
    segments = []
    for seg in iter_segments(rid, cache_dir, index=index, include_edge=False):
        segments.append(seg)
        if len(segments) >= 60:
            break
    analyze_segment(segments[0])  # warm up
    t0 = time.perf_counter()
    for seg in segments:
        feature_vector(analyze_segment(seg).features)
    chain_ms = (time.perf_counter() - t0) / len(segments) * 1000.0
    vectors = np.vstack(
        [feature_vector(analyze_segment(s).features) for s in segments]
    )
    t0 = time.perf_counter()
    for i in range(len(segments)):
        model.predict_proba(vectors[i : i + 1])
    predict_ms = (time.perf_counter() - t0) / len(segments) * 1000.0
    t0 = time.perf_counter()
    model.predict_proba(vectors)
    predict_batch_ms = (time.perf_counter() - t0) / len(segments) * 1000.0

    # --- 2. binomial interval for the per-recording decision ---------------- #
    p = kb.drone_probability(model, val.x)
    rec = kb.recording_scores(val, p)
    correct = int(np.sum(rec["y_pred_mean_proba"] == rec["y_true"]))
    n_rec = len(rec["y_true"])
    lo, hi = clopper_pearson_interval(correct, n_rec)

    # --- 3. seed spread of a stochastic model ------------------------------- #
    rf_runs = []
    for seed in FROZEN["seeds"]:
        m = kb.fit_model(kb.build_model("random_forest", seed), train)
        ev = kb.evaluate(
            "random_forest",
            m,
            val,
            np.random.default_rng([seed, 11]),
            n_resamples=500,
        ).as_dict()
        rf_runs.append(
            {
                "seed": seed,
                "segment_macro_f1": ev["segment"]["macro_f1"],
                "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
                "ece": ev["calibration"]["ece"],
                "bird_recall": ev["segment"]["per_class"]["bird"]["recall"],
            }
        )
        print(f"random_forest seed {seed}: {rf_runs[-1]['segment_macro_f1']:.4f}")
    rf_vals = [r["segment_macro_f1"] for r in rf_runs]

    _write(
        results / "addenda.json",
        {
            "question": (
                "end-to-end latency, an honest interval for a 15/15 "
                "recording-level result, and a real seed spread"
            ),
            "model": model_name,
            "end_to_end_cpu_latency": {
                "recording_used": int(rid),
                "n_segments": len(segments),
                "image_chain_ms_per_segment": chain_ms,
                "classifier_ms_per_segment_batch1": predict_ms,
                "classifier_ms_per_segment_batched": predict_batch_ms,
                "total_ms_per_segment_batch1": chain_ms + predict_ms,
                "total_ms_per_segment_batched": chain_ms + predict_batch_ms,
                "note": (
                    "at batch 1 the classifier dominates, and that cost is "
                    "per-call overhead of the 5-member calibrated ensemble "
                    "rather than arithmetic: batching the same rows drops it "
                    "by a factor of ~40, below the image chain's cost. A demo "
                    "that classifies one segment at a time pays the batch-1 "
                    "figure; one that classifies a dwell's worth of segments "
                    "pays the batched figure"
                ),
            },
            "recording_level_binomial": {
                "correct": correct,
                "n_recordings": n_rec,
                "accuracy": correct / n_rec,
                "clopper_pearson_95": [lo, hi],
                "note": (
                    "the recording-level bootstrap returns [1.0, 1.0] because "
                    "every resample of an all-correct sample is all-correct; "
                    "this binomial interval is what 15/15 actually supports"
                ),
            },
            "stochastic_model_seed_spread": {
                "model": "random_forest",
                "runs": rf_runs,
                "segment_macro_f1_mean": float(np.mean(rf_vals)),
                "segment_macro_f1_std": float(np.std(rf_vals)),
            },
        },
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "select",
            "final",
            "controls",
            "sweep",
            "noise",
            "addenda",
            "shuffle-null",
        ],
    )
    p.add_argument("--work-dir", required=True)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "experiments" / EXPERIMENT_ID))
    p.add_argument("--model", default="random_forest")
    p.add_argument("--seed", type=int, default=FROZEN["seeds"][0])
    p.add_argument("--n-shuffles", type=int, default=20)
    args = p.parse_args(argv)

    work, results = Path(args.work_dir), Path(args.results_dir)
    if args.stage == "select":
        stage_select(work, results, args.seed)
    elif args.stage == "final":
        stage_final(work, results, args.model)
    elif args.stage == "controls":
        stage_controls(work, results, args.model)
    elif args.stage == "sweep":
        stage_sweep(work, results, args.model)
    elif args.stage == "noise":
        stage_noise(work, results, args.model)
    elif args.stage == "shuffle-null":
        stage_shuffle_null(work, results, args.model, args.n_shuffles)
    else:
        stage_addenda(work, results, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
