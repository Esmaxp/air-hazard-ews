#!/usr/bin/env python
"""Driver for the v2 visual-classifier experiments (task T-6-21).

Subcommands (run in this order):

    cache        decode Halmstad + AOD-4 crops once into a reusable crop cache
    audit-birds  write a montage of bird crops per source, for eyeballing
    baselines    trivial + handcrafted-SVM baselines on the cached splits
    ablate       run the recipe ablation grid (subsampled train set)
    final        train the chosen config with N seeds and save the weights
    install      publish one final run as models/visual_classifier.pth + metrics
    noise-check  pure-noise / flat-sky rejection control
    eval-ckpt    evaluate any existing checkpoint on the cached val split

Every subcommand writes JSON into `--results-dir` so the report can quote
numbers without re-running anything. Weights and caches are never committed.

Usage (repo root, from a worktree set AIREWS_DATA_ROOT to the main checkout):

    python scripts/train_visual_classifier_v2.py cache --cache-dir <dir>
    python scripts/train_visual_classifier_v2.py ablate --cache-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(_repo_root))

from airews.classify.visual_data_v2 import (  # noqa: E402
    SOURCE_AOD4,
    SOURCE_HALMSTAD,
    assert_no_source_group_overlap,
    build_crop_cache,
    cache_to_items,
    load_crop_cache,
    stratified_subsample,
)
from airews.classify.visual_trainer import (  # noqa: E402
    CLASS_NAMES,
    train_handcrafted_baseline,
    trivial_baseline_metrics,
)
from airews.classify.visual_trainer_v2 import (  # noqa: E402
    V2Config,
    evaluate_checkpoint,
    train_v2,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("visual_v2")


def _write(results_dir: Path, name: str, payload) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    p = results_dir / name
    p.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    logger.info("wrote %s", p)
    return p


# ------------------------------------------------------------------- cache
def cmd_cache(args) -> None:
    audit = assert_no_source_group_overlap(data_root=args.data_root)
    logger.info("split audit ok: %s", audit)
    metas = {}
    for split in args.splits:
        t0 = time.perf_counter()
        metas[split] = build_crop_cache(
            split,
            args.cache_dir,
            overwrite=args.overwrite,
            data_root=args.data_root,
            seed=args.seed,
            halmstad_frame_step=args.halmstad_frame_step,
        )
        metas[split]["decode_seconds"] = round(time.perf_counter() - t0, 1)
        logger.info("%s: n=%d (%.0f s)", split, metas[split]["n"],
                    metas[split]["decode_seconds"])
    _write(Path(args.results_dir), "cache_summary.json",
           {"split_audit": audit, "splits": {
               s: {k: v for k, v in m.items()
                   if k not in ("labels", "sources", "groups")} for s, m in metas.items()}})


# ------------------------------------------------------------- bird audit
def cmd_audit_birds(args) -> None:
    import cv2

    arr, records = load_crop_cache(args.cache_dir, args.split)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    summary = {}
    for source in (SOURCE_AOD4, SOURCE_HALMSTAD):
        idx = [i for i, r in enumerate(records)
               if r.source == source and r.label == args.label]
        if not idx:
            continue
        pick = rng.choice(idx, size=min(args.n, len(idx)), replace=False)
        cols = 10
        rows = int(np.ceil(len(pick) / cols))
        side = arr.shape[1]
        sheet = np.full((rows * side, cols * side, 3), 255, dtype=np.uint8)
        for k, i in enumerate(pick):
            r, c = divmod(k, cols)
            sheet[r * side:(r + 1) * side, c * side:(c + 1) * side] = arr[i]
        path = out_dir / f"audit_{args.label}_{source}_{args.split}.png"
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        # Simple numeric description of each crop, to pair with the montage.
        lum = arr[pick].mean(axis=3).reshape(len(pick), -1)
        summary[source] = {
            "n_total": len(idx),
            "n_shown": int(len(pick)),
            "montage": str(path),
            "mean_luminance": round(float(lum.mean()), 1),
            "median_luminance": round(float(np.median(lum)), 1),
            "frac_crops_mean_lum_gt_170": round(float((lum.mean(axis=1) > 170).mean()), 3),
            "mean_lum_std_within_crop": round(float(lum.std(axis=1).mean()), 1),
            "groups": len({records[i].group for i in idx}),
        }
        logger.info("%s %s: %s", args.label, source, summary[source])
    _write(out_dir, f"audit_{args.label}_{args.split}.json", summary)


# --------------------------------------------------------------- baselines
def cmd_baselines(args) -> None:
    tr_arr, tr_rec = load_crop_cache(args.cache_dir, "train")
    va_arr, va_rec = load_crop_cache(args.cache_dir, "val")
    val_items = cache_to_items(va_arr, va_rec)
    rng = np.random.default_rng(args.seed)
    sub = stratified_subsample(tr_rec, args.svm_train_crops, rng)
    train_items = cache_to_items(tr_arr, tr_rec, sub)
    logger.info("handcrafted SVM on %d train / %d val crops", len(train_items), len(val_items))
    t0 = time.perf_counter()
    hc = train_handcrafted_baseline(train_items, val_items, CLASS_NAMES)
    hc["svm_train_crops"] = len(train_items)
    hc["svm_train_subsample_of"] = len(tr_rec)
    hc["seconds"] = round(time.perf_counter() - t0, 1)
    triv = trivial_baseline_metrics(val_items, CLASS_NAMES)
    # Also the "always drone" variant named in ADR-005 Section 6.
    always_drone = {
        "strategy": "always predict 'drone'",
        "accuracy": round(
            sum(1 for i in val_items if i.label == "drone") / len(val_items), 4),
        "macro_f1": None,
    }
    _write(Path(args.results_dir), "baselines.json",
           {"trivial": triv, "always_drone": always_drone, "handcrafted_svm": hc})


# ---------------------------------------------------------------- ablation
#: The ablation grid. Each entry is (run_id, overrides on the base config).
#: A0 is v1's recipe on the combined data; A1..A7 change exactly one thing
#: relative to the row named in `docs/reports/visual-classifier-v2.md`.
ABLATIONS: tuple[tuple[str, dict], ...] = (
    ("A0_v1recipe_both", {"aug": "v1", "schedule": "v1_step", "select_on": "val_loss",
                          "label_smoothing": 0.0, "lr": 1e-4}),
    ("A1_v1recipe_halmstad", {"aug": "v1", "schedule": "v1_step", "select_on": "val_loss",
                              "label_smoothing": 0.0, "lr": 1e-4, "sources": "halmstad"}),
    ("A2_strongaug_both", {"aug": "strong"}),
    ("A3_silhouette_both", {"aug": "strong_silhouette"}),
    ("A4_silhouette_sampler", {"aug": "strong_silhouette", "balance": "sampler"}),
    ("A5_silhouette_nobalance", {"aug": "strong_silhouette", "balance": "none"}),
    ("A6_silhouette_128px", {"aug": "strong_silhouette", "input_size_px": 128}),
    ("A7_silhouette_resnet18", {"aug": "strong_silhouette", "backbone": "resnet18"}),
    ("A8_silhouette_aod4only", {"aug": "strong_silhouette", "sources": "aod4"}),
    ("A9_label_shuffle_control", {"aug": "strong_silhouette", "shuffle_labels": True,
                                  "epochs": 4, "patience": 4}),
)


def _base_config(args) -> V2Config:
    return V2Config(
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        train_subsample=args.train_subsample,
        halmstad_frame_step=args.halmstad_frame_step,
        batch_size=args.batch_size,
    )


def cmd_ablate(args) -> None:
    tr_arr, tr_rec = load_crop_cache(args.cache_dir, "train")
    va_arr, va_rec = load_crop_cache(args.cache_dir, "val")
    results_dir = Path(args.results_dir)
    base = _base_config(args)
    wanted = set(args.only) if args.only else None
    out: list[dict] = []
    for run_id, overrides in ABLATIONS:
        if wanted is not None and run_id not in wanted:
            continue
        per_run = results_dir / "ablations" / f"{run_id}.json"
        if per_run.is_file() and not args.overwrite:
            logger.info("%s: already done, skipping", run_id)
            out.append(json.loads(per_run.read_text(encoding="utf-8"))["summary"])
            continue
        cfg = replace(base, **overrides)
        logger.info("=== %s (hash %s) %s", run_id, cfg.config_hash(), overrides)
        res = train_v2(
            cfg, train_arr=tr_arr, train_records=tr_rec,
            val_arr=va_arr, val_records=va_rec, run_id=run_id,
            experiment_id=args.experiment_id,
            per_source_metrics=False,
            val_subsample=args.val_subsample,
        )
        payload = {"summary": res.summary(), "overrides": overrides,
                   "config": asdict(cfg), "result": asdict(res),
                   "val_subsample": args.val_subsample}
        per_run.parent.mkdir(parents=True, exist_ok=True)
        per_run.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
        out.append(res.summary())
        logger.info("%s -> %s", run_id, res.summary())
    _write(results_dir, "ablation_summary.json", out)


# ------------------------------------------------------------------- final
def cmd_final(args) -> None:
    tr_arr, tr_rec = load_crop_cache(args.cache_dir, "train")
    va_arr, va_rec = load_crop_cache(args.cache_dir, "val")
    results_dir = Path(args.results_dir)
    overrides = dict(json.loads(args.overrides)) if args.overrides else {}
    summaries = []
    best_f1 = -1.0
    for seed in args.seeds:
        cfg = V2Config(
            seed=seed, epochs=args.epochs, patience=args.patience,
            train_subsample=None, halmstad_frame_step=args.halmstad_frame_step,
            batch_size=args.batch_size, **overrides,
        )
        run_id = f"final_seed{seed}"
        per_run = results_dir / "final" / f"{run_id}.json"
        if per_run.is_file() and not args.overwrite:
            logger.info("%s already done", run_id)
            payload = json.loads(per_run.read_text(encoding="utf-8"))
            summaries.append(payload["summary"])
            best_f1 = max(best_f1, payload["summary"]["macro_f1"])
            continue
        logger.info("=== %s (hash %s)", run_id, cfg.config_hash())
        # Only the best seed's weights are kept as the shipped model.
        res = train_v2(
            cfg, train_arr=tr_arr, train_records=tr_rec, val_arr=va_arr,
            val_records=va_rec, run_id=run_id, experiment_id=args.experiment_id,
            output_dir=args.weights_tmp_dir, save_weights=True,
        )
        per_run.parent.mkdir(parents=True, exist_ok=True)
        per_run.write_text(
            json.dumps({"summary": res.summary(), "config": asdict(cfg),
                        "result": asdict(res)}, indent=1, default=str) + "\n",
            encoding="utf-8")
        tmp = Path(args.weights_tmp_dir) / "visual_classifier.pth"
        tmp.replace(Path(args.weights_tmp_dir) / f"visual_classifier_{run_id}.pth")
        summaries.append(res.summary())
        logger.info("%s -> %s", run_id, res.summary())
    f1s = [s["macro_f1"] for s in summaries]
    _write(results_dir, "final_summary.json", {
        "runs": summaries,
        "n_seeds": len(summaries),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
        "macro_f1_min": round(float(np.min(f1s)), 4),
        "macro_f1_max": round(float(np.max(f1s)), 4),
        "bird_recall_mean": round(float(np.mean([s["bird_recall"] for s in summaries])), 4),
    })


# --------------------------------------------------------------- eval-ckpt
def cmd_eval_ckpt(args) -> None:
    arr, rec = load_crop_cache(args.cache_dir, args.split)
    res = evaluate_checkpoint(args.weights, arr, rec, input_size_px=args.input_size_px)
    name = Path(args.weights).stem
    _write(Path(args.results_dir), f"eval_{name}_{args.split}.json", res)
    logger.info("%s on %s: macro-F1 %.4f bird recall %.4f", args.weights, args.split,
                res["val_metrics"]["macro_f1"],
                res["val_metrics"]["per_class"]["bird"]["recall"])


# ----------------------------------------------------------------- install
def cmd_install(args) -> None:
    """Copy one final run's weights to `models/visual_classifier.pth` + metrics.

    The old weights must already be archived as `models/visual_classifier_v1.pth`;
    this refuses to overwrite the live file otherwise, so a rollback always exists.
    """
    import shutil

    models = Path(args.models_dir)
    live = models / "visual_classifier.pth"
    archived = models / "visual_classifier_v1.pth"
    if live.is_file() and not archived.is_file():
        raise SystemExit(
            f"refusing to overwrite {live}: archive the old weights as {archived} first "
            "(the demo must stay rollback-able, T-6-21 output 1)"
        )
    src = Path(args.weights)
    run = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    res, cfg = run["result"], run["config"]
    shutil.copyfile(src, live)
    metrics = {
        "experiment_id": res["experiment_id"],
        "run_id": res["run_id"],
        "config_hash": res["config_hash"],
        "git_commit": res["git_commit"],
        "seed": cfg["seed"],
        "backbone": cfg["backbone"],
        "input_size_px": cfg["input_size_px"],
        "class_names": list(CLASS_NAMES),
        "best_epoch": res["best_epoch"],
        "epochs_run": res["epochs_run"],
        "train_seconds": res["train_seconds"],
        "cpu_latency_ms": res["cpu_latency_ms"],
        "n_train": res["n_train"],
        "n_val": res["n_val"],
        "train_counts": res["train_counts"],
        "train_counts_by_source": res["train_counts_by_source"],
        "val_counts": res["val_counts"],
        "val_metrics": res["val_metrics"],
        "val_metrics_by_source": res["val_metrics_by_source"],
        "train_losses": res["train_losses"],
        "val_losses": res["val_losses"],
        "val_macro_f1_per_epoch": res["val_macro_f1_per_epoch"],
        "config": cfg,
        "data_sources": [
            "Halmstad drone dataset (Zenodo 10.5281/zenodo.5500576), "
            "docs/data_cards/halmstad_drone.md",
            "video_set.md cloud clips (background class)",
            "AOD-4 (Mendeley 10.17632/cd5z895tr2.1, CC BY 4.0), docs/data_cards/aod4.md "
            "-- attribution required; upstream third-party rights unverified",
        ],
        "report": "docs/reports/visual-classifier-v2.md",
        "previous_model": "models/visual_classifier_v1.pth (E-visual-v1, config hash a71373159dc0)",
    }
    (models / "visual_classifier.metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("installed %s -> %s", src, live)


# -------------------------------------------------------------- noise check
def cmd_noise_check(args) -> None:
    """Pure-noise and flat-sky inputs must not get a confident target class.

    A control from `docs/knowledge/classifier-ml.md` ("pure-noise input ->
    'unknown' or low confidence"), here as a histogram of the predicted class
    and its confidence for synthetic non-target crops.
    """
    import torch

    from airews.classify.visual_trainer_v2 import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        load_checkpoint_model,
    )

    rng = np.random.default_rng(args.seed)
    kinds = {
        "uniform_noise": rng.integers(0, 256, (args.n, 96, 96, 3), dtype=np.uint8),
        "flat_grey": np.full((args.n, 96, 96, 3), 128, dtype=np.uint8),
        "bright_sky_gradient": np.clip(
            np.linspace(150, 255, 96)[None, :, None, None]
            + rng.normal(0, 6, (args.n, 96, 96, 3)), 0, 255).astype(np.uint8),
    }
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    out: dict = {}
    for label, w in zip(args.labels, args.weights, strict=True):
        model, meta = load_checkpoint_model(w)
        size = int(meta["input_size_px"])
        per_kind = {}
        for kind, batch in kinds.items():
            import cv2

            arr = np.stack([
                (cv2.resize(c, (size, size)).astype(np.float32) / 255.0 - mean) / std
                for c in batch
            ]).transpose(0, 3, 1, 2)
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(arr)), dim=1).numpy()
            top = probs.argmax(axis=1)
            names = [meta["class_names"][i] for i in top]
            per_kind[kind] = {
                "share": {n: round(names.count(n) / len(names), 4) for n in set(names)},
                "mean_top_confidence": round(float(probs.max(axis=1).mean()), 4),
                "share_confident_target": round(float(np.mean([
                    n != "background" and p >= args.threshold
                    for n, p in zip(names, probs.max(axis=1), strict=True)
                ])), 4),
            }
        out[label] = {"weights": str(w), "input_size_px": size, "kinds": per_kind}
        logger.info("%s: %s", label, {k: v["share"] for k, v in per_kind.items()})
    _write(Path(args.results_dir), "noise_check.json", out)


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default="models/v2_cache")
    ap.add_argument("--results-dir", default="models/v2_results")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--halmstad-frame-step", type=int, default=10)
    ap.add_argument("--experiment-id", default="E-visual-v2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cache")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_cache)

    p = sub.add_parser("audit-birds")
    p.add_argument("--split", default="train")
    p.add_argument("--label", default="bird")
    p.add_argument("--n", type=int, default=60)
    p.set_defaults(func=cmd_audit_birds)

    p = sub.add_parser("baselines")
    p.add_argument("--svm-train-crops", type=int, default=8000)
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("ablate")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-subsample", type=int, default=6000)
    p.add_argument("--val-subsample", type=int, default=3000)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("final")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--overrides", default=None, help="JSON dict of V2Config overrides")
    p.add_argument("--weights-tmp-dir", default="models/v2_weights")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_final)

    p = sub.add_parser("install")
    p.add_argument("--weights", required=True, help="the chosen final run's .pth")
    p.add_argument("--run-json", required=True, help="that run's results/final/<run>.json")
    p.add_argument("--models-dir", default="models")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("noise-check")
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_noise_check)

    p = sub.add_parser("eval-ckpt")
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--input-size-px", type=int, default=None)
    p.set_defaults(func=cmd_eval_ckpt)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
