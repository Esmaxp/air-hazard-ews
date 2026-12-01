"""Evaluate the frozen visual classifier on the held-out test split (T-5-07).

This module is owned by eval-bench.  It loads the trained weights, runs
inference on the test split of the visual manifest, and reports confusion
matrix, per-class P/R/F1, accuracy, balanced accuracy and macro-F1.

The test split has NEVER been seen during training.  Configs are frozen
(config hash a71373159dc0 from T-5-04).  This script does not tune any
threshold or parameter on the test data.

Assumptions:
- [A] The weights file and the manifest were produced by T-5-04 / T-5-03
  and have not been modified since.
- [A] AIREWS_DATA_ROOT points to the data directory containing both
  halmstad_drone/extracted/ and video/ subdirectories.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def run_test_evaluation(
    weights_path: str | Path,
    *,
    data_root: str | Path | None = None,
    experiment_id: str = "E-visual-test-v1",
    device: str = "cpu",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load frozen weights and evaluate on the test split only.

    Returns a dict with all metrics, confusion matrix, and provenance.
    Does NOT modify the model or any config.
    """
    import torch

    from airews.classify.visual_trainer import (
        CLASS_NAMES,
        CropDataset,
        TrainConfig,
        _build_transforms,
        build_model,
        evaluate,
        load_crops,
        measure_cpu_latency,
        trivial_baseline_metrics,
    )

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    git_commit = _get_git_commit()

    # Load checkpoint to get the frozen config
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", {})
    saved_config_hash = checkpoint.get("config_hash", "unknown")
    saved_experiment_id = checkpoint.get("experiment_id", "unknown")

    logger.info("Loaded weights from %s", weights_path)
    logger.info("  Training config hash: %s", saved_config_hash)
    logger.info("  Training experiment ID: %s", saved_experiment_id)
    logger.info("  Saved class names: %s", checkpoint.get("class_names", "?"))

    # Reconstruct the config from the saved values
    config = TrainConfig(**{
        k: v for k, v in saved_config.items()
        if k in TrainConfig.__dataclass_fields__
    })

    # Verify config hash matches
    actual_config_hash = config.config_hash()
    logger.info("  Recomputed config hash: %s", actual_config_hash)
    if actual_config_hash != saved_config_hash:
        logger.warning(
            "Config hash mismatch: saved %s vs recomputed %s",
            saved_config_hash, actual_config_hash,
        )

    # Build model and load state dict
    model = build_model(len(CLASS_NAMES), config.backbone, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    # Load TEST split crops (never seen during training)
    logger.info("Loading test crops (frame_step=%d)...", config.frame_step)
    t0 = time.perf_counter()
    test_items = load_crops("test", config, data_root=data_root)
    load_time = time.perf_counter() - t0
    logger.info("Loaded %d test crops in %.1f s", len(test_items), load_time)

    test_counts = Counter(item.label for item in test_items)
    logger.info("Test counts: %s", dict(test_counts))

    # Build test dataset and loader
    test_transform = _build_transforms(config.input_size_px, augment=False)
    test_ds = CropDataset(test_items, CLASS_NAMES, test_transform)

    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=0,
    )

    # Evaluate
    logger.info("Running inference on test set...")
    t0 = time.perf_counter()
    test_metrics = evaluate(model, test_loader, CLASS_NAMES, device)
    eval_time = time.perf_counter() - t0
    logger.info("Evaluation done in %.1f s", eval_time)

    # Trivial baseline on test
    trivial = trivial_baseline_metrics(test_items, CLASS_NAMES)

    # CPU latency
    cpu_latency = measure_cpu_latency(model, config.input_size_px)

    # Assemble results
    result = {
        "experiment_id": experiment_id,
        "split": "test",
        "training_config_hash": saved_config_hash,
        "training_experiment_id": saved_experiment_id,
        "git_commit": git_commit,
        "weights_path": str(weights_path),
        "seed": config.seed,
        "frame_step": config.frame_step,
        "device": device,
        "n_test_crops": len(test_items),
        "test_counts": dict(test_counts),
        "load_time_s": round(load_time, 1),
        "eval_time_s": round(eval_time, 1),
        "cpu_latency_ms": cpu_latency,
        "test_metrics": test_metrics,
        "trivial_baseline": trivial,
        "val_metrics_from_checkpoint": checkpoint.get("val_metrics", {}),
    }

    # Save if requested
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved test results to %s", output_path)

    return result


def format_test_report(result: dict[str, Any]) -> str:
    """Format test-set evaluation results as a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("VISUAL CLASSIFIER TEST-SET EVALUATION")
    lines.append("=" * 60)
    lines.append(f"Experiment ID:        {result['experiment_id']}")
    lines.append(f"Training config hash: {result['training_config_hash']}")
    lines.append(f"Training experiment:  {result['training_experiment_id']}")
    lines.append(f"Git commit:           {result['git_commit']}")
    lines.append(f"Weights:              {result['weights_path']}")
    lines.append(f"Split:                {result['split']}")
    lines.append(f"Seed:                 {result['seed']}")
    lines.append(f"Frame step:           {result['frame_step']}")
    lines.append(f"Test crops:           {result['n_test_crops']}")
    lines.append(f"CPU latency:          {result['cpu_latency_ms']} ms/crop")
    lines.append("")

    lines.append("--- Test Counts ---")
    for cls, cnt in sorted(result["test_counts"].items()):
        lines.append(f"  {cls:<14} {cnt:>6}")
    lines.append("")

    tm = result["test_metrics"]
    lines.append("--- Test Metrics ---")
    lines.append(f"Accuracy:          {tm['accuracy']:.4f}")
    lines.append(f"Balanced accuracy: {tm['balanced_accuracy']:.4f}")
    lines.append(f"Macro precision:   {tm['macro_precision']:.4f}")
    lines.append(f"Macro recall:      {tm['macro_recall']:.4f}")
    lines.append(f"Macro F1:          {tm['macro_f1']:.4f}")
    lines.append("")

    lines.append(f"{'Class':<14} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>8}")
    lines.append("-" * 50)
    for name in tm["confusion_labels"]:
        pc = tm["per_class"][name]
        lines.append(
            f"{name:<14} {pc['precision']:8.4f} {pc['recall']:8.4f} "
            f"{pc['f1']:8.4f} {pc['support']:8d}"
        )
    lines.append("")

    # Confusion matrix
    labels = tm["confusion_labels"]
    lines.append("--- Confusion Matrix (rows=true, cols=predicted) ---")
    header = f"{'':>14} " + " ".join(f"{c[:8]:>8}" for c in labels)
    lines.append(header)
    for i, name in enumerate(labels):
        row = " ".join(f"{tm['confusion_matrix'][i][j]:8d}" for j in range(len(labels)))
        lines.append(f"{name:>14} {row}")
    lines.append("")

    # Comparison with val
    val_m = result.get("val_metrics_from_checkpoint", {})
    if val_m:
        lines.append("--- Val vs Test Comparison ---")
        lines.append(f"{'Metric':<24} {'Val':>8} {'Test':>8} {'Delta':>8}")
        lines.append("-" * 52)
        for key in ["accuracy", "balanced_accuracy", "macro_f1"]:
            v = val_m.get(key, 0.0)
            t = tm.get(key, 0.0)
            lines.append(f"{key:<24} {v:8.4f} {t:8.4f} {t - v:+8.4f}")
        lines.append("")

    # Trivial baseline
    tb = result["trivial_baseline"]
    lines.append("--- Trivial Baseline (test) ---")
    lines.append(f"Strategy:  {tb['strategy']}")
    lines.append(f"Accuracy:  {tb['accuracy']:.4f}")
    lines.append(f"Macro F1:  {tb['macro_f1']:.4f}")
    lines.append("")

    # Verdict
    cnn_f1 = tm["macro_f1"]
    trivial_f1 = tb["macro_f1"]
    lines.append("--- Verdict ---")
    if cnn_f1 > trivial_f1:
        lines.append(
            f"CNN test macro-F1 ({cnn_f1:.4f}) > trivial ({trivial_f1:.4f}): PASS"
        )
    else:
        lines.append(
            f"CNN test macro-F1 ({cnn_f1:.4f}) <= trivial ({trivial_f1:.4f}): FAIL"
        )
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate visual classifier on test split")
    parser.add_argument("--weights", required=True, help="Path to .pth weights")
    parser.add_argument("--data-root", default=None, help="Data root directory")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--experiment-id", default="E-visual-test-v1")
    args = parser.parse_args()

    result = run_test_evaluation(
        args.weights,
        data_root=args.data_root,
        experiment_id=args.experiment_id,
        output_path=args.output,
    )
    print(format_test_report(result))
