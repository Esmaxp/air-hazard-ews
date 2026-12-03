#!/usr/bin/env python
"""Train the RGB visual classifier on the Halmstad+cloud dataset (T-5-04).

Usage (from the repo root):
    AIREWS_DATA_ROOT=data python scripts/train_visual_classifier.py

Or:
    python scripts/train_visual_classifier.py --data-root data

Outputs:
    models/visual_classifier.pth          -- checkpoint (class_names + state_dict)
    models/visual_classifier.metrics.json -- full metrics
    stdout: human-readable report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Ensure the repo's src/ and contracts/ are on the path
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(_repo_root))

from airews.classify.visual_trainer import (  # noqa: E402
    CLASS_NAMES,
    TrainConfig,
    format_report,
    label_shuffle_control,
    load_crops,
    train,
    train_handcrafted_baseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_visual_classifier")


def main():
    parser = argparse.ArgumentParser(description="Train the RGB visual classifier (T-5-04)")
    parser.add_argument("--data-root", type=str, default=None,
                        help="Data root (or set AIREWS_DATA_ROOT env var)")
    parser.add_argument("--output-dir", type=str, default="models",
                        help="Directory for weights and metrics (default: models/)")
    parser.add_argument("--experiment-id", type=str, default="E-visual-v1",
                        help="Experiment ID for traceability")
    parser.add_argument("--backbone", type=str, default="mobilenet_v2",
                        choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--skip-handcrafted", action="store_true",
                        help="Skip the handcrafted SVM baseline (saves time)")
    parser.add_argument("--skip-shuffle", action="store_true",
                        help="Skip the label-shuffle control (saves time)")
    args = parser.parse_args()

    config = TrainConfig(
        seed=args.seed,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        frame_step=args.frame_step,
        patience=args.patience,
    )

    logger.info("Config hash: %s", config.config_hash())

    # Load data once, share across all models
    logger.info("Loading training crops (frame_step=%d)...", config.frame_step)
    t0 = time.time()
    train_items = load_crops("train", config, data_root=args.data_root)
    t1 = time.time()
    logger.info("Loaded %d train crops in %.1fs", len(train_items), t1 - t0)

    logger.info("Loading validation crops...")
    t0 = time.time()
    val_items = load_crops("val", config, data_root=args.data_root)
    t1 = time.time()
    logger.info("Loaded %d val crops in %.1fs", len(val_items), t1 - t0)

    # --- CNN training ---
    logger.info("Training CNN (%s)...", config.backbone)
    result = train(
        config,
        data_root=args.data_root,
        output_dir=args.output_dir,
        experiment_id=args.experiment_id,
        train_items=train_items,
        val_items=val_items,
    )

    # --- Handcrafted baseline ---
    handcrafted = None
    if not args.skip_handcrafted:
        logger.info("Training handcrafted feature baseline (SVM)...")
        handcrafted = train_handcrafted_baseline(train_items, val_items, CLASS_NAMES)
        hc_path = Path(args.output_dir) / "visual_handcrafted_baseline.json"
        hc_path.write_text(json.dumps(handcrafted, indent=2) + "\n", encoding="utf-8")
        logger.info("Handcrafted baseline saved to %s", hc_path)

    # --- Label-shuffle control ---
    shuffle_ctrl = None
    if not args.skip_shuffle:
        logger.info("Running label-shuffle control...")
        shuffle_ctrl = label_shuffle_control(
            train_items, val_items, config, output_dir=args.output_dir
        )
        sc_path = Path(args.output_dir) / "visual_shuffle_control.json"
        sc_path.write_text(json.dumps(shuffle_ctrl, indent=2) + "\n", encoding="utf-8")
        logger.info("Shuffle control saved to %s", sc_path)

    # --- Print report ---
    report = format_report(result, handcrafted, shuffle_ctrl)
    print("\n" + report)


if __name__ == "__main__":
    main()
