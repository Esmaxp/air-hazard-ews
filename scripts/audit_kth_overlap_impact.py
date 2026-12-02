"""Does the 104/105 segment overlap move T-6-13's validation numbers?

`audit_kth_segment_overlap.py` found that six non-edge segments of recording
105 (validation) are bit-identical to six segments of recording 104 (train).
Those six validation segments are therefore in the training data, which is
leakage even though the split is correct at recording level -- the duplication
is inside the dataset.

This script scores the frozen configuration on validation twice: on all
10,106 segments, and with the overlapping segments dropped. If the two agree,
the exposure cost nothing and the report can say so with numbers.

Also drops recording 105 entirely as the conservative variant, since the
overlap makes the whole recording's independence from train questionable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--results-dir", default=str(REPO_ROOT / "experiments" / EXPERIMENT_ID))
    p.add_argument("--model", default="hist_gb")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--max-per-recording", type=int, default=200)
    args = p.parse_args(argv)

    work, results = Path(args.work_dir), Path(args.results_dir)
    overlap = json.loads(
        (results / "segment_overlap_audit.json").read_text(encoding="utf-8")
    )
    cross = overlap["cross_split_pairs"]
    # The uncapped list, not `examples` (which keeps only 5 rows per pair --
    # an earlier run of this script silently dropped 5 of the 6 segments
    # because it read `examples`).
    val_pairs: set[tuple[int, int]] = set()
    for row in overlap["cross_split_shared_segments"]:
        for place in row["places"]:
            val_pairs.add((int(place["recording_id"]), int(place["segment_idx"])))

    train = subsample_per_recording(
        load_feature_table(work / "features_train.npz"), args.max_per_recording
    )
    val = load_feature_table(work / "features_val.npz")
    model = kb.fit_model(kb.build_model(args.model, args.seed), train)

    in_val = np.array(
        [
            (int(r), int(s)) in val_pairs
            for r, s in zip(val.recording_id, val.segment_idx, strict=True)
        ]
    )
    arms = {
        "all_validation_segments": val,
        "overlapping_segments_dropped": val.select(~in_val),
        "recording_105_dropped": val.without_recordings([105]),
    }
    out = {}
    for name, table in arms.items():
        ev = kb.evaluate(
            name, model, table, np.random.default_rng([args.seed, 12]), n_resamples=2000
        ).as_dict()
        out[name] = {
            "n_segments": len(table),
            "n_recordings": len(table.recordings),
            "segment_macro_f1": ev["segment"]["macro_f1"],
            "segment_macro_f1_ci95": ev["confidence_intervals"]["segment_macro_f1"]["ci95"],
            "segment_balanced_accuracy": ev["segment"]["balanced_accuracy"],
            "bird_recall": ev["segment"]["per_class"]["bird"]["recall"],
            "drone_recall": ev["segment"]["per_class"]["drone"]["recall"],
            "recording_macro_f1": ev["recording_mean_proba"]["macro_f1"],
            "ece": ev["calibration"]["ece"],
        }
        print(name, json.dumps(out[name], indent=1))

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "git_commit": git_commit(REPO_ROOT),
        "config_hash": config_hash(
            {"model": args.model, "seed": args.seed, "cap": args.max_per_recording}
        ),
        "question": "does the in-dataset 104/105 segment overlap move the result",
        "cross_split_pairs": cross,
        "overlapping_validation_segments": sorted(
            [list(x) for x in val_pairs if int(x[0]) in set(val.recordings)]
        ),
        "n_overlapping_validation_segments": int(in_val.sum()),
        "arms": out,
    }
    path = results / "overlap_impact.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
