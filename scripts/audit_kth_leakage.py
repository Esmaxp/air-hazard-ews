"""Independent leakage audit of T-6-13's feature tables (E4-kth-baseline-v1).

Checks the things a reader should not have to take on trust:

1. the train and validation feature tables share no `recording_id`;
2. neither contains a **test** recording id, read from the frozen manifest;
3. neither contains a human or CR recording (ADR-002 keeps them outside every
   split);
4. every row's class label agrees with ADR-002's label map applied to that
   row's raw label (so no row was relabelled anywhere in the pipeline);
5. no (recording_id, segment_idx) pair appears twice, and no exact duplicate
   feature row spans the two splits -- the signature a re-exported or
   duplicated recording would leave;
6. the per-recording segment counts equal the manifest's non-edge counts.

Writes `leakage_audit.json` next to the other evidence.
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

from airews.classify.kth_features import (  # noqa: E402
    class_index_for_raw_label,
    load_feature_table,
)
from airews.eval.kth_split import (  # noqa: E402
    load_excluded_recordings,
    load_kth_split,
    load_manifest,
)
from experiments.runner import git_commit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument(
        "--results-dir", default=str(REPO_ROOT / "experiments" / "E4-kth-baseline-v1")
    )
    args = p.parse_args(argv)

    work = Path(args.work_dir)
    train = load_feature_table(work / "features_train.npz")
    val = load_feature_table(work / "features_val.npz")
    manifest = load_manifest()
    test_ids = set(load_kth_split("test"))
    excluded = {k: set(v) for k, v in load_excluded_recordings().items()}
    findings: list[str] = []

    train_ids, val_ids = set(train.recordings), set(val.recordings)
    if train_ids & val_ids:
        findings.append(f"train/val share recordings {sorted(train_ids & val_ids)}")
    if (train_ids | val_ids) & test_ids:
        findings.append(
            f"a test recording is in a fitted table: "
            f"{sorted((train_ids | val_ids) & test_ids)}"
        )
    for key, ids in excluded.items():
        overlap = (train_ids | val_ids) & ids
        if overlap:
            findings.append(f"excluded set {key} leaked in: {sorted(overlap)}")
    if train_ids != set(load_kth_split("train")):
        findings.append("train table is not exactly the frozen train split")
    if val_ids != set(load_kth_split("val")):
        findings.append("val table is not exactly the frozen val split")

    for name, table in (("train", train), ("val", val)):
        wrong = [
            (int(r), str(lab))
            for r, lab, y in zip(
                table.recording_id, table.raw_label, table.y, strict=True
            )
            if class_index_for_raw_label(str(lab)) != int(y)
        ]
        if wrong:
            findings.append(f"{name}: {len(wrong)} rows disagree with the label map")
        pairs = np.stack([table.recording_id, table.segment_idx], axis=1)
        if np.unique(pairs, axis=0).shape[0] != pairs.shape[0]:
            findings.append(f"{name}: duplicate (recording_id, segment_idx) rows")

    # Exact duplicate feature vectors across the two splits.
    train_rows = {bytes(r) for r in np.ascontiguousarray(train.x)}
    dupes = sum(1 for r in np.ascontiguousarray(val.x) if bytes(r) in train_rows)
    if dupes:
        findings.append(
            f"{dupes} validation feature rows are byte-identical to train. "
            "Traced in audit_kth_segment_overlap.json: the underlying complex "
            "segments are bit-identical too (recording 105 segments 114-119 == "
            "recording 104 segments 300-305), so this is duplication inside "
            "the dataset, not a split error. Impact measured in "
            "overlap_impact.json"
        )

    seg_of = {int(k): v for k, v in manifest["segments_of_recording"].items()}
    count_mismatch = []
    for name, table in (("train", train), ("val", val)):
        for rid in table.recordings:
            got = int(np.sum(table.recording_id == rid))
            rec = seg_of[int(rid)]
            want = (
                int(rec["segments"]) - int(rec["edge"])
                if isinstance(rec, dict)
                else int(rec)
            )
            if got != want:
                count_mismatch.append(
                    {"split": name, "recording_id": int(rid), "table": got, "manifest": want}
                )
    if count_mismatch:
        findings.append(f"{len(count_mismatch)} recordings have unexpected row counts")

    payload = {
        "experiment_id": "E4-kth-baseline-v1",
        "git_commit": git_commit(REPO_ROOT),
        "split_manifest_config_hash": manifest.get("config_hash"),
        "train_recordings": sorted(train_ids),
        "val_recordings": sorted(val_ids),
        "test_recordings_in_manifest": sorted(test_ids),
        "test_recordings_touched": sorted((train_ids | val_ids) & test_ids),
        "train_rows": len(train),
        "val_rows": len(val),
        "duplicate_feature_rows_across_splits": dupes,
        "row_count_mismatches": count_mismatch,
        "findings": findings,
        "verdict": "clean" if not findings else "findings",
    }
    out = Path(args.results_dir) / "leakage_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_keys = (
        "verdict",
        "findings",
        "duplicate_feature_rows_across_splits",
        "test_recordings_touched",
    )
    print(json.dumps({k: payload[k] for k in summary_keys}, indent=2))
    print(f"wrote {out.name}")
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
