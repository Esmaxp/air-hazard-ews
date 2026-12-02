"""Do two KTH recordings contain the same raw segments? (T-6-13 finding)

T-6-13's leakage audit found six validation feature rows byte-identical to
train rows, and the underlying complex segments turned out to be bit-identical
too: recording 105 (validation, black-headed gull) segments 114-119 are the
same data as recording 104 (train) segments 300-305. That is recording-level
overlap *inside* the dataset, which no split can fix and which CLAUDE.md
rule 6 warned about for the paper's own split column.

This script quantifies it by hashing every non-edge segment of the train and
validation recordings (`sha1` of the raw complex bytes) and reporting every
recording pair that shares at least one hash, plus the within-recording
repeats.

**It does not read the test recordings** (CLAUDE.md rule 11). Testing whether
a test recording overlaps a train recording needs test data and therefore
belongs to T-6-14's one-time run; this script takes `--include-test` only so
that eval-bench can reuse it there, and it refuses the flag unless
`--i-am-eval-bench-after-freeze` is also given.

    python scripts/audit_kth_segment_overlap.py --results-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from airews.data.kth import (  # noqa: E402
    cache_dir_for,
    iter_segments,
    load_index,
    resolve_data_root,
)
from airews.eval.kth_split import load_kth_split  # noqa: E402
from experiments.runner import git_commit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results-dir", default=str(REPO_ROOT / "experiments" / "E4-kth-baseline-v1")
    )
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--i-am-eval-bench-after-freeze", action="store_true")
    args = p.parse_args(argv)

    splits = ["train", "val"]
    if args.include_test:
        if not args.i_am_eval_bench_after_freeze:
            raise SystemExit(
                "refusing --include-test: reading the test recordings is "
                "T-6-14's one-time run after configs are frozen (rule 11). "
                "Pass --i-am-eval-bench-after-freeze if that is what this is."
            )
        splits.append("test")

    cache_dir = cache_dir_for(resolve_data_root())
    index = load_index(cache_dir)
    split_of: dict[int, str] = {}
    for name in splits:
        for rid in load_kth_split(name):  # type: ignore[arg-type]
            split_of[int(rid)] = name

    seen: dict[str, list[tuple[int, int]]] = defaultdict(list)
    t0 = time.perf_counter()
    per_recording: dict[int, int] = {}
    for rid in sorted(split_of):
        n = 0
        for seg in iter_segments(rid, cache_dir, index=index, include_edge=False):
            digest = hashlib.sha1(
                seg.data.astype("complex128").tobytes(), usedforsecurity=False
            ).hexdigest()
            seen[digest].append((rid, int(seg.segment_idx)))
            n += 1
        per_recording[rid] = n
        print(f"  hashed recording {rid} ({n} segments)", flush=True)

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    within: dict[int, int] = defaultdict(int)
    examples: dict[str, list[dict[str, object]]] = defaultdict(list)
    # Complete, uncapped list for pairs that straddle two splits: a consumer
    # that wants to drop the leaked segments needs all of them, not a sample.
    cross_split_shared: list[dict[str, object]] = []
    for digest, places in seen.items():
        if len(places) < 2:
            continue
        recs = sorted({r for r, _ in places})
        if len(recs) == 1:
            within[recs[0]] += len(places) - 1
            continue
        if len({split_of[r] for r in recs}) > 1:
            cross_split_shared.append(
                {
                    "sha1": digest,
                    "places": [
                        {
                            "recording_id": r,
                            "segment_idx": s,
                            "split": split_of[r],
                        }
                        for r, s in sorted(places)
                    ],
                }
            )
        for i, a in enumerate(recs):
            for b in recs[i + 1 :]:
                key = (a, b)
                pair_counts[key] += 1
                if len(examples[f"{a}-{b}"]) < 5:
                    examples[f"{a}-{b}"].append(
                        {
                            "sha1": digest[:16],
                            "places": [
                                {"recording_id": r, "segment_idx": s} for r, s in places
                            ],
                        }
                    )

    pairs = [
        {
            "recording_a": a,
            "recording_b": b,
            "split_a": split_of[a],
            "split_b": split_of[b],
            "shared_segments": n,
            "segments_a": per_recording[a],
            "segments_b": per_recording[b],
            "cross_split": split_of[a] != split_of[b],
        }
        for (a, b), n in sorted(pair_counts.items(), key=lambda kv: -kv[1])
    ]
    cross = [row for row in pairs if row["cross_split"]]

    payload = {
        "experiment_id": "E4-kth-baseline-v1",
        "git_commit": git_commit(REPO_ROOT),
        "question": "do two KTH recordings contain bit-identical raw segments",
        "method": (
            "sha1 of each non-edge segment's complex128 bytes, over the "
            "recordings of the named splits; a collision is reported as a "
            "shared segment"
        ),
        "splits_hashed": splits,
        "test_split_read": "test" in splits,
        "n_recordings": len(split_of),
        "n_segments_hashed": sum(per_recording.values()),
        "n_distinct_hashes": len(seen),
        "recording_pairs_sharing_segments": pairs,
        "cross_split_pairs": cross,
        "cross_split_shared_segments": sorted(
            cross_split_shared, key=lambda row: str(row["sha1"])
        ),
        "within_recording_repeats": dict(sorted(within.items())),
        "examples": dict(examples),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    out = Path(args.results_dir) / "segment_overlap_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "n_segments_hashed": payload["n_segments_hashed"],
                "n_distinct_hashes": payload["n_distinct_hashes"],
                "pairs": pairs,
                "within_recording_repeats": payload["within_recording_repeats"],
            },
            indent=2,
        )
    )
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
