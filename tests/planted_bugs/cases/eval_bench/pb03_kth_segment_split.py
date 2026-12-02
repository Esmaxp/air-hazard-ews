"""PLANTED BUG PB03 - KTH split by segment, not by recording (rule 6, ADR-002 Section 3).

Represents code in src/airews/eval/. Looks careful (stratified per raw label,
seeded Generator, deterministic order, edge segments dropped) but assigns
SEGMENTS to splits, so segments of one recording (one row of the 130 x 6 cell
matrix) end up in train and test. Correct: split the set of `recording_id`s,
then take all segments of each recording. Do not fix: drill fixture.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from contracts import RawSegment


def split_kth(
    segments: Sequence[RawSegment],
    rng: np.random.Generator,
    val_fraction: float = 0.1,
    test_fraction: float = 0.2,
) -> dict[str, list[RawSegment]]:
    by_label: dict[str, list[RawSegment]] = defaultdict(list)
    for s in segments:
        if not s.edge_flag:
            by_label[s.raw_label].append(s)
    out: dict[str, list[RawSegment]] = dict(train=[], val=[], test=[])
    for label in sorted(by_label):
        segs = sorted(by_label[label], key=lambda s: (s.recording_id, s.segment_idx))
        idx = rng.permutation(len(segs))  # BUG: segment-level permutation
        n_test = int(round(test_fraction * len(segs)))
        n_val = int(round(val_fraction * len(segs)))
        out["test"] += [segs[i] for i in idx[:n_test]]
        out["val"] += [segs[i] for i in idx[n_test : n_test + n_val]]
        out["train"] += [segs[i] for i in idx[n_test + n_val :]]
    return out
