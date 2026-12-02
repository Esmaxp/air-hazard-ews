"""Independent re-check of the T-0-01 KTH data card (qa-reviewer).

Run through cross_tree.py with the T-0-01 root, passing the .mat path:
    uv run python cross_tree.py T001_ROOT -- probe_t001.py PATH_TO_MAT

Computes md5, per-raw-label recordings / segments / edge counts and the
paper-split (column 5) recording overlap directly with scipy.io.loadmat,
independent of KTHLoader, then cross-checks KTHLoader on a few recordings.
Read-only: opens the file for reading only.
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

CARD = dict(
    D1=(8, 6921, 0), D2=(9, 9555, 0), D3=(4, 10212, 0), D4=(4, 8735, 3), D5=(4, 12093, 0),
    D6=(15, 11252, 8), seagull=(34, 2550, 43), pigeon=(1, 32, 4), raven=(1, 19, 2),
    heron=(5, 387, 0), human_walk=(7, 4529, 0), human_run=(4, 1499, 0), CR=(19, 3280, 0),
)
CARD["black-headed gull"] = (11, 4364, 7)
CARD["seagull and black-headed gull"] = (4, 440, 0)


def label_of(cell) -> str:
    v = cell
    while isinstance(v, np.ndarray):
        v = v.reshape(-1)[0]
    return str(v).strip()


def main(path: Path) -> None:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    print(f"md5 {h.hexdigest()}  size {path.stat().st_size}")
    data = loadmat(path, squeeze_me=False)["data"]
    print(f"shape {data.shape}")
    recs, segs, edges = Counter(), Counter(), Counter()
    splits_per_rec = []
    split_totals = Counter()
    for r in range(data.shape[0]):
        lab = label_of(data[r, 0])
        n = np.asarray(data[r, 1]).shape[1]
        recs[lab] += 1
        segs[lab] += n
        edges[lab] += int(np.asarray(data[r, 5]).reshape(-1).astype(int).sum())
        ps = np.asarray(data[r, 4]).reshape(-1).astype(int)
        split_totals.update(ps.tolist())
        splits_per_rec.append(frozenset(ps.tolist()))
    mismatch = 0
    for lab in sorted(set(CARD) ^ set(recs)):
        print(f"LABEL SET MISMATCH: {lab}")
        mismatch += 1
    for lab in sorted(recs):
        got = (recs[lab], segs[lab], edges[lab])
        ok = CARD.get(lab) == got
        mismatch += not ok
        tag = "ok      " if ok else "MISMATCH"
        print(f"{tag} {lab:32} rec/seg/edge {got} card {CARD.get(lab)}")
    print(f"totals rec {sum(recs.values())} seg {sum(segs.values())} edge {sum(edges.values())}")
    all3 = sum(1 for s in splits_per_rec if s == frozenset((1, 2, 3)))
    hist = Counter(len(s) for s in splits_per_rec)
    print(f"paper split totals {dict(sorted(split_totals.items()))}")
    print(f"recordings spanning all three paper-split values: {all3}/130; "
          f"histogram of distinct values per recording {dict(hist)}")
    for r, sset in enumerate(splits_per_rec):
        if len(sset) < 3:
            lab = label_of(data[r, 0])
            n = np.asarray(data[r, 1]).shape[1]
            print(f"  recording {r} ({lab}, {n} segments) paper-split values {sorted(sset)}")
    print(f"card mismatches: {mismatch}")


def loader_crosscheck(path: Path) -> None:
    from airews.data import kth

    print(f"loader module {kth.__file__}")
    loader = kth.KTHLoader(path)
    by_label = defaultdict(list)
    for r in range(loader.n_recordings()):
        by_label[loader.raw_label(r)].append(r)
    for lab in ("pigeon", "raven", "seagull and black-headed gull", "CR"):
        r = by_label[lab][0]
        segs = list(loader.iter_recording(r))
        s = segs[0]
        print(f"loader {lab:30} rec {r} n {len(segs)} type {type(s).__name__} "
              f"mixed {s.mixed_species} class {kth.project_class_for(lab)} "
              f"paper_split {s.paper_split} shape {s.data.shape} {s.data.dtype}")
    attrs = [a for a in dir(loader) if "split" in a.lower()]
    print(f"loader attributes mentioning split: {attrs}")


if __name__ == "__main__":
    p = Path(sys.argv[1])
    main(p)
    loader_crosscheck(p)
