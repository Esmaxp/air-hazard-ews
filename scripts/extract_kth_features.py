"""Extract T-6-12's handcrafted features for one frozen KTH split (T-6-13).

Writes a `FeatureTable` `.npz` into a work directory. The feature cache is an
artefact: it is never committed and never written under `data/`.

    python scripts/extract_kth_features.py --work-dir <dir> --split train
    python scripts/extract_kth_features.py --work-dir <dir> --split val
        --noise-rel-db 0 --seed 20261202

`--split test` is refused by `extract_split` (CLAUDE.md rule 11).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from airews.classify.kth_features import extract_split  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--noise-rel-db", type=float, default=None)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    tag = (
        args.split
        if args.noise_rel_db is None
        else f"{args.split}_noise{args.noise_rel_db:+g}"
    )
    out = work / f"features_{tag}.npz"
    if out.is_file():
        print(f"{out.name} exists; nothing to do")
        return 0

    table = extract_split(
        args.split,
        cache_dir=args.cache_dir,
        noise_rel_db=args.noise_rel_db,
        seed=args.seed if args.noise_rel_db is not None else None,
        progress=True,
    )
    table.save(out)
    print(
        json.dumps(
            {
                "file": out.name,
                "rows": len(table),
                "recordings": len(table.recordings),
                "class_counts": table.class_counts(),
                "recording_class_counts": table.recording_class_counts(),
                "meta": table.meta,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
