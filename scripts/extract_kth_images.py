"""Extract normalized spectrogram images for the KTH CNN stretch (T-6-13).

    python scripts/extract_kth_images.py --work-dir <dir> --split train
    python scripts/extract_kth_images.py --work-dir <dir> --split val --noise-rel-db 10

`--split test` is refused (CLAUDE.md rule 11). Output is an artefact: never
committed, never under `data/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from airews.classify.kth_images import extract_image_split  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--noise-rel-db", type=float, default=None)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args(argv)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    tag = (
        args.split
        if args.noise_rel_db is None
        else f"{args.split}_noise{args.noise_rel_db:+g}"
    )
    out = work / f"images_{tag}.npz"
    if out.is_file():
        print(f"{out.name} exists; nothing to do")
        return 0

    table = extract_image_split(
        args.split,
        noise_rel_db=args.noise_rel_db,
        seed=args.seed if args.noise_rel_db is not None else None,
        progress=False,
    )
    table.save(out)
    print(
        json.dumps(
            {
                "file": out.name,
                "rows": len(table),
                "recordings": len(table.recordings),
                "class_counts": table.class_counts(),
                "image_shape": table.meta["image_shape"],
                "extract_seconds": table.meta["extract_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
