"""Static scans of another tree (qa-reviewer). Read-only.

    QA_FIREWALL_ROOT=SCANNER_ROOT uv run python scan_other.py TREE_ROOT [TREE_ROOT ...]

Runs the firewall scan_tree loaded from QA_FIREWALL_ROOT (default: this
checkout) and the drill's banned-import, unseeded-RNG and truth-subclass
scans over TREE_ROOT/src/airews and TREE_ROOT/experiments.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drill_detectors as dd  # noqa: E402


def main() -> None:
    print(f"scanner {dd.FIREWALL_TEST}")
    for root in sys.argv[1:]:
        src = Path(root) / "src" / "airews"
        exp = Path(root) / "experiments"
        print(f"== {root}")
        print(f"  scan_tree(src)            {dd.firewall().scan_tree(src)}")
        for name, fn in (("banned_import", dd.banned_import_scan),
                         ("unseeded_rng", dd.unseeded_rng_scan),
                         ("truth_subclass", dd.truth_field_subclass_scan),
                         ("extended_truth", dd.extended_truth_scan)):
            hits = fn(src) + (fn(exp) if exp.is_dir() else [])
            print(f"  {name:25} {hits}")
        print(f"  banned_dependency         {dd.banned_dependency_scan(Path(root))}")


if __name__ == "__main__":
    main()
