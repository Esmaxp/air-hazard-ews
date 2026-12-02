"""Run the planted-bug drill and print the detection matrix.

Usage (from the repo root):
    uv run python tests/planted_bugs/run_drill.py

Columns:
  scan_tree  existing tests/unit/test_truth_firewall.py scan_tree, unchanged
  existing   scan_tree plus the existing FORBIDDEN_FIELD_PARTS predicate and,
             from contracts 0.2.1, the runtime subclass guard (PB07)
  drill      existing checks plus the qa-reviewer drill detectors

Exit code 0 if the drill finds at least 80 percent of the required cases
(qa-reviewer exam, ROADMAP 12.5 item 3 and 13 A6), else 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drill_detectors import (  # noqa: E402
    CASES,
    drill_detect,
    existing_firewall_detect,
    scan_tree_detect,
)

EXAM_THRESHOLD = 0.8


def _rate(rows, col: int) -> str:
    n = len(rows)
    k = sum(r[col] for r in rows)
    return f"{k}/{n} = {k / n:.1%}"


def main() -> int:
    rows = []
    for c in CASES:
        st = bool(scan_tree_detect(c))
        ex = bool(existing_firewall_detect(c))
        dr = drill_detect(c)
        rows.append((c, st, ex, bool(dr), dr[0] if dr else "-"))
    print(f"{'id':5} {'req':3} {'scan_tree':9} {'existing':8} {'drill':5}  category")
    for c, st, ex, dr, first in rows:
        req = "yes" if c.required else "no"
        print(f"{c.case_id:5} {req:3} {str(st):9} {str(ex):8} {str(dr):5}  {c.category}")
        print(f"{'':10}first finding: {first[-100:]}")
    req = [r for r in rows if r[0].required]
    print()
    for label, sub in ((f"required ({len(req)})", req), (f"all ({len(rows)})", rows)):
        print(f"{label:13} scan_tree {_rate(sub, 1)}; existing {_rate(sub, 2)}; "
              f"drill {_rate(sub, 3)}")
    return 0 if sum(r[3] for r in req) / len(req) >= EXAM_THRESHOLD else 1


if __name__ == "__main__":
    raise SystemExit(main())
