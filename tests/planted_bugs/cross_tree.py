"""Cross-tree review helper (qa-reviewer): run code from another tree read-only.

Usage:
    uv run python tests/planted_bugs/cross_tree.py ROOT [ROOT ...] -- SCRIPT [ARGS...]
    uv run python tests/planted_bugs/cross_tree.py ROOT [ROOT ...] -- --where MODULE [...]

Each ROOT (and ROOT/src if it exists) is put at the FRONT of sys.path in the
order given, so the reviewed tree's contracts/, airews and experiments win
over this checkout. With --where, prints the file each module is loaded
from, which is the check that the right tree is being exercised. Otherwise
runs SCRIPT as __main__ with ARGS. Sets dont_write_bytecode so nothing is
written into the reviewed tree.
"""

from __future__ import annotations

import importlib
import runpy
import sys
from pathlib import Path


def main() -> int:
    sys.dont_write_bytecode = True
    argv = sys.argv[1:]
    sep = argv.index("--")
    roots, rest = argv[:sep], argv[sep + 1 :]
    front = []
    for r in roots:
        p = Path(r).resolve()
        if (p / "src").is_dir():
            front.append(str(p / "src"))
        front.append(str(p))
    sys.path[:0] = front
    if rest and rest[0] == "--where":
        for name in rest[1:]:
            mod = importlib.import_module(name)
            extra = getattr(mod, "CONTRACTS_VERSION", "")
            print(f"{name:28} {mod.__file__} {extra}")
        return 0
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
