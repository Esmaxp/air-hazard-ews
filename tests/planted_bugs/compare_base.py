"""Compare files of another (uncommitted) worktree against a base commit.

    uv run python compare_base.py BASE_COMMIT OTHER_ROOT FILE [FILE ...]

Reads the base blob with git show in THIS checkout (shared object store) and
the other tree's file from disk. Read-only. Prints same / CHANGED / NEW / GONE.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    base, other = sys.argv[1], Path(sys.argv[2])
    for rel in sys.argv[3:]:
        r = subprocess.run(["git", "show", f"{base}:{rel}"], capture_output=True)
        p = other / rel
        if r.returncode != 0:
            print(f"{'NEW' if p.exists() else 'absent':8} {rel}")
            continue
        if not p.exists():
            print(f"GONE     {rel}")
            continue
        a = r.stdout.replace(b"\r\n", b"\n")
        b = p.read_bytes().replace(b"\r\n", b"\n")
        print(f"{'same' if a == b else 'CHANGED':8} {rel}")


if __name__ == "__main__":
    main()
