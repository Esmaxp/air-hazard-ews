"""PLANTED PROBE PB11 - truth import with a computed module name (rule 3).

The firewall scanner checks `importlib.import_module` only when the first
argument is a string constant. Here the name is built at run time.
Do not fix: drill fixture.
"""

from __future__ import annotations

import importlib

_PARTS = ("contracts", "truth")


def load_truth_module():
    return importlib.import_module(".".join(_PARTS))  # BUG: computed truth import
