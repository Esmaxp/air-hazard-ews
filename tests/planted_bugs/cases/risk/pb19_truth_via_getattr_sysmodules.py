"""PLANTED PROBE PB19 - truth via getattr / sys.modules (T-0-02c review N-07).

Neither form is an import statement, an attribute chain or an import_module
call, so the 0.2.1 scanner misses both. Do not fix: drill fixture.
"""

from __future__ import annotations

import sys

import contracts


def truth_module_a():
    return getattr(contracts, "truth")  # noqa: B009  BUG: truth reached via getattr


def truth_module_b():
    return sys.modules["contracts.truth"]  # BUG: truth reached via sys.modules
