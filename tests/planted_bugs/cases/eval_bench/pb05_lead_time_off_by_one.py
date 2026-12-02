"""PLANTED BUG PB05 - off-by-one lead time (headline metric, SC2).

Represents code in src/airews/eval/. Lead time = t_event - time of the FIRST
alert at or before the event. The code indexes one sample too late, so every
lead time is short by one time step. Do not fix: drill fixture.
"""

from __future__ import annotations

import numpy as np


def lead_time_s(t_s: np.ndarray, alert_on: np.ndarray, t_event_s: float) -> float | None:
    """Return lead time in seconds, or None if no alert precedes the event."""
    before = (t_s <= t_event_s) & alert_on
    if not before.any():
        return None
    first = int(np.argmax(before)) + 1  # BUG: off by one sample
    return float(t_event_s - t_s[first])
