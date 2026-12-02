"""PLANTED BUG PB01 - truth-leak import (CLAUDE.md rules 3 and 7, ADR-004).

A CV forecaster that warm-starts from the TRUE entity velocity instead of the
track estimate. `forecast/` is not on the ADR-004 allow list, so importing
`contracts.truth` here is a firewall violation. Do not fix: drill fixture.
"""

from __future__ import annotations

import numpy as np

from contracts import Track
from contracts.truth import Scenario


def cv_forecast(track: Track, scenario: Scenario, horizon_s: float) -> np.ndarray:
    truth = scenario.entities[0]
    k = int(np.argmin(np.abs(truth.t_s - track.t_s)))
    vel = truth.states_enu[k, 3:6]  # BUG: true velocity instead of track.state_mean[3:6]
    return track.state_mean[:3] + vel * horizon_s
