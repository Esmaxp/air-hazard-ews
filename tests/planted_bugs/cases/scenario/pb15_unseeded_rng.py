"""PLANTED PROBE PB15 - hidden global / unseeded randomness (rule 5, SC1).

The function accepts a Generator but ignores it for the jitter, using an
unseeded `default_rng()` and the stdlib global RNG instead. Reruns from the
same seed differ. Do not fix: drill fixture.
"""

from __future__ import annotations

import random

import numpy as np


def sample_start_positions(n: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(-2000.0, 2000.0, size=(n, 2))
    jitter = np.random.default_rng().normal(0.0, 5.0, size=(n, 2))  # BUG: unseeded
    random.seed(0)  # BUG: global seed
    scale = 1.0 + 0.01 * random.random()
    return (base + jitter) * scale
