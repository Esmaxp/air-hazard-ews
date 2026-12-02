"""PLANTED BUG PB02 - random split by sample (CLAUDE.md rule 6).

Represents code in src/airews/eval/. Splits synthetic samples by permuting
SAMPLE indices, so samples of one scenario land in train and test. Correct:
permute unique `scenario_id`s and assign every sample of a scenario to one
split. Do not fix: drill fixture.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def split_samples(
    scenario_ids: Sequence[str],
    rng: np.random.Generator,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, np.ndarray]:
    """Return sample indices per split. `scenario_ids[i]` is the scenario of sample i."""
    n = len(scenario_ids)
    perm = rng.permutation(n)  # BUG: permutes samples, not scenarios
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    return dict(
        train=perm[:n_train],
        val=perm[n_train : n_train + n_val],
        test=perm[n_train + n_val :],
    )
