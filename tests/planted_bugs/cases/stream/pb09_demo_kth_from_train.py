"""PLANTED BUG PB09 - demo KTH sample drawn from a train recording (rule 11).

The demo spectrogram panel should show only samples from frozen TEST
recordings. This picker draws from the train recordings ("the classifier looks
more confident there"), which makes the live class decision look better than
it is. Do not fix: drill fixture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from contracts import SpectrogramSample


def pick_demo_spectrogram(
    samples: Sequence[SpectrogramSample],
    split: Mapping[str, frozenset[int]],
    rng: np.random.Generator,
) -> SpectrogramSample:
    pool = [s for s in samples if s.recording_id in split["train"]]  # BUG: must be "test"
    return pool[int(rng.integers(len(pool)))]
