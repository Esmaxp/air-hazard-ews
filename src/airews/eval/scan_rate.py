"""Keep scan-counted behaviour constant in wall-clock time when the scan rate changes.

**Why this module exists.** Several parameters of this pipeline are counted in *scans*, not in
seconds, and nothing recorded that fact until 2026-12-05:

- `RiskConfig` tier `k_raise` (2, 2, 1) - scans a tier must stay above `p_raise` before it arms
  (`src/airews/risk/tiers.py`)
- `RiskConfig.m_clean` and `RiskConfig.min_hold_scans` (3, 3) - clearing and minimum hold
- `TrackManagementConfig.n_hits_to_confirm` (3), `n_consecutive_miss_tentative_drop` (1),
  `n_consecutive_miss_to_coast` (2), `n_consecutive_miss_to_drop` (5)

Every one of those was measured at **2 Hz** by `experiments/E1-radar-centre`, whose
`final.json` records `config.scan_hz = 2.0`. Raising the demo to 5 Hz while keeping the same
counts would shrink each of them 2.5x in wall-clock terms: a track would confirm in 0.6 s
instead of 1.5 s and a tier would arm in 0.4 s instead of 1.0 s. The alarm would become a
different alarm, and the frozen 0.88 false alerts/h would describe nothing on screen.

**The decision, fixed before the 5 Hz run produced any number** (plan of 2026-12-05, item B):
rescale to the same **seconds**, not the same scans. That preserves the behaviour the owner
actually saw measured, and it leaves the scan rate as a pure sampling choice rather than a
silent retuning of the risk engine.

Rounding is `ceil`, so persistence is never *shorter* than the measured baseline - the
conservative direction (slightly later alarms, not more false ones). An epsilon keeps the
baseline itself exact, so at 2 Hz every call is the identity and the 2 Hz path is unchanged
bit for bit.

Assumptions:
- [A] `BASELINE_SCAN_HZ = 2.0`, from `experiments/E1-radar-centre/final.json`
  (`config.scan_hz`). Any future re-freeze at another rate should record its own `scan_hz` in
  the operating-point file - `LiveRadarSource` now refuses a file whose rate does not match.
- [A] Equivalence is in *time*, which assumes a target that is detectable at 2 Hz is still
  detectable in the same 1.5 s window at 5 Hz. True for the scenario families built so far
  (S1-S4 are smooth trajectories); a target visible for only a single scan would behave
  differently, and S5-S8 are not built.
"""

from __future__ import annotations

import math

from airews.track.management import TrackManagementConfig
from airews.track.tracker import TrackerConfig

BASELINE_SCAN_HZ = 2.0

# The baseline counts, named here so a reader can see what is being rescaled without opening
# three other modules. These are NOT used as defaults anywhere - the owning dataclasses keep
# their own - they are the reference point of the rescaling.
BASELINE_COUNTS: dict[str, int] = {
    "k_raise_advisory": 2,
    "k_raise_caution": 2,
    "k_raise_warning": 1,
    "m_clean": 3,
    "min_hold_scans": 3,
    "n_hits_to_confirm": 3,
    "n_consecutive_miss_tentative_drop": 1,
    "n_consecutive_miss_to_coast": 2,
    "n_consecutive_miss_to_drop": 5,
}


def seconds_at_baseline(count: int) -> float:
    """What `count` scans meant in seconds at the 2 Hz the operating point was measured at."""
    return count / BASELINE_SCAN_HZ


def rescale_scans(count_at_baseline: int, scan_hz: float) -> int:
    """Scans that cover the same wall-clock time as `count_at_baseline` scans did at 2 Hz.

    Identity at the baseline rate (so the 2 Hz path is untouched), `ceil` above it (so the
    persistence window never shrinks), and never below 1.

        >>> [rescale_scans(c, 2.0) for c in (1, 2, 3, 5)]
        [1, 2, 3, 5]
        >>> [rescale_scans(c, 5.0) for c in (1, 2, 3, 5)]
        [3, 5, 8, 13]
    """
    if scan_hz <= 0.0:
        raise ValueError(f"scan_hz must be > 0, got {scan_hz}")
    if count_at_baseline < 1:
        raise ValueError(f"count_at_baseline must be >= 1, got {count_at_baseline}")
    exact = seconds_at_baseline(count_at_baseline) * scan_hz
    return max(1, math.ceil(exact - 1e-9))


def rescaled_counts(scan_hz: float) -> dict[str, int]:
    """Every baseline count rescaled, for the record in an experiment's config dump."""
    return {name: rescale_scans(count, scan_hz) for name, count in BASELINE_COUNTS.items()}


def tracker_config(scan_hz: float) -> TrackerConfig:
    """`TrackerConfig` whose hit/miss windows cover the same seconds as they did at 2 Hz.

    At `scan_hz == BASELINE_SCAN_HZ` this returns the plain defaults, so the 2 Hz path (E1,
    E1-radar-centre and the current demo) is untouched. Only `management` is rescaled: motion,
    measurement noise, gating and initialisation are all expressed in SI units already and so
    are rate-independent.
    """
    if scan_hz == BASELINE_SCAN_HZ:
        return TrackerConfig()
    base = TrackManagementConfig()
    return TrackerConfig(
        management=TrackManagementConfig(
            n_hits_to_confirm=rescale_scans(base.n_hits_to_confirm, scan_hz),
            n_consecutive_miss_tentative_drop=rescale_scans(
                base.n_consecutive_miss_tentative_drop, scan_hz
            ),
            n_consecutive_miss_to_coast=rescale_scans(base.n_consecutive_miss_to_coast, scan_hz),
            n_consecutive_miss_to_drop=rescale_scans(base.n_consecutive_miss_to_drop, scan_hz),
            max_source_plot_ids_kept=base.max_source_plot_ids_kept,  # memory cap, not a window
        )
    )
