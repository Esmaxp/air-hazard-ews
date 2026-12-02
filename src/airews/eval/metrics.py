"""Evaluation metrics: OSPA, SIAP, lead time, CFAR empirical Pfa (ROADMAP 10.1).

Only `src/airews/eval/` reads truth and real test labels (CLAUDE.md rule 3);
these metric functions themselves are truth-agnostic plain-array functions,
so other modules may call them, but only `eval/` may supply a truth-derived
argument (e.g. the truth side of an OSPA/SIAP comparison, or real KTH test
labels).

Assumptions:
- [A] OSPA follows Schuhmacher, Vo & Vo (2008): cutoff `c`, order `p`, optimal
  assignment via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`).
- [A] SIAP here implements completeness, ambiguity and spuriousness
  (ROADMAP 10.1) from a caller-supplied track-to-truth assignment (e.g. from
  nearest-neighbour gating on `Track` vs truth positions); it does not do the
  gating itself. Redundancy/rate-of-track-id-change metrics are left for a
  later task once the tracker (`Track`) exists.
- [A] Lead time L = t_event - t_first_valid_alert, where a valid alert is the
  start of the contiguous "active" run that is still active at (or just
  before) `t_event_s` (ROADMAP 2.4, 9.5); earlier runs that clear before the
  event are flip-flops and feed a separate alert-stability metric, not this
  one.
- [A] The CFAR Pfa confidence interval is the exact Clopper-Pearson binomial
  CI (`scipy.special.betaincinv`), not a normal approximation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import betaincinv

# ---------------------------------------------------------------------------
# OSPA (tracking accuracy)
# ---------------------------------------------------------------------------


def ospa(x: np.ndarray, y: np.ndarray, c: float, p: float = 2.0) -> float:
    """Optimal Sub-Pattern Assignment distance between two finite point sets.

    `x` is `(m, d)`, `y` is `(n, d)` (rows are points, e.g. ENU positions);
    either may be empty (`m == 0` or `n == 0`). `c > 0` is the cutoff
    (per-target penalty for a missed or false target), `p >= 1` is the order.
    """
    if c <= 0:
        raise ValueError("c must be positive")
    if p < 1:
        raise ValueError("p must be >= 1")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = 0 if x.size == 0 else x.shape[0]
    n = 0 if y.size == 0 else y.shape[0]
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return float(c)
    if m > n:
        x, y, m, n = y, x, n, m
    diff = x[:, None, :] - y[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    cost = np.minimum(dist, c) ** p
    rows, cols = linear_sum_assignment(cost)
    assignment_cost = float(cost[rows, cols].sum())
    total = assignment_cost + (c**p) * (n - m)
    return float((total / n) ** (1.0 / p))


# ---------------------------------------------------------------------------
# SIAP (completeness, ambiguity, spuriousness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiapResult:
    completeness: float  # C: fraction of trackable truth-time covered by >= 1 track
    ambiguity: float  # A: mean distinct track ids per covered truth (1.0 = ideal)
    spuriousness: float  # S: fraction of track-time not assigned to any truth
    n_truth_steps: int
    n_track_steps: int


def siap_metrics(
    truth_presence: Mapping[str, Sequence[int]],
    assignments: Mapping[int, Mapping[str, str | None]],
) -> SiapResult:
    """SIAP completeness/ambiguity/spuriousness from a pre-computed assignment.

    `truth_presence[truth_id]` lists the time indices `truth_id` is
    trackable (present in the scene). `assignments[t][track_id]` is the
    `truth_id` a system track is matched to at time `t` (by whatever gating
    rule the caller used to compare `Track` against truth, e.g.
    nearest-neighbour within a gate distance), or `None` if the track
    matches no truth (a spurious/false track). Time indices absent from
    `assignments` have no tracks present that step.
    """
    n_truth_steps = sum(len(steps) for steps in truth_presence.values())
    n_track_steps = sum(len(tracks) for tracks in assignments.values())

    matched_tracks_per_truth: dict[str, set[str]] = {tid: set() for tid in truth_presence}
    covered = 0
    spurious_steps = 0
    for t, track_map in assignments.items():
        matched_truth_at_t: set[str] = set()
        for track_id, truth_id in track_map.items():
            if truth_id is None:
                spurious_steps += 1
                continue
            matched_truth_at_t.add(truth_id)
            matched_tracks_per_truth.setdefault(truth_id, set()).add(track_id)
        for truth_id in matched_truth_at_t:
            if t in truth_presence.get(truth_id, ()):
                covered += 1

    completeness = covered / n_truth_steps if n_truth_steps else 0.0

    matched_truths = [tid for tid, tracks in matched_tracks_per_truth.items() if tracks]
    ambiguity = (
        sum(len(matched_tracks_per_truth[tid]) for tid in matched_truths) / len(matched_truths)
        if matched_truths
        else 0.0
    )

    spuriousness = spurious_steps / n_track_steps if n_track_steps else 0.0

    return SiapResult(
        completeness=completeness,
        ambiguity=ambiguity,
        spuriousness=spuriousness,
        n_truth_steps=n_truth_steps,
        n_track_steps=n_track_steps,
    )


# ---------------------------------------------------------------------------
# Lead time (ROADMAP 2.4, 9.5)
# ---------------------------------------------------------------------------


def lead_time_s(
    t_event_s: float,
    alert_times_s: Sequence[float],
    active: Sequence[bool],
) -> float | None:
    """Lead time `L = t_event - t_first_valid_alert` (ROADMAP 2.4, 9.5).

    `alert_times_s`/`active` is a strictly increasing alert-state trace
    (e.g. one boolean per scan: "an alert of this tier is raised"). A valid
    alert is the start of the contiguous `True` run that is still `True` at
    (or at the last sample at or before) `t_event_s`; earlier `True` runs
    that clear before the event are flip-flops and do not count here (they
    feed a separate alert-stability metric). Returns `None` if no alert is
    active at the event (missed event) or there is no sample at or before
    `t_event_s`.
    """
    times = np.asarray(alert_times_s, dtype=float)
    act = np.asarray(active, dtype=bool)
    if times.shape != act.shape:
        raise ValueError("alert_times_s and active must have the same length")
    if times.ndim != 1 or times.size == 0:
        raise ValueError("alert_times_s must be a non-empty 1-D sequence")
    if np.any(np.diff(times) <= 0):
        raise ValueError("alert_times_s must be strictly increasing")

    mask = times <= t_event_s
    if not np.any(mask):
        return None
    times = times[mask]
    act = act[mask]
    if not bool(act[-1]):
        return None

    start_idx = len(act) - 1
    while start_idx > 0 and act[start_idx - 1]:
        start_idx -= 1
    return float(t_event_s - times[start_idx])


# ---------------------------------------------------------------------------
# CFAR empirical vs nominal Pfa (SC7, E1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PfaResult:
    n_trials: int
    n_false_alarms: int
    empirical_pfa: float
    nominal_pfa: float
    ci_low: float
    ci_high: float
    confidence: float
    within_ci: bool


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for `k` successes out of `n` trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= n")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, alpha / 2.0))
    upper = 1.0 if k == n else float(betaincinv(k + 1, n - k, 1.0 - alpha / 2.0))
    return lower, upper


def cfar_empirical_pfa(
    n_false_alarms: int,
    n_trials: int,
    nominal_pfa: float,
    confidence: float = 0.95,
) -> PfaResult:
    """Check SC7: does the empirical Pfa on noise-only frames bracket the
    nominal CFAR design Pfa, within a binomial confidence interval?
    """
    if not 0 < nominal_pfa < 1:
        raise ValueError("nominal_pfa must be in (0, 1)")
    ci_low, ci_high = clopper_pearson_interval(n_false_alarms, n_trials, confidence)
    empirical = n_false_alarms / n_trials
    return PfaResult(
        n_trials=n_trials,
        n_false_alarms=n_false_alarms,
        empirical_pfa=empirical,
        nominal_pfa=nominal_pfa,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        within_ci=ci_low <= nominal_pfa <= ci_high,
    )


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals (ROADMAP 10.3: bootstrap CIs for every stat)
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    rng: np.random.Generator,
    statistic: Callable[[np.ndarray], Any] = np.mean,
    n_resamples: int = 2000,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for `statistic` over `values`.

    Returns `(point_estimate, ci_low, ci_high)`. `rng` must be passed
    explicitly (CLAUDE.md rule 5: no global seeds); the same `rng` state
    always reproduces the same CI.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    point = float(statistic(arr))
    n = arr.size
    resampled = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        resampled[i] = statistic(sample)
    alpha = 1.0 - confidence
    lo, hi = np.quantile(resampled, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(lo), float(hi)
