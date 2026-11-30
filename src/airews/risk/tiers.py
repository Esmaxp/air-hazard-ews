"""Tiered alert-level state machine with hysteresis (ROADMAP 9.2).

One `TierState` per (track, volume). `step_tier` is pure apart from mutating
the state it is given, so it can be replayed on any probability trace (e.g. by
eval-bench threshold sweeps) without the rest of the engine.

Rules (thresholds from `RiskConfig`; defaults are uncalibrated placeholders):
- Raise: tier L is "armed" when P(event within L.horizon_s) > L.p_raise for
  L.k_raise consecutive scans. The highest armed tier above the current level
  is entered immediately (escalation is never delayed further). Same semantics
  as the video `ZoneRiskEngine`: same-or-worse reacts at once, downgrades wait.
- Clean scan: P(event within current.horizon_s) < current.p_clear.
- Downgrade: only after `m_clean` consecutive clean scans AND at least
  `min_hold_scans` scans since the tier was entered. The new level is the
  highest lower tier whose own probability is still >= its p_clear (inside its
  hysteresis band), else "none". Counters restart after any level change.
- [A] Separate raise and clear thresholds (p_clear < p_raise) form the band
  that prevents chatter; m_clean and min_hold_scans form the hysteresis window
  in scans (defaults 3 and 3, i.e. about 0.3 s at a 10 Hz scan rate -- a
  placeholder, to be chosen with the thresholds on validation data).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from airews.risk.config import SEVERITY, TIER_ORDER, RiskConfig


@dataclass
class TierState:
    level: str = "none"
    raise_counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIER_ORDER, 0))
    clean_count: int = 0
    held_scans: int = 0


def step_tier(state: TierState, p_by_level: dict[str, float], config: RiskConfig) -> str:
    """Advance `state` by one scan given P(event within each tier's horizon).

    Returns a short human-readable reason for the decision. `state.level` holds
    the new level afterwards.
    """
    for tier in config.tiers:
        if p_by_level[tier.level] > tier.p_raise:
            state.raise_counts[tier.level] += 1
        else:
            state.raise_counts[tier.level] = 0

    armed = "none"
    for tier in config.tiers:  # ordered low -> high severity
        if state.raise_counts[tier.level] >= tier.k_raise:
            armed = tier.level

    prev = state.level
    if SEVERITY[armed] > SEVERITY[prev]:
        t = config.tier(armed)
        state.level = armed
        state.clean_count = 0
        state.held_scans = 0
        return (
            f"raise {prev}->{armed}: p({t.horizon_s:g}s)={p_by_level[armed]:.3f}"
            f">{t.p_raise:g} for {state.raise_counts[armed]} scan(s)"
        )

    if prev == "none":
        return "no tier armed"

    cur = config.tier(prev)
    state.held_scans += 1
    if p_by_level[prev] < cur.p_clear:
        state.clean_count += 1
    else:
        state.clean_count = 0

    if state.clean_count >= config.m_clean and state.held_scans >= config.min_hold_scans:
        new = "none"
        for tier in config.tiers:
            if SEVERITY[tier.level] < SEVERITY[prev] and p_by_level[tier.level] >= tier.p_clear:
                new = tier.level
        state.level = new
        state.clean_count = 0
        state.held_scans = 0
        for lvl in TIER_ORDER:
            if SEVERITY[lvl] > SEVERITY[new]:
                state.raise_counts[lvl] = 0
        return f"downgrade {prev}->{new} after {config.m_clean} clean scan(s)"

    return (
        f"hold {prev}: clean {state.clean_count}/{config.m_clean}, "
        f"held {state.held_scans}/{config.min_hold_scans}"
    )
