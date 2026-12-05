"""Freeze the demo's radar alarm threshold from E1-radar-5hz, by the pre-registered rule.

    python experiments/E1-radar-5hz/freeze_operating_point.py

A copy of `experiments/E1-radar-centre/freeze_operating_point.py` with the same selection rule
(so the two runs stay comparable), differing in exactly three ways:

1. it reads this run's `final.json`;
2. the scan-counted parameters are **derived from the run's own recorded `scan_hz`** through
   `airews.eval.scan_rate`, instead of being typed in as `{advisory: 2, caution: 2, warning: 1}`
   -- they depend on the rate now, so a literal here could silently disagree with what was
   measured;
3. it records `scan_hz`, `m_clean` and `min_hold_scans` in the frozen file. The previous file
   recorded none of them, which is how a scan-rate change could pass the live source's guard
   unnoticed (now fixed: a file frozen at one rate is refused by a source at another).

Reads `experiments/E1-radar-5hz/final.json` and writes
`configs/radar/demo_operating_point.json`. The selection rule was fixed in
`PREREGISTRATION.md` BEFORE the run and is implemented here literally:

    among the operating points at <= 1.0 false alert/h, take the one with the largest
    median lead time; if no point reaches that rate, take the lowest-rate point and
    record that SC2's rate target is met at no point of the grid.

Nothing is chosen by hand and no threshold is typed into any source file: the live radar
source refuses to start without this file (`eval.radar_live_source.load_operating_point`)
and refuses to use it if its `scenario_set_hash` does not match the geometry it is running
(a threshold does not transfer across geometries).

[A] The rate target 1.0 false alert/h is SC2's, taken from CLAUDE.md, not measured here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from airews.eval.radar_live_source import generator_physics_hash  # noqa: E402
from airews.eval.scan_rate import rescale_scans  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
FINAL = REPO_ROOT / "experiments" / "E1-radar-5hz" / "final.json"
OUT = REPO_ROOT / "configs" / "radar" / "demo_operating_point.json"
RATE_TARGET_PER_HOUR = 1.0
# [A] Half the geometric ceiling of 0.8095. See the long comment at its use site.
SC2_RECALL_AT_20S_FLOOR = 0.40
# The 2 Hz baseline counts. `eval.e1._risk_config` rescales these to the run's scan rate, and
# so does this script, from the SAME function -- there is no second source of truth.
K_RAISE_AT_BASELINE = {"advisory": 2, "caution": 2, "warning": 1}
TIER_HORIZONS_S = {"advisory": 60.0, "caution": 30.0, "warning": 10.0}
P_CLEAR_FACTOR = 0.6  # as swept in E1: p_clear = 0.6 * p_raise


def _median(row: dict) -> float:
    v = row.get("lead_time_s_median")
    return float("-inf") if v is None else float(v)


def select(rows: list[dict]) -> tuple[dict, bool, str]:
    """Return (chosen row, rate target met, the rule as applied)."""
    affordable = [
        r for r in rows if (r.get("false_alerts_per_hour") or 0.0) <= RATE_TARGET_PER_HOUR
    ]
    if affordable:
        best = max(affordable, key=_median)
        return (
            best,
            True,
            f"largest median lead among the {len(affordable)} points at "
            f"<= {RATE_TARGET_PER_HOUR} false alerts/h",
        )
    best = min(rows, key=lambda r: r.get("false_alerts_per_hour") or float("inf"))
    return (
        best,
        False,
        f"no point reached {RATE_TARGET_PER_HOUR} false alerts/h; lowest-rate point taken",
    )


def _source_label(final: Path) -> str:
    """The run this file was frozen from, repo-relative, whatever the argument looked like."""
    resolved = final.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, default=FINAL)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    data = json.loads(a.final.read_text(encoding="utf-8"))
    rows = data["h1_operating_curve"]
    row, met, rule = select(rows)
    p_raise = float(row["p_raise"])
    # Taken from the run, never assumed: everything scan-counted is derived from it.
    scan_hz = float(data["config"]["scan_hz"])
    k_raise = {lv: rescale_scans(k, scan_hz) for lv, k in K_RAISE_AT_BASELINE.items()}
    recall_leg_met = bool(
        (row["recall_at_lead_ge_20s"] or 0.0) >= SC2_RECALL_AT_20S_FLOOR
    )
    payload = {
        # The source path is read from the argument, never typed in: this script is reused
        # with `--final` for E1-radar-5hz-fine, and a hard-coded path would have put a false
        # provenance claim into a frozen file. It did, once, and that is why this is derived.
        "_comment": (
            "FROZEN by experiments/E1-radar-5hz/freeze_operating_point.py from "
            f"{_source_label(a.final)}, by the rule pre-registered "
            "before that run. Validation data only: Track P has no test set. Do not "
            "hand-edit; re-run the experiment and the script."
        ),
        # The experiment is the DIRECTORY it was run into; `--exp-id` exists now, so this
        # run's own `exp_id` field should agree. Both are recorded anyway.
        "experiment_id": a.final.parent.name,
        "e1_exp_id_field": data["exp_id"],
        "git_commit": data["git_commit"],
        "e1_config_hash": data["config_hash"],
        "scenario_set_id": data["config"]["scenarios"]["set_id"],
        "scenario_set_hash": data["scenario_set_hash"],
        # The scan rate the curve was measured at. `scenario_set_hash` does NOT cover it
        # (ScenarioSetConfig has no scan_hz), and every window below is counted in SCANS, so
        # without this key a rate change would silently inherit another rate's threshold.
        "scan_hz": scan_hz,
        "scan_counted_params_note": (
            "k_raise/m_clean/min_hold_scans are in SCANS. They are rescaled from the 2 Hz "
            "baseline to the same wall-clock window by airews.eval.scan_rate (ceil, identity "
            "at 2 Hz), as pre-registered before this run."
        ),
        "selection_rule": rule,
        "data_role": "validation (no Track P test set exists)",
        "p_raise": p_raise,
        "p_clear": round(P_CLEAR_FACTOR * p_raise, 6),
        "k_raise": k_raise,
        "m_clean": rescale_scans(3, scan_hz),
        "min_hold_scans": rescale_scans(3, scan_hz),
        "tier_horizons_s": TIER_HORIZONS_S,
        # SC2 is a JOINT claim: recall at lead >= 20 s AND <= 1 false alert/h. Recording one
        # boolean called "sc2_..._met" invites a reader to quote it as "SC2 met", so both legs
        # are written out separately and the joint verdict is written too.
        #
        # The recall leg needs a FLOOR, and CLAUDE.md states none. Until 2026-12-05 this code
        # used `> 0.0`, which is not a success test: it was silently correct only because the
        # 2 Hz run measured exactly 0.000, and the 5 Hz run's 0.016 - ONE event scenario out of
        # 63 - flipped it to True and claimed SC2's hardest leg was met. The floor below is an
        # [A] assumption, recorded here rather than left implicit, and it is set at half the
        # geometric ceiling (0.8095, the share of event scenarios whose event happens at least
        # 20 s into the run): below that the system misses most intrusions at that lead, which
        # no reading of SC2 calls "met". It does not change the 2 Hz verdict (0.000 < floor).
        "sc2_recall_floor_assumption": SC2_RECALL_AT_20S_FLOOR,
        "sc2_rate_target_met": met,
        "sc2_recall_at_lead_ge_20s": row["recall_at_lead_ge_20s"],
        "sc2_recall_at_lead_ge_20s_met": recall_leg_met,
        "sc2_met": bool(met and recall_leg_met),
        "sc2_note": (
            f"at this point the rate is {row['false_alerts_per_hour']:.2f}/h (<= "
            f"{RATE_TARGET_PER_HOUR} ok) but recall at lead >= 20 s is "
            f"{row['recall_at_lead_ge_20s']:.3f} against a floor of "
            f"{SC2_RECALL_AT_20S_FLOOR}, so the recall leg is "
            f"{'met' if recall_leg_met else 'NOT met'}; the median lead here is "
            f"{row['lead_time_s_median']} s. Buying 20 s of lead costs far more false alerts "
            "(see the full curve in final.json / RESULTS.md)."
        ),
        "class_aware": False,
        # Required by the loader since ADR-011: the scenario-set hash covers the config
        # dataclass and not `scenario.generate._CLASS_KINEMATICS`, so without this a threshold
        # measured before an entity class was added would keep being accepted.
        "generator_physics_hash": generator_physics_hash(),
        "measured": {
            "false_alerts_per_hour": row["false_alerts_per_hour"],
            "false_alerts": row["false_alerts"],
            "benign_hours": row["benign_hours"],
            "h1_recall": row["h1_recall"],
            "h1_recall_ci95_over_scenarios": row["h1_recall_ci95_over_scenarios"],
            "lead_time_s_median": row["lead_time_s_median"],
            "lead_time_s_p25_p75": row["lead_time_s_p25_p75"],
            "recall_at_lead_ge_20s": row["recall_at_lead_ge_20s"],
            "max_possible_recall_at_lead_ge_20s": row["max_possible_recall_at_lead_ge_20s"],
            "n_event_scenarios": row["n_event_scenarios"],
        },
        "caveats": [
            "Class-agnostic: a bird can raise this alarm (no classifier in Track P until G2).",
            "Benign traffic here is families S1-S3 only: straight-line passes, no "
            "approach-and-abort, no flocks, no degraded sensing (S5-S8 are not built).",
            "No IMM arm exists (ADR-006 Section 4c), so SC2's baseline comparison is absent.",
        ],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rule: {rule}")
    print(
        f"chosen p_raise {p_raise} -> {row['false_alerts_per_hour']:.2f} false alerts/h, "
        f"median lead {row['lead_time_s_median']}, recall {row['h1_recall']:.3f}, "
        f"recall@>=20s {row['recall_at_lead_ge_20s']:.3f}"
    )
    print(f"SC2 rate target met: {met}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
