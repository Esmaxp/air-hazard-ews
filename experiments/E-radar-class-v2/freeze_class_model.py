"""Freeze the demo's radar class model from E-radar-class-v2, by its pre-registered rule.

    python experiments/E-radar-class-v2/freeze_class_model.py

A sibling of `../E-radar-class-v1/freeze_class_model.py`, not a replacement: each run keeps the
freezer that matches its own result schema, the same way each E1 run keeps its own
`freeze_operating_point.py`. Two differences, both forced by what v2 changed:

1. it reads `macro_f1_present` (the corrected statistic) instead of `macro_f1`;
2. it can freeze the **learned** arm, because v2's runner serialises the fitted pipeline as
   plain numbers. The v1 freezer refused that case rather than invent them, and said so.

Nothing is chosen here. `decision.shipped_arm` was computed by the rule fixed in
`PREREGISTRATION.md` before the run, and this script writes out whichever arm it names.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from airews.classify.radar_kinematic import (  # noqa: E402
    FEATURE_NAMES,
    RADAR_CLASSES,
    KinematicBaseline,
)
from airews.eval.radar_class_dataset import MIN_OBSERVATIONS  # noqa: E402
from airews.eval.radar_live_source import generator_physics_hash  # noqa: E402

FINAL = REPO_ROOT / "experiments" / "E-radar-class-v2" / "final.json"
OUT = REPO_ROOT / "configs" / "radar" / "demo_class_model.json"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--final", type=Path, default=FINAL)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    final_path, out_path = Path(args.final).resolve(), Path(args.out).resolve()

    if not final_path.is_file():
        print(f"no results at {final_path}: run experiments/E-radar-class-v2/run.py first")
        return 2
    final = json.loads(final_path.read_text(encoding="utf-8"))
    decision = final["decision"]
    arm = decision["shipped_arm"]
    val = final["arms"][arm]["val"]

    out: dict = {
        "_comment": (
            "FROZEN by experiments/E-radar-class-v2/freeze_class_model.py from "
            f"{final_path.relative_to(REPO_ROOT).as_posix()}, by the rule pre-registered "
            "before that run. Do not hand-edit; re-run the experiment and this script. The "
            "class is a DISPLAY: it never reaches the forecaster, the risk engine or the alarm."
        ),
        "experiment_id": final["exp_id"],
        "git_commit": final.get("git_commit") or git_commit(),
        "frozen_by_commit": git_commit(),
        "config_hash": final["config_hash"],
        "scenario_set_hash": final["scenario_set_hash"],
        "scenario_set_id": final.get("scenario_set_id"),
        "generator_physics_hash": generator_physics_hash(),
        "generator_physics_hash_scope": (
            "scenario.generate._CLASS_KINEMATICS only; the per-family class pools are inline in "
            "generate_scenario and are NOT covered"
        ),
        "arm": "logreg" if arm == "learned" else "baseline",
        "arm_why": decision["rule"],
        "statistic": final["config"]["statistic"],
        "decision": {
            "baseline_val": decision["baseline_val"],
            "learned_val": decision["learned_val"],
            "margin": decision["margin"],
            "learned_ci_low": decision["learned_ci_low"],
            "learned_ships": decision["learned_ships"],
        },
        "classes": list(RADAR_CLASSES),
        "feature_names": list(FEATURE_NAMES),
        "min_observations": int(MIN_OBSERVATIONS),
        "min_observations_why": (
            "a training row needed this many observations, so a live track is not named "
            "before it has them - detection gates classification, and so does evidence"
        ),
        "measured": {
            "data_role": "validation (the shipped arm's single test score is below, if any)",
            # `val_macro_f1` is the key the page and the live source read; it holds the
            # corrected statistic, and the uncorrected one is kept beside it so the two are
            # never confused.
            "val_macro_f1": val["macro_f1_present"],
            "val_macro_f1_ci95": val["macro_f1_present_ci95"],
            "val_macro_f1_statistic": "macro_f1_present",
            "val_macro_f1_uncorrected": val["macro_f1_plain"],
            "val_macro_f1_uncorrected_ci95": val["macro_f1_plain_ci95"],
            "val_per_class": val["per_class"],
            "val_n_tracks": val["n_tracks"],
            "resamples_missing_class": val["resamples_missing_class"],
        },
        "caveats": [
            "Method demonstration: the classifier and the scene come from the same simulator, "
            "and the per-class RCS values are constants it assigns. Real RCS fluctuates and "
            "overlaps. This says nothing about real drones, birds or rotorcraft.",
            "No rotor micro-Doppler exists in this chain, so helicopter against fixed-wing "
            "rests on speed (overlapping ranges) and 5 dB of RCS alone (ADR-011).",
            "Families S1-S4 are straight-line passes, so turn rate carries no class "
            "information here; S5-S8 do not exist.",
            "A live track is named from a PREFIX of its observations, while every figure here "
            "is over whole tracks. The page shows how many scans each name rests on.",
            "The class is never consulted by the alarm: the frozen operating point was "
            "measured on a class-agnostic chain and a class-aware alarm would void it.",
            "41.7% of drone tracks carry a mean speed outside the generator's whole drone "
            "range (a tracker defect, measured in E-radar-class-abstain-v1). A model that "
            "classifies them correctly is reading the other features around a broken one.",
        ],
    }

    if out["arm"] == "logreg":
        if "linear_model" not in final:
            print("the learned arm ships but final.json carries no `linear_model` block")
            return 3
        out["linear_model"] = final["linear_model"]
        t = final.get("test_once", {}).get("all_test_scenarios")
        if t is not None:
            out["measured"]["test_macro_f1"] = t["macro_f1_present"]
            out["measured"]["test_macro_f1_ci95"] = t["macro_f1_present_ci95"]
            out["measured"]["test_per_class"] = t["per_class"]
            out["measured"]["test_note"] = (
                "scored exactly once, the learned arm's first and last test evaluation "
                "(pre-registered). The baseline's single test score was spent in "
                "experiments/E-radar-class-heli (0.7079)."
            )
    else:
        out["baseline_config"] = KinematicBaseline().as_dict()["config"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path.relative_to(REPO_ROOT)}")
    print(
        f"  arm={out['arm']} val {val['macro_f1_present']:.4f} "
        f"CI{val['macro_f1_present_ci95']} min_obs={out['min_observations']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
