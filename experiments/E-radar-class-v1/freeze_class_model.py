"""Freeze the demo's radar class model from E-radar-class-v1, by the pre-registered rule.

    python experiments/E-radar-class-v1/freeze_class_model.py

Reads `experiments/E-radar-class-v1/final.json` and writes
`configs/radar/demo_class_model.json`, which is the only place the live radar source will take
a classifier from (`eval.radar_live_source.load_class_model`). Nothing is chosen here: the arm
is whatever `decision.shipped_arm` says, and that field was computed by the rule fixed in
`PREREGISTRATION.md` before the run:

    the learned arm ships only if it beats `KinematicBaseline` on VALIDATION by >= 0.03
    macro-F1 AND its bootstrap CI's lower bound exceeds the baseline's point estimate.

Two guards, both deliberate:

1. The file records `scenario_set_hash`. Two of the features are geometric (`range_mean_m`,
   `age_scans`), so a model measured on one scenario set says nothing about another; the live
   source refuses a file whose hash does not match the geometry it is running, exactly as it
   does for the operating point.

2. A **baseline** arm needs no artefact at all - it is rule-based, so its configuration *is*
   the model and it is written out in full. A **learned** arm needs its fitted numbers, and
   `run.py` does not save them; this script refuses rather than invent them, and says what to
   run instead. Refusing is cheap, and a model frozen from a refit nobody recorded is not.
"""

from __future__ import annotations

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

FINAL = REPO_ROOT / "experiments" / "E-radar-class-v1" / "final.json"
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
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    # Defaults are run 1. The demo's own geometry is a second run of the same
    # pre-registration (its amendment), so the file to freeze from is an argument.
    ap.add_argument("--final", type=Path, default=FINAL)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    # Resolved, because the paths are also written into the frozen file relative to the repo
    # root and a relative CLI argument would crash `relative_to`.
    final_path, out_path = Path(args.final).resolve(), Path(args.out).resolve()

    if not final_path.is_file():
        print(f"no results at {final_path}: run experiments/E-radar-class-v1/run.py first")
        return 2
    final = json.loads(final_path.read_text(encoding="utf-8"))
    decision = final["decision"]
    arm = decision["shipped_arm"]

    if arm == "learned":
        print(
            "the LEARNED arm won its decision rule, and run.py does not persist the fitted\n"
            "pipeline, so this script cannot freeze it without inventing numbers.\n"
            "Run experiments/E-radar-class-v1/export_learned.py (refits on the TRAIN split\n"
            "only, deterministically from the same seed; it scores nothing, so it does not\n"
            "touch the once-only test rule), then re-run this script."
        )
        return 3

    baseline = KinematicBaseline()
    val = final["arms"]["baseline"]["val"]
    test = final["arms"].get("baseline", {}).get("test")

    out = {
        "_comment": (
            "FROZEN by experiments/E-radar-class-v1/freeze_class_model.py from "
            f"{final_path.relative_to(REPO_ROOT).as_posix()}, by the rule pre-registered "
            "before that run. Do not hand-edit; re-run the experiment and this script. "
            "The class is a "
            "DISPLAY: it never reaches the forecaster, the risk engine or the alarm."
        ),
        "experiment_id": final["exp_id"],
        "git_commit": final.get("git_commit") or git_commit(),
        "frozen_by_commit": git_commit(),
        "config_hash": final["config_hash"],
        "scenario_set_hash": final["scenario_set_hash"],
        "scenario_set_id": final.get("scenario_set_id"),
        # The set hash does not cover the generator's kinematics table (a module constant), so
        # this records it separately: adding a class or widening a speed range would otherwise
        # leave every guard satisfied over different data. See `generator_physics_hash`.
        "generator_physics_hash": generator_physics_hash(),
        "generator_physics_hash_scope": (
            "scenario.generate._CLASS_KINEMATICS only; the per-family class pools are inline in "
            "generate_scenario and are NOT covered, and demo_operating_point.json carries no "
            "such field at all"
        ),
        "arm": "baseline",
        "arm_why": decision["rule"],
        "decision": {
            "baseline_val_macro_f1": decision["baseline_val_macro_f1"],
            "learned_val_macro_f1": decision["learned_val_macro_f1"],
            "margin": decision["margin"],
            "learned_ships": decision["learned_ships"],
        },
        "classes": list(RADAR_CLASSES),
        "feature_names": list(FEATURE_NAMES),
        "baseline_config": baseline.as_dict()["config"],
        "min_observations": int(MIN_OBSERVATIONS),
        "min_observations_why": (
            "a training row needed this many observations, so a live track is not named "
            "before it has them - detection gates classification, and so does evidence"
        ),
        "measured": {
            "data_role": "validation (the test split is scored once, in final.json)",
            "val_macro_f1": val["macro_f1"],
            "val_macro_f1_ci95": val["macro_f1_ci95_over_scenarios"],
            "val_per_class": val["per_class"],
            "val_n_tracks": val["n_tracks"],
            "test_macro_f1": None if test is None else test["macro_f1"],
            "test_macro_f1_ci95": None if test is None else test["macro_f1_ci95_over_scenarios"],
        },
        "caveats": [
            "Method demonstration: the classifier and the scene come from the same simulator, "
            "and the 5 dB drone/bird RCS gap is a constant the generator assigns per class. "
            "Real RCS fluctuates and overlaps. This says nothing about real drones and birds.",
            "Three classes only. The radar frame has no elevation and no rotor micro-Doppler, "
            "so a helicopter and an aeroplane are one class ('manned') and altitude - the "
            "generator's cleanest separator - is unavailable.",
            "Families S1-S4 are straight-line passes, so turn rate carries no class "
            "information here; S5-S8 do not exist yet.",
            "A live track is named from a PREFIX of its observations, while the measured "
            "macro-F1 is over whole tracks. The page shows how many scans each name rests on.",
            "The class is never consulted by the alarm: the frozen operating point was "
            "measured on a class-agnostic chain and a class-aware alarm would void it.",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path.relative_to(REPO_ROOT)}")
    print(
        f"  arm={out['arm']} val macro-F1={val['macro_f1']:.4f} "
        f"CI{val['macro_f1_ci95_over_scenarios']} min_obs={out['min_observations']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
