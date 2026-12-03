#!/usr/bin/env python3
"""Offline check of the radar-frame chain against known-target fixtures.

Injects each target of `configs/radar/panel_fixtures.json` through the real renderer
(`render_radar_frame`), runs the CFAR + morphology + CCL chain, and reports, per target,
the number of plots and the range/azimuth error against the truth the fixture states.
Exit code 1 if any target is missed, duplicated, or off by more than one grid cell.

    python scripts/eval_radar_panel.py [--fixtures PATH] [--seed N]

No data files, no network. The truth lives only in the fixture file (this script is
eval-side), never in the frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]

from airews.frames import render_radar_frame  # noqa: E402
from airews.imgproc import ImageProcChainConfig, radar_frame_to_plots_with_stages  # noqa: E402
from airews.stream.chain2_radar import DEMO_RADAR_CONFIG as RC  # noqa: E402
from contracts.scenario import ScenarioSpec  # noqa: E402
from contracts.truth import EntityTruth, Scenario  # noqa: E402


def _scenario(entities: list[dict]) -> Scenario:
    """Constant-velocity drone-RCS entities; each starts at (range_m, azimuth_deg) at t=0."""
    spec = ScenarioSpec(
        scenario_id="panel",
        seed=0,
        family="S1",
        duration_s=10.0,
        radar_config_ref=RC.radar_config_ref,
    )
    ents = []
    for i, e in enumerate(entities):
        az = math.radians(e["azimuth_deg"])
        e0, n0 = e["range_m"] * math.sin(az), e["range_m"] * math.cos(az)
        ve, vn = e.get("vel_east_mps", 0.0), e.get("vel_north_mps", 0.0)
        states = np.array(
            [[e0, n0, 0.0, ve, vn, 0.0], [e0 + 10 * ve, n0 + 10 * vn, 0.0, ve, vn, 0.0]]
        )
        ents.append(
            EntityTruth(
                entity_id=f"e{i}",
                entity_class="drone",
                motion_model="cv",
                t_s=np.array([0.0, 10.0]),
                states_enu=states,
            )
        )
    return Scenario(spec=spec, entities=tuple(ents))


def _truth_at(e: dict, t_s: float) -> tuple[float, float]:
    az = math.radians(e["azimuth_deg"])
    east = e["range_m"] * math.sin(az) + e.get("vel_east_mps", 0.0) * t_s
    north = e["range_m"] * math.cos(az) + e.get("vel_north_mps", 0.0) * t_s
    return math.hypot(east, north), math.degrees(math.atan2(east, north))


def run_case(case: dict, seed: int) -> tuple[bool, str]:
    """Render, extract plots, compare with the case's expectation. Returns (ok, detail)."""
    t_s = float(case.get("t_s", 1.0))
    cell_r, cell_a = RC.range_cell_m, math.degrees(RC.azimuth_cell_rad)
    frame = render_radar_frame(_scenario(case["entities"]), t_s, np.random.default_rng(seed), RC, 0)
    plots, _ = radar_frame_to_plots_with_stages(frame, ImageProcChainConfig())
    got = [(p.range_m, math.degrees(p.azimuth_rad)) for p in plots]
    if len(got) != case["expect_plots"]:
        return False, f"{len(got)} plots, expected {case['expect_plots']}"
    free = list(range(len(got)))
    errs = []
    for i in case["must_match"]:
        tr, ta = _truth_at(case["entities"][i], t_s)
        hit = next(
            (k for k in free if abs(got[k][0] - tr) <= cell_r and abs(got[k][1] - ta) <= cell_a),
            None,
        )
        if hit is None:
            return False, f"entity {i} ({tr:.0f} m, {ta:.1f} deg) has no plot within one cell"
        free.remove(hit)
        errs.append(f"e{i} {got[hit][0] - tr:+.1f} m {got[hit][1] - ta:+.1f} deg")
    return True, f"{len(got)} plots" + (" | " + ", ".join(errs) if errs else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    default_fx = REPO_ROOT / "configs/radar/panel_fixtures.json"
    ap.add_argument("--fixtures", type=Path, default=default_fx)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    fx = json.loads(args.fixtures.read_text(encoding="utf-8"))
    print(
        f"fixture: {fx['name']}  (grid cell {RC.range_cell_m:g} m x "
        f"{math.degrees(RC.azimuth_cell_rad):g} deg)"
    )
    failed = False
    for case in fx["cases"]:
        seeds = range(args.seed, args.seed + int(case.get("seeds", 1)))
        results = [run_case(case, s) for s in seeds]
        ok = all(r[0] for r in results)
        failed |= not ok
        detail = next((r[1] for r in results if not r[0]), results[0][1])
        if ok:
            verdict = "ok" if case["kind"] == "detect" else "ok (documented limit)"
        else:
            verdict = "FAIL" if case["kind"] == "detect" else "FAIL (limit moved)"
        n = f" x{len(results)} seeds" if len(results) > 1 else ""
        print(f"{case['id']:16s} {case['kind']:6s} {verdict:22s} {detail}{n}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
