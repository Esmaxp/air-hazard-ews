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


def _scenario(range_m: float, azimuth_deg: float) -> Scenario:
    az = math.radians(azimuth_deg)
    east, north = range_m * math.sin(az), range_m * math.cos(az)
    states = np.array([[east, north, 0.0, 0.0, 0.0, 0.0]] * 2)
    spec = ScenarioSpec(
        scenario_id="panel", seed=0, family="S1", duration_s=10.0,
        radar_config_ref=RC.radar_config_ref,
    )
    ent = EntityTruth(
        entity_id="e", entity_class="drone", motion_model="cv",
        t_s=np.array([0.0, 10.0]), states_enu=states,
    )
    return Scenario(spec=spec, entities=(ent,))


def main() -> int:
    ap = argparse.ArgumentParser()
    default_fx = REPO_ROOT / "configs/radar/panel_fixtures.json"
    ap.add_argument("--fixtures", type=Path, default=default_fx)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    fx = json.loads(args.fixtures.read_text(encoding="utf-8"))
    cell_r, cell_a = RC.range_cell_m, math.degrees(RC.azimuth_cell_rad)
    print(f"fixture: {fx['name']}  (grid cell {cell_r:g} m x {cell_a:g} deg)")
    print(f"{'target':10s} {'truth':>16s} {'plots':>5s} {'range err':>10s} {'az err':>8s}  verdict")
    failed = False
    for t in fx["targets"]:
        frame = render_radar_frame(
            _scenario(t["range_m"], t["azimuth_deg"]), 1.0, np.random.default_rng(args.seed), RC, 0
        )
        plots, _ = radar_frame_to_plots_with_stages(frame, ImageProcChainConfig())
        truth = f"{t['range_m']:g} m {t['azimuth_deg']:g} deg"
        expect = t.get("expect", "detect")
        if expect == "miss":
            ok = len(plots) == 0
            failed |= not ok
            verdict = "ok (documented limit)" if ok else "FAIL (limit moved)"
            print(f"{t['id']:10s} {truth:>16s} {len(plots):>5d} {'-':>10s} {'-':>8s}  {verdict}")
            continue
        if len(plots) != 1:
            failed = True
            row = f"{t['id']:10s} {truth:>16s} {len(plots):>5d} {'-':>10s} {'-':>8s}"
            print(f"{row}  FAIL (expected 1 plot)")
            continue
        p = plots[0]
        de = p.range_m - t["range_m"]
        da = math.degrees(p.azimuth_rad) - t["azimuth_deg"]
        ok = abs(de) <= cell_r and abs(da) <= cell_a
        failed |= not ok
        row = f"{t['id']:10s} {truth:>16s} {1:>5d} {de:>9.1f}m {da:>7.1f}d"
        print(f"{row}  {'ok' if ok else 'FAIL'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
