"""Client-side check of the radar tab's plan view: a target at a known range/azimuth must land on
the right canvas pixel. Runs `planGeometry` from apps/web/radar.js in node; skipped without node."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

RADAR_JS = Path(__file__).resolve().parents[2] / "apps" / "web" / "radar.js"
NODE = shutil.which("node")
# The fan grid of the scripted fallback source, and the full circle the live source sends
# (`eval.radar_live_source`: azimuth_min/max_deg are exactly -180/+180).
GRID = {"range_max_m": 1000.0, "azimuth_min_deg": -29.0, "azimuth_max_deg": 29.0}
GRID_360 = {"range_max_m": 1000.0, "azimuth_min_deg": -180.0, "azimuth_max_deg": 180.0}
W, H = 760, 700


def _plan_geometry_source() -> str:
    src = RADAR_JS.read_text(encoding="utf-8")
    m = re.search(r"function planGeometry\(grid, W, H, dpr\) \{.*?\n\}\n", src, re.S)
    assert m, "planGeometry not found in radar.js"
    return m.group(0)


def _project(points_ra: list[tuple[float, float]], grid: dict | None = None) -> dict:
    enu = [(r * math.sin(math.radians(a)), r * math.cos(math.radians(a))) for r, a in points_ra]
    script = (
        _plan_geometry_source()
        + f"var g = planGeometry({json.dumps(grid or GRID)}, {W}, {H}, 1);\n"
        + f"var pts = {json.dumps(enu)}.map(function(p) {{ return [g.px(p[0]), g.py(p[1])]; }});\n"
        + "console.log(JSON.stringify({cx: g.cx, cy: g.cy, base: g.base, scale: g.scale,"
        + " full: !!g.full, pts: pts}));\n"
    )
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_known_targets_land_on_the_right_pixel():
    g = _project([(400.0, 0.0), (40.0, 0.0), (300.0, 20.0)])
    (x400, y400), (x40, y40), (x300, y300) = g["pts"]
    assert abs(x400 - g["cx"]) < 1e-6 and abs(x40 - g["cx"]) < 1e-6
    assert math.isclose(g["base"] - y400, 400 * g["scale"], rel_tol=1e-9)
    assert math.isclose(g["base"] - y40, 40 * g["scale"], rel_tol=1e-9)
    assert y400 < y40 < g["base"], "farther is higher on screen"
    assert x300 > g["cx"]
    assert math.isclose(
        math.hypot(x300 - g["cx"], g["base"] - y300), 300 * g["scale"], rel_tol=1e-9
    )
    assert math.isclose(
        math.degrees(math.atan2(x300 - g["cx"], g["base"] - y300)), 20.0, abs_tol=1e-6
    )


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_whole_grid_fits_on_the_canvas_control_arm():
    g = _project([(1000.0, -29.0), (1000.0, 29.0), (1000.0, 0.0), (1.0, 0.0)])
    for x, y in g["pts"]:
        assert 0 <= x <= W and 0 <= y <= H, "the far edge of the FOV must stay on screen"
    assert g["full"] is False, "a 58 deg fan must not switch to the full-circle layout"


# --------------------------------------------------------- the live source's full 360 deg


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_360_degree_grid_puts_the_radar_in_the_centre():
    g = _project([(1000.0, 0.0), (1000.0, 180.0), (500.0, 90.0), (500.0, -90.0)], GRID_360)
    assert g["full"] is True
    assert math.isclose(g["cx"], W / 2) and math.isclose(g["cy"], H / 2)
    (xn, yn), (xs, ys), (xe, ye), (xw, yw) = g["pts"]
    # north is up, south is down, east is right, west is left, all about the centre
    assert math.isclose(xn, g["cx"], abs_tol=1e-6) and yn < g["cy"]
    assert math.isclose(xs, g["cx"], abs_tol=1e-6) and ys > g["cy"]
    assert xe > g["cx"] and math.isclose(ye, g["cy"], abs_tol=1e-6)
    assert xw < g["cx"] and math.isclose(yw, g["cy"], abs_tol=1e-6)
    assert math.isclose(g["cy"] - yn, 1000.0 * g["scale"], rel_tol=1e-9)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_whole_circle_fits_on_the_canvas():
    ring = [(1000.0, a) for a in range(-180, 181, 15)]
    g = _project(ring, GRID_360)
    for x, y in g["pts"]:
        assert 0 <= x <= W and 0 <= y <= H, "the 1000 m ring must stay on screen all round"
    # and it must actually fill the canvas, not shrink into a dot
    assert 1000.0 * g["scale"] > min(W, H) / 2 - 40
