"""Client-side check of the radar plan view: a target at a known range/azimuth must land on the
right canvas pixel. Runs `planGeometry` from apps/web/app.js in node against a stub canvas and the
demo radar grid's own axes; skipped if node is not installed."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from airews.frames.grid import build_axes
from airews.stream.chain2_radar import DEMO_RADAR_CONFIG as RC

APP_JS = Path(__file__).resolve().parents[2] / "apps" / "web" / "app.js"
NODE = shutil.which("node")


def _plan_geometry_source() -> str:
    src = APP_JS.read_text(encoding="utf-8")
    m = re.search(r"function planGeometry\(frame\) \{.*?\n\}\n", src, re.S)
    assert m, "planGeometry not found in app.js"
    return m.group(0)


def _project(points_ra: list[tuple[float, float]]) -> dict:
    r_axis, a_axis = build_axes(RC)
    frame = {
        "range_axis_m": {"data": list(map(float, r_axis))},
        "azimuth_axis_rad": {"data": list(map(float, a_axis))},
    }
    enu = [(r * math.sin(math.radians(a)), r * math.cos(math.radians(a))) for r, a in points_ra]
    script = (
        "var window = {devicePixelRatio: 1};\n"
        "var planCanvas = {width: 480, height: 432};\n"
        + _plan_geometry_source()
        + f"var g = planGeometry({json.dumps(frame)});\n"
        + f"var pts = {json.dumps(enu)}.map(function(p) {{ return [g.px(p[0]), g.py(p[1])]; }});\n"
        + "console.log(JSON.stringify({cx: g.cx, base: g.base, scale: g.scale, pts: pts}));\n"
    )
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_known_targets_land_on_the_right_pixel():
    g = _project([(400.0, 0.0), (40.0, 0.0), (300.0, 20.0)])
    (x400, y400), (x40, y40), (x300, y300) = g["pts"]
    # 0 deg is straight up from the sensor; distance from the sensor scales with range
    assert abs(x400 - g["cx"]) < 1e-6 and abs(x40 - g["cx"]) < 1e-6
    assert math.isclose(g["base"] - y400, 400 * g["scale"], rel_tol=1e-9)
    assert math.isclose(g["base"] - y40, 40 * g["scale"], rel_tol=1e-9)
    assert y400 < y40 < g["base"], "farther is higher on screen; both above the sensor"
    # +20 deg is to the right, at the same pixel distance a 300 m range implies
    assert x300 > g["cx"]
    dist = math.hypot(x300 - g["cx"], g["base"] - y300)
    assert math.isclose(dist, 300 * g["scale"], rel_tol=1e-9)
    assert math.isclose(
        math.degrees(math.atan2(x300 - g["cx"], g["base"] - y300)), 20.0, abs_tol=1e-6
    )


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_whole_grid_fits_on_the_canvas_control_arm():
    r_max = float(build_axes(RC)[0][-1])
    g = _project([(r_max, -29.0), (r_max, 27.0), (r_max, 0.0)])
    for x, y in g["pts"]:
        assert 0 <= x <= 480 and 0 <= y <= 432, "the far edge of the FOV must stay on screen"
