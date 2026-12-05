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
        + " full: !!g.full, rMax: g.rMax, chain: g.range_chain_m, pts: pts}));\n"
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


# --------------------------------------------------------- the display zoom (2026-12-05)
# `view_range_m` zooms the DRAWING only. The 60 m protected volume is 6% of a 1000 m radius
# and unreadable, which is what the owner reported; the chain still measures to range_max_m,
# and the frozen operating point is tied to that geometry, so it must not move.

ZOOM_200 = {**GRID_360, "view_range_m": 200.0}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_zoom_scales_the_drawing_and_leaves_the_chain_range_alone():
    g = _project([(60.0, 0.0)], grid=ZOOM_200)
    assert g["rMax"] == 200.0, "the drawing is bounded by the zoom"
    assert g["chain"] == 1000.0, "...and still reports what the chain measures, for the caption"
    # the 60 m zone now spans 30% of the radius instead of 6%
    radius_px = 200.0 * g["scale"]
    assert 60.0 * g["scale"] / radius_px == pytest.approx(0.30)
    unzoomed = _project([(60.0, 0.0)], grid=GRID_360)
    assert g["scale"] == pytest.approx(5.0 * unzoomed["scale"]), "200 m view = 5x the 1000 m one"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_zoomed_view_still_fits_the_canvas_and_keeps_the_radar_centred():
    g = _project([(200.0, a * 1.0) for a in range(0, 360, 15)], grid=ZOOM_200)
    assert g["full"] is True and g["cx"] == W / 2 and g["cy"] == H / 2
    for x, y in g["pts"]:
        assert 0 <= x <= W and 0 <= y <= H


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_target_beyond_the_zoom_is_reported_out_of_view_not_drawn_off_ring():
    """drawPlan skips a blip whose range exceeds g.rMax and counts it instead, so no blip ever
    sits outside the ring that claims to bound the view. This pins the comparison it uses."""
    g = _project([(900.0, 0.0)], grid=ZOOM_200)
    assert 900.0 > g["rMax"], "the 900 m target is outside the 200 m view"
    (x, y) = g["pts"][0]
    assert y < 0, "and if it were drawn it would land off-canvas, which is why it is not"
    src = RADAR_JS.read_text(encoding="utf-8")
    assert "if (t.range_m > g.rMax) {" in src
    assert "görüş dışı" in src


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_an_absent_or_oversized_zoom_falls_back_to_the_chain_range():
    """A missing `view_range_m` must behave exactly as before the zoom existed, and a zoom
    wider than the chain is clamped by `viewGrid` in the page (checked here as source)."""
    assert _project([(60.0, 0.0)], grid=GRID_360)["rMax"] == 1000.0
    assert "view_range_m: Math.min(rview_m, base.range_max_m)" in RADAR_JS.read_text(
        encoding="utf-8"
    )


# ------------------------------------------- the cosmetic sweep, decoupled (2026-12-05)


def test_the_sweep_line_no_longer_follows_the_data_rate():
    """It used to complete one revolution per `rscan_s`, which made the owner's two complaints
    one number: at 2 Hz the line spun 2 rev/s ("too fast") and the blips updated at that same
    2 Hz ("frozen jumps"), so lowering the rate would fix one and worsen the other."""
    src = RADAR_JS.read_text(encoding="utf-8")
    sweep = re.search(r"function drawSweep\(c, g\) \{.*?\n\}\n", src, re.S)
    assert sweep, "drawSweep not found"
    body = sweep.group(0)
    assert "SWEEP_PERIOD_S" in body
    assert "rscan_s" not in body, "the sweep must not read the data rate any more"
    assert re.search(r"var SWEEP_PERIOD_S = 1\.0;", src)


def test_blips_are_still_not_interpolated_between_scans():
    """Drawing a position between two measured scans would draw something nothing measured.
    `rtargets` stays a hard replacement, and the page says so in Turkish.

    The sentence moved into the page's "ekranda ne görüyorum?" disclosure on 2026-12-05, when
    the panel captions were cut to one line each: the claim is still on screen, one click away,
    instead of five lines under the scope. So this test now looks where the operator reads it,
    and still requires that it exist somewhere.
    """
    raw = (RADAR_JS.parent / "index.html").read_text(encoding="utf-8")
    # Collapsed, because the page is wrapped for reading and the operator sees the rendered
    # sentence, not the source's line breaks.
    page = " ".join(raw.split())
    assert "ara karede ileri sayılmaz" in page
    assert "hiçbir ölçümün karşılığı olmayan bir konum" in page


def test_the_developer_panel_now_runs_in_step_with_the_radar():
    """Owner request 2026-12-05: the stage images must show the scan the blips came from.

    The throttle is kept, not deleted - `RADAR_DEV_TARGET_S` is the one constant that brings it
    back on a slower machine - but its default is 0, meaning every scan. Affordable by
    measurement: 9 ms to build a ~35 kB payload against a 200 ms budget at 5 Hz.
    """
    from airews.stream import app as app_mod

    assert app_mod.RADAR_DEV_TARGET_S == 0.0
    for period in (0.5, 0.2, 0.1, 2.0, 0.0):
        assert app_mod.radar_dev_every(period) == 1, f"every scan at {period} s"

    # The throttle still works when it is asked for.
    old = app_mod.RADAR_DEV_TARGET_S
    try:
        app_mod.RADAR_DEV_TARGET_S = 0.5
        assert app_mod.radar_dev_every(0.2) == 2, "5 Hz under a 2 Hz target"
        assert app_mod.radar_dev_every(2.0) == 1, "slower than the target: never skip"
        assert app_mod.radar_dev_every(0.0) == 1, "a zero period must not divide by zero"
    finally:
        app_mod.RADAR_DEV_TARGET_S = old
