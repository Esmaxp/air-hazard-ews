"""The developer panel's per-plot cutouts: display only, and pinned to be.

The panel was rebuilt on 2026-12-06 around the plots: one power map with axes, then a 21x21
window per plot carried through CFAR -> opening -> closing, each column coloured by what it
changed. The owner's instruction was explicit - change the display, not the algorithm - so the
load-bearing test here is `test_a_cutout_is_exactly_the_stage_window`: it decodes the PNG the
server actually sent and asserts, pixel for pixel, that it is the stage arrays' own window. A
change in CFAR, morphology or the component rule shows up as a changed cutout; a change in the
cutouts that is *not* in the stages fails the test.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

from airews.eval import dev_stage_view as dsv
from airews.eval.radar_live_source import LiveRadarConfig, LiveRadarSource, generator_physics_hash

# ------------------------------------------------------------------ the pure helpers


def test_diff_image_paints_kept_removed_and_added():
    prev = np.array([[1, 1, 0], [0, 1, 0]], dtype=bool)
    cur = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
    img = dsv.diff_image(prev, cur)
    assert tuple(img[0, 0]) == dsv.COLOUR_KEPT, "set before and after = survived"
    assert tuple(img[0, 1]) == dsv.COLOUR_REMOVED, "set before, gone now = this step removed it"
    assert tuple(img[0, 2]) == dsv.COLOUR_ADDED, "set now, not before = this step added it"
    assert tuple(img[1, 0]) == (0, 0, 0), "never set = background"
    assert dsv.diff_counts(prev, cur) == {"kept": 2, "removed": 1, "added": 1}


def test_a_step_that_changes_nothing_reports_nothing():
    """What the page turns into "değişiklik yok"."""
    m = np.array([[1, 0], [1, 1]], dtype=bool)
    counts = dsv.diff_counts(m, m)
    assert counts["removed"] == 0 and counts["added"] == 0
    assert counts["kept"] == 3
    assert {tuple(px) for row in dsv.diff_image(m, m) for px in row} <= {
        dsv.COLOUR_KEPT,
        (0, 0, 0),
    }, "an unchanged step must show no red and no green at all"


@pytest.mark.parametrize(
    ("center", "n", "expect"),
    [
        (100, 200, (90, 111, False)),  # comfortably interior
        (0, 200, (0, 21, True)),  # at the near edge: clipped, still 21 wide
        (199, 200, (179, 200, True)),  # at the far edge
        (5, 10, (0, 10, True)),  # axis shorter than the window
    ],
)
def test_window_bounds_clips_and_says_so(center, n, expect):
    assert dsv.window_bounds(center, n) == expect


def test_the_window_is_clipped_not_wrapped():
    """The chain does not wrap the +-180 deg azimuth seam, so neither may the picture of it."""
    start, stop, clipped = dsv.window_bounds(359, 360)
    assert (start, stop) == (339, 360) and clipped
    assert stop - start == dsv.CUTOUT_CELLS, "a clipped window keeps its size where it can"


def test_surviving_labels_applies_the_min_area_rule():
    labeled = np.zeros((10, 10), dtype=int)
    labeled[1, 1] = 1  # one cell
    labeled[5:8, 5:8] = 2  # nine cells

    class _S:
        pass

    st = _S()
    st.labeled = labeled
    assert dsv.surviving_labels(st, 1) == [1, 2]
    assert dsv.surviving_labels(st, 3) == [2], "a component under min_area is not a plot"
    assert dsv.surviving_labels(st, 99) == []


def test_grid_info_reads_the_frame_axes():
    g = dsv.grid_info(np.array([2.5, 7.5, 12.5]), np.deg2rad(np.array([-179.5, -178.5, -177.5])))
    assert g["n_range"] == 3 and g["n_azimuth"] == 3
    assert g["range_cell_m"] == pytest.approx(5.0)
    assert g["azimuth_cell_deg"] == pytest.approx(1.0)
    assert g["azimuth_min_deg"] == pytest.approx(-179.5)


# ------------------------------------------------------- against the real chain, end to end


def _op_path(tmp_path):
    import json

    cfg = LiveRadarConfig()
    path = tmp_path / "op.json"
    path.write_text(
        json.dumps(
            {
                "experiment_id": "E-dev-cutouts-test",
                "scan_hz": cfg.scan_hz,
                "scenario_set_id": cfg.scenarios.set_id,
                "scenario_set_hash": cfg.scenarios.config_hash(),
                "generator_physics_hash": generator_physics_hash(),
                "p_raise": 0.025,
                "p_clear": 0.015,
                "k_raise": {"advisory": 5, "caution": 5, "warning": 3},
                "tier_horizons_s": {"advisory": 60.0, "caution": 30.0, "warning": 10.0},
                "measured": {"false_alerts_per_hour": 0.0},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def dev_and_stages(tmp_path_factory):
    """One scan of the real chain, plus the payload the panel would receive for it."""
    tmp = tmp_path_factory.mktemp("devcut")
    src = LiveRadarSource(
        operating_point_path=_op_path(tmp), class_model_path=tmp / "no_class.json"
    )
    # Walk a few scans so the scene has confirmed targets and therefore plots to cut out.
    for k in range(6):
        src.snapshot(k * src.scan_period_s)
    dev = src.developer_view(5 * src.scan_period_s)
    assert dev is not None
    return dev, src._stages


def _decode(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, "the payload must carry a decodable PNG"
    return img


def test_the_payload_describes_the_grid_it_came_from(dev_and_stages):
    dev, stages = dev_and_stages
    g = dev["grid"]
    assert [g["n_azimuth"], g["n_range"]] == dev["image_size"]
    assert (g["n_range"], g["n_azimuth"]) == np.asarray(stages.cfar_mask).shape
    assert g["range_cell_m"] > 0 and g["azimuth_cell_deg"] > 0


def test_every_row_carries_four_cutouts_and_its_own_numbers(dev_and_stages):
    dev, stages = dev_and_stages
    rows = dev["plot_rows"]
    assert rows, "the scene must produce at least one plot for this test to mean anything"
    assert len(rows) <= dsv.MAX_CUTOUT_PLOTS
    assert dev["n_plots_total"] >= len(rows)
    n_r, n_a = np.asarray(stages.cfar_mask).shape
    snrs = [r["snr_db"] for r in rows]
    assert snrs == sorted(snrs, reverse=True), "rows are ordered by SNR, T1 strongest"
    for i, row in enumerate(rows):
        assert row["label"] == f"T{i + 1}"
        assert set(row["cutouts"]) == {"power", "cfar", "opened", "closed"}
        assert set(row["steps"]) == {"cfar", "opened", "closed"}
        r_c, a_c = row["cell"]
        assert 0 <= r_c < n_r and 0 <= a_c < n_a
        assert 0.0 <= row["azimuth_deg"] < 360.0, "the panel's axis is 0-360"
        assert row["area_cells"] >= 1


def test_a_cutout_is_exactly_the_stage_window(dev_and_stages):
    """The display-only pin: the PNGs are the stage arrays, not a redrawing of them.

    Decodes what the server sent and compares it with `diff_image` of the same window of the
    same stage arrays, flipped the way the panel flips every other image (far range on top).
    """
    dev, stages = dev_and_stages
    cfar = np.asarray(stages.cfar_mask) > 0
    opened = np.asarray(stages.opened_mask) > 0
    closed = np.asarray(stages.closed_mask) > 0
    for row in dev["plot_rows"]:
        w = row["window"]
        win = (slice(w["r0"], w["r0"] + w["h"]), slice(w["a0"], w["a0"] + w["w"]))
        expect = {
            "cfar": dsv.diff_image(cfar[win], cfar[win]),
            "opened": dsv.diff_image(cfar[win], opened[win]),
            "closed": dsv.diff_image(opened[win], closed[win]),
        }
        for name, want in expect.items():
            got = _decode(row["cutouts"][name])
            assert got.shape == (w["h"], w["w"], 3), name
            assert np.array_equal(got, np.flipud(want)), f"{row['label']} / {name}"
        # ... and the counts the page prints are the same windows' counts.
        assert row["steps"]["opened"] == dsv.diff_counts(cfar[win], opened[win])
        assert row["steps"]["closed"] == dsv.diff_counts(opened[win], closed[win])
        assert row["steps"]["cfar"]["kept"] == int(np.count_nonzero(cfar[win]))


def test_eliminated_cfar_cells_is_what_the_chain_threw_away(dev_and_stages):
    """Recomputed independently of `dev_stage_view`, from the stage arrays."""
    dev, stages = dev_and_stages
    cfar = np.asarray(stages.cfar_mask) > 0
    labeled = np.asarray(stages.labeled)
    n = int(labeled.max())
    labels = list(range(1, n + 1))
    areas = ndi.sum_labels(np.ones(labeled.shape, dtype=float), labeled, labels) if n else []
    keep = [lab for lab, a in zip(labels, areas, strict=True) if int(round(float(a))) >= 1]
    in_plot = np.isin(labeled, keep) if keep else np.zeros(labeled.shape, dtype=bool)

    assert dev["eliminated_cfar_cells"] == int(np.count_nonzero(cfar & ~in_plot))
    # Every flagged cell is either in a plot's component or was eliminated: nothing is lost
    # between the two numbers the panel prints.
    assert (
        dev["eliminated_cfar_cells"] + int(np.count_nonzero(cfar & in_plot))
        == dev["cells"]["cfar"]
    )


def test_the_full_frame_images_are_still_in_the_payload(dev_and_stages):
    """They moved into a collapsed block on the page (owner decision), not out of the data."""
    dev, _ = dev_and_stages
    assert set(dev["images"]) == {"power_db", "cfar_mask", "opened", "closed"}
