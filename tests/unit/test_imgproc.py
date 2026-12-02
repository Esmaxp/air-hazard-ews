"""Unit tests for the radar-frame image-processing chain (T-1-01).

SC7 note: the empirical-vs-nominal-Pfa checks here are a *qualitative
smoke test* on a single noise-only realization per
`docs/knowledge/signal-processing.md` ("a qualitative/smoke check is fine
this sprint"). The full statistical SC7 validation (binomial confidence
interval across many noise-only frames, at Gate G1 / E1) is deferred to
`eval-bench`, per ADR-005 Section 6.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.imgproc import (
    STAGE_NAMES,
    CFARConfig,
    ComponentConfig,
    ImageProcChainConfig,
    MorphologyConfig,
    apply_closing,
    apply_opening,
    ca_cfar,
    radar_frame_to_plots,
    radar_frame_to_plots_with_stages,
    to_linear_power,
)
from contracts import RadarFrame

# ---------- builders ----------


def make_frame(
    image: np.ndarray,
    *,
    scale: str = "linear_power",
    noise_floor: float = 1.0,
    scan_id: int = 0,
    t_s: float = 0.0,
    range_axis_m: np.ndarray | None = None,
    azimuth_axis_rad: np.ndarray | None = None,
) -> RadarFrame:
    n_r, n_a = image.shape
    if range_axis_m is None:
        range_axis_m = np.linspace(100.0, 100.0 + 10.0 * (n_r - 1), n_r)
    if azimuth_axis_rad is None:
        azimuth_axis_rad = np.linspace(-0.3, 0.3, n_a)
    return RadarFrame(
        scan_id=scan_id,
        t_s=t_s,
        image=image.astype(np.float32),
        scale=scale,
        range_axis_m=range_axis_m,
        azimuth_axis_rad=azimuth_axis_rad,
        range_cell_m=float(range_axis_m[1] - range_axis_m[0]),
        azimuth_cell_rad=float(azimuth_axis_rad[1] - azimuth_axis_rad[0]),
        noise_floor=noise_floor,
        radar_config_ref="radar/test",
    )


# ---------- to_linear_power ----------


def test_to_linear_power_db_and_linear():
    lin = to_linear_power(np.array([[1.0, -2.0]]), "linear_power")
    assert lin[0, 0] == 1.0
    assert lin[0, 1] == 0.0  # clipped, negative power is non-physical

    db = to_linear_power(np.array([[0.0, 10.0]]), "db")
    assert np.allclose(db, [[1.0, 10.0]])

    with pytest.raises(ValueError):
        to_linear_power(np.zeros((2, 2)), "bogus")


# ---------- CA-CFAR ----------


def test_ca_cfar_smallest_valid_window_runs():
    """train_*_cells == 1 is the smallest window `CFARConfig` allows; it
    must still produce one training cell on each side and run cleanly."""
    power = np.ones((10, 10))
    cfg = CFARConfig(train_range_cells=1, train_azimuth_cells=1, guard_range_cells=0,
                      guard_azimuth_cells=0, pfa=0.1)
    threshold, mask = ca_cfar(power, cfg)
    assert threshold.shape == power.shape
    assert mask.shape == power.shape


def test_cfar_config_validates_parameters():
    with pytest.raises(ValueError):
        CFARConfig(train_range_cells=0)
    with pytest.raises(ValueError):
        CFARConfig(guard_range_cells=-1)
    with pytest.raises(ValueError):
        CFARConfig(pfa=0.0)
    with pytest.raises(ValueError):
        CFARConfig(pfa=1.0)


def test_ca_cfar_constant_background_has_no_false_detections():
    """A perfectly constant background (no randomness) must sit strictly
    below the adaptive threshold everywhere: alpha > 1 whenever pfa < 1,
    so threshold = alpha * noise_floor > noise_floor = power."""
    power = np.full((30, 40), 3.0)
    cfg = CFARConfig(pfa=1e-3)
    threshold, mask = ca_cfar(power, cfg)
    assert not mask.any()
    assert np.all(threshold > power)


def test_ca_cfar_detects_a_strong_spike_above_flat_background():
    power = np.full((30, 40), 1.0)
    power[15, 20] = 1000.0
    cfg = CFARConfig(train_range_cells=6, train_azimuth_cells=6, guard_range_cells=1,
                      guard_azimuth_cells=1, pfa=1e-3)
    _, mask = ca_cfar(power, cfg)
    assert mask[15, 20]
    assert mask.sum() < 5  # a single spike should not trigger a wide mask


def test_ca_cfar_noise_only_empirical_pfa_qualitative_smoke():
    """SC7 qualitative smoke check: on exponential (square-law) noise-only
    power, matching the CA-CFAR statistical assumption, the empirical Pfa
    of the *raw* CFAR mask (before morphology) should be in the right
    ballpark of the nominal Pfa. Deterministic given the fixed seed (SC1).
    """
    rng = np.random.default_rng(0)
    noise_floor = 2.0
    power = rng.exponential(scale=noise_floor, size=(80, 100))
    cfg = CFARConfig(train_range_cells=8, train_azimuth_cells=8, guard_range_cells=2,
                      guard_azimuth_cells=2, pfa=0.05)
    _, mask = ca_cfar(power, cfg)
    empirical_pfa = mask.mean()
    assert 0.3 * cfg.pfa <= empirical_pfa <= 3.0 * cfg.pfa


# ---------- morphology ----------


def test_opening_removes_isolated_speckle():
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 5] = True  # a single isolated cell, away from any border
    opened = apply_opening(mask)
    assert not opened.any()


def test_opening_keeps_a_compact_blob():
    mask = np.zeros((10, 10), dtype=bool)
    mask[4:7, 4:7] = True  # 3x3 solid blob
    opened = apply_opening(mask)
    assert opened.any()
    assert opened[5, 5]  # the centre survives erosion+dilation


def test_closing_joins_a_split_target():
    mask = np.zeros((12, 12), dtype=bool)
    mask[5, 5] = True
    mask[5, 7] = True  # one-cell gap at (5, 6)
    assert not mask[5, 6]
    closed = apply_closing(mask)
    assert closed[5, 6]  # the gap is bridged


def test_morphology_config_validates_iterations():
    with pytest.raises(ValueError):
        MorphologyConfig(opening_iterations=-1)
    with pytest.raises(ValueError):
        MorphologyConfig(closing_iterations=-1)


# ---------- component config ----------


def test_component_config_validates_min_area():
    with pytest.raises(ValueError):
        ComponentConfig(min_area_cells=0)


# ---------- full chain ----------


def test_single_target_yields_exactly_one_plot_near_true_location():
    n_r, n_a = 40, 50
    image = np.full((n_r, n_a), 1.0, dtype=np.float32)
    r0, a0 = 20, 25
    image[r0 - 1 : r0 + 2, a0 - 1 : a0 + 2] = 500.0  # compact strong blob, survives opening
    frame = make_frame(image, noise_floor=1.0)

    plots = radar_frame_to_plots(frame)

    assert len(plots) == 1
    (plot,) = plots
    assert plot.source == "frame_chain"
    assert plot.scan_id == frame.scan_id
    assert plot.t_s == frame.t_s
    assert plot.class_likelihood is None  # class-agnostic chain
    assert plot.elevation_rad is None
    assert plot.range_rate_mps is None
    assert plot.snr_db > 10.0

    expected_range = float(np.interp(r0, np.arange(n_r), frame.range_axis_m))
    expected_az = float(np.interp(a0, np.arange(n_a), frame.azimuth_axis_rad))
    assert abs(plot.range_m - expected_range) < 2 * frame.range_cell_m
    assert abs(plot.azimuth_rad - expected_az) < 2 * frame.azimuth_cell_rad

    assert plot.blob_area_cells is not None and 1 <= plot.blob_area_cells <= 9
    assert plot.blob_extent_cells is not None
    assert all(1 <= e <= 3 for e in plot.blob_extent_cells)


def test_noise_only_frame_full_chain_produces_few_or_no_plots():
    """After morphology + area filtering, a noise-only frame at a realistic
    low Pfa should yield very few surviving plots (most raw CFAR hits are
    isolated single cells removed by opening). Qualitative SC7 smoke check,
    see module docstring."""
    rng = np.random.default_rng(1)
    noise_floor = 2.0
    image = rng.exponential(scale=noise_floor, size=(60, 70)).astype(np.float32)
    frame = make_frame(image, noise_floor=noise_floor)
    config = ImageProcChainConfig(cfar=CFARConfig(pfa=1e-4))

    plots, stages = radar_frame_to_plots_with_stages(frame, config)

    assert stages.closed_mask.sum() <= stages.cfar_mask.sum()
    assert len(plots) <= 5


def test_stage_callback_and_stages_container_agree():
    image = np.full((20, 25), 1.0, dtype=np.float32)
    image[10, 12] = 300.0
    image[10, 13] = 300.0
    frame = make_frame(image)

    seen: list[str] = []

    def on_stage(name: str, arr: np.ndarray) -> None:
        seen.append(name)
        assert arr.shape == image.shape

    plots, stages = radar_frame_to_plots_with_stages(frame, on_stage=on_stage)

    assert seen == list(STAGE_NAMES)
    assert stages.linear_power.shape == image.shape
    assert stages.cfar_mask.dtype == bool
    assert stages.closed_mask.dtype == bool
    assert stages.labeled.shape == image.shape
    assert stages.num_components == len(plots)


def test_plot_id_start_offsets_ids_for_multi_scan_stitching():
    image = np.full((20, 25), 1.0, dtype=np.float32)
    image[9:12, 11:14] = 400.0  # 3x3 compact blob, survives default opening
    frame = make_frame(image)

    plots_a = radar_frame_to_plots(frame, plot_id_start=0)
    plots_b = radar_frame_to_plots(frame, plot_id_start=100)

    assert len(plots_a) == len(plots_b) == 1
    assert plots_a[0].plot_id == 0
    assert plots_b[0].plot_id == 100


def test_chain_is_deterministic_rerun_from_same_frame():
    rng = np.random.default_rng(42)
    image = rng.exponential(scale=1.0, size=(30, 40)).astype(np.float32)
    frame = make_frame(image)

    plots_1 = radar_frame_to_plots(frame)
    plots_2 = radar_frame_to_plots(frame)
    assert plots_1 == plots_2


def test_clutter_map_shape_mismatch_raises():
    image = np.ones((10, 10), dtype=np.float32)
    frame = make_frame(image)
    bad_config = ImageProcChainConfig(clutter_map=np.zeros((5, 5)))
    with pytest.raises(ValueError):
        radar_frame_to_plots(frame, bad_config)


def test_clutter_map_subtraction_removes_static_clutter_patch():
    """A static clutter return (e.g. a fixed ground echo), confined so it
    does not contaminate its own CFAR training ring, trips CFAR on its own
    but disappears once the known clutter map is subtracted first."""
    n_r, n_a = 40, 50
    r0, a0 = 20, 25
    image = np.full((n_r, n_a), 1.0, dtype=np.float32)
    image[r0 - 1 : r0 + 2, a0 - 1 : a0 + 2] = 50.0  # confined 3x3 clutter patch
    frame = make_frame(image, noise_floor=1.0)

    plots_no_sub = radar_frame_to_plots(frame)
    assert len(plots_no_sub) > 0  # clutter trips CFAR without subtraction

    clutter_map = np.zeros((n_r, n_a))
    clutter_map[r0 - 1 : r0 + 2, a0 - 1 : a0 + 2] = 49.0
    config = ImageProcChainConfig(clutter_map=clutter_map)
    plots_sub = radar_frame_to_plots(frame, config)
    assert len(plots_sub) == 0
