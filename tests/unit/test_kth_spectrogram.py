"""T-6-12: KTH spectrogram pipeline, time-Doppler image chain and features.

Synthetic-input tests run anywhere (no dataset). Real-data tests skip unless
the local KTH cache exists, and read only recording 0 (D1, a dev recording).
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from airews.dsp.cadence import envelope_cadence
from airews.dsp.spectrogram import (
    SpectrogramConfig,
    array_to_synthetic_sample,
    compute_spectrogram,
    doppler_axis_hz,
    hz_to_velocity_mps,
    segment_to_sample,
    stft_complex,
)
from airews.imgproc.features import (
    FEATURE_NAMES,
    analyze_block,
    analyze_segment,
    extract_features,
    feature_vector,
)
from airews.imgproc.tdoppler import (
    TDOPPLER_STAGE_NAMES,
    TDopplerConfig,
    doppler_ca_cfar,
    otsu_threshold,
    process_spectrogram,
    stage_images,
)
from contracts import RawSegment, SpectrogramSample

PRF = 17_000.0
CFG = SpectrogramConfig()
BIN = PRF / CFG.nperseg  # 265.625 Hz


def noise_block(rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    z = rng.standard_normal((5, 256)) + 1j * rng.standard_normal((5, 256))
    return scale * z / math.sqrt(2)


def tone_block(
    rng: np.random.Generator, f_hz: float, *, amp: float = 30.0, noise: float = 1.0
) -> np.ndarray:
    n = np.arange(256)
    x = noise_block(rng, noise)
    x[2] += amp * np.exp(2j * np.pi * f_hz * n / PRF)
    return x


def make_segment(data: np.ndarray, raw_label: str = "D1") -> RawSegment:
    return RawSegment(
        data=data,
        range_m=60.0,
        t_s=1.0,
        edge_flag=False,
        raw_label=raw_label,
        recording_id=0,
        segment_idx=7,
        paper_split=1,
        dataset_version="kth-77ghz-v1.0",
    )


# --------------------------------------------------------------------------- #
# STFT and spectrogram
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [-20, -5, 0, 7, 25])
def test_pure_tone_lands_in_the_right_doppler_bin(k: int) -> None:
    f = k * BIN
    rng = np.random.default_rng(1)
    res = compute_spectrogram(tone_block(rng, f, amp=50.0, noise=0.01))
    peak_rows = np.argmax(res.power, axis=0)
    assert np.all(peak_rows == CFG.nperseg // 2 + k)
    assert np.allclose(res.doppler_hz[peak_rows], f)


def test_tone_sign_convention_positive_doppler_is_positive_axis() -> None:
    rng = np.random.default_rng(2)
    res = compute_spectrogram(tone_block(rng, +3000.0, amp=50.0, noise=0.01))
    centroid = float((res.power.sum(axis=1) * res.doppler_hz).sum() / res.power.sum())
    assert centroid > 2500.0


def test_velocity_axis_matches_lambda_over_two() -> None:
    lam = 299_792_458.0 / 77e9
    assert hz_to_velocity_mps(1000.0, 77e9) == pytest.approx(1000.0 * lam / 2.0)
    assert CFG.unambiguous_velocity_mps == pytest.approx(lam * PRF / 4.0)
    assert CFG.unambiguous_velocity_mps == pytest.approx(16.547, abs=1e-3)
    ax = doppler_axis_hz(64, PRF)
    assert ax[32] == 0.0 and ax[0] == pytest.approx(-PRF / 2) and ax[-1] < PRF / 2


def test_windowed_parseval_holds_per_frame() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(150) + 1j * rng.standard_normal(150)
    nperseg, hop = 64, 8
    spec = stft_complex(x, nperseg, hop, "hann")
    from scipy.signal import get_window

    w = get_window("hann", nperseg, fftbins=True)
    for f in range(spec.shape[1]):
        seg = x[f * hop : f * hop + nperseg] * w
        assert np.sum(np.abs(spec[:, f]) ** 2) == pytest.approx(nperseg * np.sum(np.abs(seg) ** 2))


def test_frame_count_and_shape_follow_the_config() -> None:
    res = compute_spectrogram(noise_block(np.random.default_rng(4)))
    assert res.power.shape == (64, CFG.n_time_bins) == (64, 11)
    cfg = SpectrogramConfig(nperseg=32, hop=4)
    assert compute_spectrogram(noise_block(np.random.default_rng(4)), cfg).power.shape == (32, 30)


def test_chirp_peak_track_and_bandwidth() -> None:
    # Linear chirp, 3 kHz over the 150-sample window.
    a0, a1 = CFG.azimuth_index_range
    n = np.arange(256)
    slope_hz_per_sample = 3000.0 / (a1 - a0)
    f0 = -1500.0
    phase = 2 * np.pi * (f0 * n / PRF + 0.5 * slope_hz_per_sample * n**2 / PRF)
    # instantaneous frequency f0 + slope*n, absolute index n
    data = noise_block(np.random.default_rng(5), 0.01)
    data[2] += 30.0 * np.exp(1j * phase)
    res = compute_spectrogram(data)
    centres = CFG.nperseg // 2 + CFG.hop * np.arange(res.power.shape[1]) + a0
    expected = f0 + slope_hz_per_sample * centres
    got = res.doppler_hz[np.argmax(res.power, axis=0)]
    assert np.max(np.abs(got - expected)) <= 1.5 * BIN
    # measured sweep of the peak track vs the known sweep over the frame centres
    assert (got.max() - got.min()) == pytest.approx(expected.max() - expected.min(), abs=1.5 * BIN)


def test_config_validation_and_nonfinite_input() -> None:
    with pytest.raises(ValueError):
        SpectrogramConfig(azimuth_index_range=(54, 300))
    with pytest.raises(ValueError):
        SpectrogramConfig(range_cells=(5,))
    with pytest.raises(ValueError):
        SpectrogramConfig(azimuth_index_range=(0, 30))  # shorter than nperseg
    with pytest.raises(ValueError):
        SpectrogramConfig(normalization="bogus")  # type: ignore[arg-type]
    bad = noise_block(np.random.default_rng(6))
    bad[2, 100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_spectrogram(bad)
    with pytest.raises(ValueError):
        compute_spectrogram(np.ones((5, 256)))  # real, not complex


def test_normalizations_are_distinct_and_recorded() -> None:
    d = noise_block(np.random.default_rng(7))
    med = compute_spectrogram(d, SpectrogramConfig(normalization="db_minus_median"))
    pk = compute_spectrogram(d, SpectrogramConfig(normalization="db_peak"))
    raw = compute_spectrogram(d, SpectrogramConfig(normalization="db"))
    assert np.median(med.normalized) == pytest.approx(0.0, abs=1e-9)
    assert np.max(pk.normalized) == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(raw.normalized, raw.db)


def test_multi_cell_combination_is_incoherent_power_sum() -> None:
    d = noise_block(np.random.default_rng(8))
    both = compute_spectrogram(d, SpectrogramConfig(range_cells=(1, 2)))
    one = compute_spectrogram(d, SpectrogramConfig(range_cells=(1,)))
    two = compute_spectrogram(d, SpectrogramConfig(range_cells=(2,)))
    assert np.allclose(both.power, one.power + two.power)


# --------------------------------------------------------------------------- #
# Contract: SpectrogramSample
# --------------------------------------------------------------------------- #


def test_segment_to_sample_records_every_field() -> None:
    seg = make_segment(tone_block(np.random.default_rng(9), 1000.0))
    sample, res = segment_to_sample(seg, CFG)
    assert isinstance(sample, SpectrogramSample)
    assert sample.source == "real_kth" and sample.recording_id == 0
    assert sample.project_class == "drone" and sample.raw_label == "D1"
    assert sample.range_cells == (2,)
    assert sample.azimuth_index_range == (54, 204)
    assert (sample.stft_window, sample.stft_nperseg, sample.stft_hop) == ("hann", 64, 8)
    assert sample.normalization and "median" in sample.normalization
    assert sample.radar_params["prf_hz"] == 17_000.0
    assert sample.radar_params["bandwidth_hz"] == 160.0e6
    assert sample.radar_params["unambiguous_velocity_mps"] == pytest.approx(16.547, abs=1e-3)
    assert sample.array.shape == (64, 11) and np.array_equal(sample.array, res.normalized)


def test_array_path_never_reads_labels_and_synthetic_shares_the_code_path() -> None:
    assert "label" not in " ".join(inspect.signature(compute_spectrogram).parameters)
    data = tone_block(np.random.default_rng(10), -2000.0)
    a, _ = segment_to_sample(make_segment(data, "D3"), CFG)
    b, _ = segment_to_sample(make_segment(data, "seagull"), CFG)
    assert np.array_equal(a.array, b.array)  # label changes provenance, not pixels
    s, _ = array_to_synthetic_sample(
        data, scenario_id="sc-1", simulator_params={"rpm": 6000},
        raw_label="drone", project_class="drone", snr_db=20.0, config=CFG,
    )
    assert s.source == "synthetic" and np.array_equal(s.array, a.array)
    assert s.stft_nperseg == a.stft_nperseg and s.normalization == a.normalization


# --------------------------------------------------------------------------- #
# Image chain
# --------------------------------------------------------------------------- #


def test_otsu_separates_two_levels() -> None:
    img = np.concatenate([np.full(500, 2.0), np.full(500, 20.0)]).reshape(40, 25)
    t = otsu_threshold(img)
    assert 2.0 <= t <= 20.0
    assert otsu_threshold(np.full((4, 4), 3.0)) == 3.0


def test_cfar_is_blind_to_a_flat_floor_and_sees_a_line() -> None:
    rng = np.random.default_rng(11)
    p = rng.exponential(1.0, size=(64, 11))
    p[30:33, :] += 200.0  # a body line spanning every frame
    thr, mask = doppler_ca_cfar(p, pfa=1e-4, guard_doppler=3, train_doppler=6, time_half_width=1)
    assert mask[30:33].all()  # the persistent line is not suppressed by itself
    assert mask.sum() - mask[30:33].sum() <= 3


def test_noise_only_input_gives_no_component_after_morphology() -> None:
    rng = np.random.default_rng(12)
    n = 300
    cfar_hits = otsu_hits = 0
    false_cells = cells = 0
    for _ in range(n):
        st = process_spectrogram(compute_spectrogram(noise_block(rng)))
        cfar_hits += st.cfar.n_components > 0
        otsu_hits += st.otsu.n_components > 0
        false_cells += int(st.cfar.mask.sum())
        cells += st.cfar.mask.size
    # measured (E-tdoppler-v1, 2000 runs): CFAR 4/2000, Otsu 100/2000 runs with a component
    assert cfar_hits / n <= 0.02
    assert otsu_hits / n <= 0.08
    # empirical raw-mask Pfa is about 9e-4 at nominal 1e-4 (documented deviation)
    assert 1e-4 < false_cells / cells < 3e-3


def test_tone_produces_one_component_at_the_tone_doppler() -> None:
    f = 12 * BIN
    st = process_spectrogram(
        compute_spectrogram(tone_block(np.random.default_rng(13), f, amp=30.0, noise=1.0))
    )
    for branch in (st.otsu, st.cfar):
        assert branch.n_components == 1
        comp = branch.components[0]
        assert abs(comp.centroid_doppler_hz - f) <= BIN
        # opening then closing keeps the line, and the labelled area equals the closed mask
        assert int((branch.labels > 0).sum()) == comp.area_cells == int(branch.closed.sum())


def test_closing_does_not_erode_a_line_that_spans_the_whole_segment() -> None:
    # Regression: scipy.ndimage.binary_closing (border_value=0) removed the
    # first and last time frame of a full-width body line.
    f = 4 * BIN
    st = process_spectrogram(
        compute_spectrogram(tone_block(np.random.default_rng(22), f, amp=30.0, noise=1.0))
    )
    row = CFG.nperseg // 2 + 4
    for branch in (st.otsu, st.cfar):
        assert branch.mask[row].all() and branch.closed[row].all()


def test_opening_removes_a_speckle_pixel_and_closing_joins_a_gap() -> None:
    # Build a spectrogram-like power image through the public chain on a crafted input:
    # a tone plus a single isolated hot cell far away.
    from airews.dsp.spectrogram import SpectrogramResult

    cfg = CFG
    rng = np.random.default_rng(14)
    base = compute_spectrogram(tone_block(rng, 0.0, amp=30.0, noise=1.0))
    power = base.power.copy()
    power[50, 5] = power.max()  # isolated speckle
    power[32, 5] *= 1e-3  # a gap in the line
    res = SpectrogramResult(
        power=power, db=10 * np.log10(power), normalized=10 * np.log10(power),
        doppler_hz=base.doppler_hz, velocity_mps=base.velocity_mps, time_s=base.time_s, config=cfg,
    )
    st = process_spectrogram(res)
    assert st.cfar.mask[50, 5] or st.otsu.mask[50, 5]
    assert not st.otsu.opened[50, 5] and not st.cfar.opened[50, 5]
    assert st.cfar.closed[32].sum() >= st.cfar.opened[32].sum()
    assert st.otsu.closed[32, 5] or st.cfar.closed[32, 5]


def test_stage_images_cover_every_named_stage_with_matching_shapes() -> None:
    st = process_spectrogram(compute_spectrogram(tone_block(np.random.default_rng(15), 0.0)))
    imgs = stage_images(st)
    assert tuple(imgs) == TDOPPLER_STAGE_NAMES
    assert all(a.shape == st.power.shape for a in imgs.values())
    assert imgs["otsu_labels"].dtype == np.int32 and imgs["cfar_closed"].dtype == bool


# --------------------------------------------------------------------------- #
# Cadence and features
# --------------------------------------------------------------------------- #


def test_cadence_recovers_a_known_envelope_modulation() -> None:
    rng = np.random.default_rng(16)
    n = np.arange(150)
    f_mod = 4000.0
    carrier = np.exp(2j * np.pi * 1500.0 * n / PRF)
    x = (1.0 + 0.8 * np.cos(2 * np.pi * f_mod * n / PRF)) * carrier
    x = x + 0.02 * (rng.standard_normal(150) + 1j * rng.standard_normal(150))
    res = envelope_cadence(x, PRF)
    # envelope POWER of (1 + a cos) has its fundamental at f_mod
    assert abs(res.cadence_hz - f_mod) <= 130.0
    assert res.cadence_strength > 20.0


def test_cadence_is_flat_on_noise_and_zero_on_silence() -> None:
    rng = np.random.default_rng(17)
    strengths = [
        envelope_cadence(noise_block(rng)[2, 54:204], PRF).cadence_strength for _ in range(100)
    ]
    assert 3.0 < float(np.median(strengths)) < 10.0  # measured median 6.4
    z = envelope_cadence(np.zeros(150, dtype=complex), PRF)
    assert z.cadence_hz == 0.0 and z.cadence_strength == 0.0


def test_features_have_the_documented_names_and_are_finite_on_degenerate_input() -> None:
    for data in (np.zeros((5, 256), dtype=complex), noise_block(np.random.default_rng(18))):
        a = analyze_block(data)
        assert tuple(a.features) == FEATURE_NAMES
        assert all(math.isfinite(v) for v in a.features.values())
        assert feature_vector(a.features).shape == (len(FEATURE_NAMES),)
    assert {"cadence_hz", "cadence_strength"} <= set(FEATURE_NAMES)


def test_tone_features_look_like_a_single_line() -> None:
    a = analyze_block(tone_block(np.random.default_rng(19), 5 * BIN, amp=30.0))
    f = a.features
    assert f["spectral_entropy"] < 0.5
    assert f["body_energy_ratio"] > 0.9
    assert f["n_components"] == 1.0
    assert abs(f["doppler_centroid_hz"] - 5 * BIN) < BIN
    assert f["sideband_extent_hz"] == 0.0


def test_sideband_extent_measures_a_second_line_away_from_the_body() -> None:
    rng = np.random.default_rng(20)
    n = np.arange(256)
    data = tone_block(rng, 0.0, amp=30.0, noise=1.0)
    data[2] += 9.0 * np.exp(2j * np.pi * 12 * BIN * n / PRF)  # -10 dB sideband line
    f = analyze_block(data).features
    assert abs(f["sideband_extent_hz"] - 12 * BIN) <= 2 * BIN
    assert f["body_energy_ratio"] < 0.99


def test_extract_features_is_deterministic() -> None:
    data = tone_block(np.random.default_rng(21), 1000.0)
    a = analyze_block(data).features
    res = compute_spectrogram(data)
    b = extract_features(process_spectrogram(res, TDopplerConfig()), res, data)
    assert a == b


# --------------------------------------------------------------------------- #
# Real data (skipped without the local cache). Recording 0 is a dev recording.
# --------------------------------------------------------------------------- #


def _real_cache() -> Path | None:
    try:
        from airews.data.kth import cache_dir_for, resolve_data_root

        cache = cache_dir_for(resolve_data_root())
    except Exception:
        return None
    return cache if (cache / "index.json").is_file() else None


needs_real_cache = pytest.mark.skipif(_real_cache() is None, reason="KTH cache not built")


@needs_real_cache
def test_real_dev_segment_runs_the_whole_chain_and_validates() -> None:
    from airews.data.kth import iter_segments

    cache = _real_cache()
    assert cache is not None
    seg = next(iter_segments(0, cache, include_edge=False, segment_indices=range(400, 405)))
    a = analyze_segment(seg)
    assert a.sample is not None and a.sample.recording_id == 0
    assert a.sample.array.shape == (64, 11)
    assert a.sample.stft_hop == 8 and a.sample.azimuth_index_range == (54, 204)
    assert all(math.isfinite(v) for v in a.features.values())
    assert a.features["peak_excess_db"] > 15.0  # measured median 39 dB on recording 0
    assert a.stages.cfar.n_components >= 1
    again = analyze_segment(seg)
    assert np.array_equal(again.sample.array, a.sample.array)  # type: ignore[union-attr]
