"""STFT time-Doppler spectrograms for KTH segments and synthetic spectrograms.

One code path (CLAUDE.md, signal-processing pack): `compute_spectrogram` takes
a complex `(range cells, slow-time samples)` block and a `SpectrogramConfig`
and knows nothing about labels, datasets or where the block came from. The two
thin wrappers `segment_to_sample` (real KTH `RawSegment`) and
`array_to_synthetic_sample` (simulator output) only add provenance and build
the `contracts.SpectrogramSample`, so real and synthetic data cannot diverge in
preprocessing. The array computation never reads `raw_label`; the wrapper
copies it into the contract purely as provenance (the contract requires it).

Physical meaning of the Doppler axis, at 77 GHz and 17 kHz PRF
---------------------------------------------------------------
- wavelength  lambda = c / 77e9 = 3.894 mm.
- Slow time is sampled at the PRF, so the complex spectrum is unambiguous on
  [-PRF/2, +PRF/2) = [-8.5, +8.5) kHz.
- Doppler f_d = 2 v_r / lambda, so the unambiguous radial velocity interval is
  v_r in [-16.6, +16.6) m/s (span 33.1 m/s); f_d = 1 Hz <-> 1.947 mm/s.
- Full-segment frequency resolution is PRF / N = 17000 / 150 = 113 Hz
  (0.22 m/s) for the default 150-sample window and PRF / 256 = 66 Hz
  (0.13 m/s) for the whole segment. An STFT frame of `nperseg` samples has
  bin spacing PRF / nperseg: 266 Hz (0.52 m/s) at 64 samples.
- **Rotor-tip Doppler aliases.** The rotating-blade tip speed is
  v_tip = 2 pi R rpm / 60. [A] illustrative small-multirotor values (NOT
  measured here): R = 0.12 m, 6000 rpm give v_tip = 75 m/s, i.e. a peak
  micro-Doppler of 2 * 75 / 0.003894 = 38.5 kHz, which is 4.5x the 8.5 kHz
  Nyquist limit. Any blade-tip return faster than 16.6 m/s therefore wraps
  into the displayed band (a 38.5 kHz line folds to 38.5 - 2*17 = 4.5 kHz),
  the fast flash is not "cut off" but folded on top of slower returns, and its
  true velocity cannot be recovered from one PRF. The image shows the folded
  band; features computed from it are features of the folded signal. A
  hovering-drone body line (|v| << 16.6 m/s) and bird body motion (a few m/s)
  are not affected. Whether KTH blade flashes actually fold is a data
  question, answered in the T-6-12 handoff from the measured spectra.

Assumptions:
- [A] Azimuth window = indices 54..203 inclusive, i.e. `(54, 204)`
  half-open. Reason: it is the choice of the KTH paper (Karlsson et al.), the
  samples where the scanning beam illuminates the target; it is NOT a
  measurement of ours.
- [A] Range cell 2 (0-based) only: the target-centred cell (T-6-10 measured
  mean power peaking there, > 10 dB above the outer cells). Several cells are
  combined by summing their power spectrograms (incoherent), which keeps
  noise exponential-distributed for the CFAR in `imgproc.tdoppler`.
- [A] Hann window, `nperseg = 64`, `hop = 8`: 11 time frames x 64 Doppler
  bins from the 150-sample window, 266 Hz (0.52 m/s) bin spacing. Chosen by
  reasoning, NOT tuned or compared quantitatively on data (the handoff says
  so). Hann: low sidelobes so the strong body line does not leak across the
  whole Doppler axis.
- [A] No detrending or DC removal: stationary clutter and the body line are
  part of the signature. The zero-Doppler row is left in the image.
- [A] Normalization `db_minus_median`: 10 log10 of power, minus the median of
  the image in dB. The median is a robust noise-floor estimate while the
  target occupies < 50 % of the cells (checked on dev recordings, handoff).
  The result is "dB above the typical cell", comparable across segments with
  different absolute gain. Alternatives: `db_peak` (peak = 0 dB), `db` (none).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from contracts import RawSegment, SpectrogramSample
from contracts.signal import KTH_AZIMUTH_SAMPLES, KTH_RANGE_CELLS

#: Speed of light, m/s (exact).
C_MPS = 299_792_458.0

#: KTH radar parameters recorded into every real sample (CLAUDE.md "Real data").
KTH_RADAR_PARAMS: dict[str, Any] = {
    "carrier_hz": 77.0e9,
    "bandwidth_hz": 160.0e6,
    "range_resolution_m": 1.0,
    "prf_hz": 17_000.0,
    "scan_deg": 18.0,
    "scan_time_s": 0.070,
    "scan_rate_hz": 10.0,
    "beamwidth_deg": 1.0,
    "samples_per_segment": KTH_AZIMUTH_SAMPLES,
}

NormalizationName = Literal["db_minus_median", "db_peak", "db"]
_NORMALIZATIONS = ("db_minus_median", "db_peak", "db")
#: Floor on linear power before log, avoids -inf on exact zeros.
_POWER_FLOOR = 1e-30


@dataclass(frozen=True)
class SpectrogramConfig:
    """Every parameter that shapes a spectrogram. All of it is recorded."""

    range_cells: tuple[int, ...] = (2,)  # [A] target-centred cell
    azimuth_index_range: tuple[int, int] = (54, 204)  # [A] paper window, half-open
    window: str = "hann"  # [A]
    nperseg: int = 64  # [A]
    hop: int = 8  # [A]
    normalization: NormalizationName = "db_minus_median"  # [A]
    prf_hz: float = 17_000.0
    carrier_hz: float = 77.0e9

    def __post_init__(self) -> None:
        start, stop = self.azimuth_index_range
        if not 0 <= start < stop <= KTH_AZIMUTH_SAMPLES:
            raise ValueError(
                f"azimuth_index_range {self.azimuth_index_range} must satisfy "
                f"0 <= start < stop <= {KTH_AZIMUTH_SAMPLES}"
            )
        if not self.range_cells or any(
            not 0 <= c < KTH_RANGE_CELLS for c in self.range_cells
        ):
            raise ValueError(f"range_cells must be a non-empty subset of 0..{KTH_RANGE_CELLS - 1}")
        if self.nperseg < 2 or self.hop < 1 or self.hop > self.nperseg:
            raise ValueError("need nperseg >= 2 and 1 <= hop <= nperseg")
        if stop - start < self.nperseg:
            raise ValueError(
                f"azimuth window of {stop - start} samples is shorter than nperseg={self.nperseg}"
            )
        if self.normalization not in _NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {_NORMALIZATIONS}")
        if self.prf_hz <= 0 or self.carrier_hz <= 0:
            raise ValueError("prf_hz and carrier_hz must be positive")
        _window(self.window, self.nperseg)  # fail early on an unknown window name

    @property
    def n_time_bins(self) -> int:
        n = self.azimuth_index_range[1] - self.azimuth_index_range[0]
        return (n - self.nperseg) // self.hop + 1

    @property
    def wavelength_m(self) -> float:
        return C_MPS / self.carrier_hz

    @property
    def doppler_resolution_hz(self) -> float:
        """STFT bin spacing PRF / nperseg."""
        return self.prf_hz / self.nperseg

    @property
    def unambiguous_velocity_mps(self) -> float:
        """Half-width of the unambiguous radial velocity interval, lambda*PRF/4."""
        return self.wavelength_m * self.prf_hz / 4.0

    def normalization_string(self) -> str:
        """The exact text stored in `SpectrogramSample.normalization`."""
        return {
            "db_minus_median": "10log10(power) minus image median (dB above median cell)",
            "db_peak": "10log10(power) minus image peak (peak = 0 dB)",
            "db": "10log10(power), no offset",
        }[self.normalization]


@dataclass(frozen=True)
class SpectrogramResult:
    """Arrays of one spectrogram, before they are wrapped in the contract.

    - `power`: linear power (|STFT|^2 summed over `range_cells`), shape
      (doppler bins, time bins), Doppler ascending with 0 Hz at index
      `nperseg // 2`. This is what a CFAR must see (exponential noise).
    - `db`: `10 log10(power)`.
    - `normalized`: `db` after the configured normalization; this is the array
      stored in `SpectrogramSample.array`.
    - `doppler_hz`, `velocity_mps`, `time_s`: axes. `time_s` is the frame
      centre within the segment, relative to the first used azimuth sample.
    """

    power: np.ndarray
    db: np.ndarray
    normalized: np.ndarray
    doppler_hz: np.ndarray
    velocity_mps: np.ndarray
    time_s: np.ndarray
    config: SpectrogramConfig = field(repr=False)


def _window(name: str, n: int) -> np.ndarray:
    from scipy.signal import get_window

    return np.asarray(get_window(name, n, fftbins=True), dtype=np.float64)


def stft_complex(
    x: np.ndarray, nperseg: int, hop: int, window: str = "hann"
) -> np.ndarray:
    """Two-sided STFT of a 1-D complex signal.

    Returns `(nperseg, n_frames)` complex, frequency bins `fftshift`ed so that
    bin `nperseg // 2` is 0 Hz. No padding: frames are only the full windows.
    With the window `w`, a unit-amplitude complex tone on a bin centre gives a
    peak magnitude `sum(w)`.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("stft_complex expects a 1-D signal")
    if len(x) < nperseg:
        raise ValueError(f"signal of {len(x)} samples is shorter than nperseg={nperseg}")
    n_frames = (len(x) - nperseg) // hop + 1
    idx = np.arange(nperseg)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * _window(window, nperseg)[None, :]
    spec = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
    return spec.T


def doppler_axis_hz(nperseg: int, prf_hz: float) -> np.ndarray:
    """Doppler frequencies of the `fftshift`ed STFT bins (0 Hz at `nperseg // 2`)."""
    return (np.arange(nperseg) - nperseg // 2) * (prf_hz / nperseg)


def hz_to_velocity_mps(f_hz: np.ndarray | float, carrier_hz: float) -> np.ndarray | float:
    """Radial velocity for a Doppler shift: v = f * lambda / 2."""
    return np.asarray(f_hz) * (C_MPS / carrier_hz) / 2.0


def _normalize(db: np.ndarray, mode: str) -> np.ndarray:
    if mode == "db_minus_median":
        return db - float(np.median(db))
    if mode == "db_peak":
        return db - float(np.max(db))
    return db.copy()


def compute_spectrogram(
    data: np.ndarray, config: SpectrogramConfig | None = None
) -> SpectrogramResult:
    """Complex `(range cells, slow-time samples)` block -> time-Doppler arrays.

    `data` is the full KTH segment layout `(5, 256)` or any block with the
    same axes; `config.range_cells` and `config.azimuth_index_range` select the
    part used. Pure function of its arguments: no labels, no randomness.
    """
    cfg = config or SpectrogramConfig()
    data = np.asarray(data)
    if data.ndim != 2 or not np.iscomplexobj(data):
        raise ValueError("data must be a complex 2-D (range cells, samples) array")
    if not np.all(np.isfinite(data)):
        raise ValueError("data contains NaN or Inf; refusing to produce a spectrogram")
    if max(cfg.range_cells) >= data.shape[0] or cfg.azimuth_index_range[1] > data.shape[1]:
        raise ValueError(
            f"data shape {data.shape} does not contain range_cells={cfg.range_cells} "
            f"and azimuth_index_range={cfg.azimuth_index_range}"
        )
    a0, a1 = cfg.azimuth_index_range
    power = None
    for cell in cfg.range_cells:
        spec = stft_complex(data[cell, a0:a1], cfg.nperseg, cfg.hop, cfg.window)
        p = spec.real**2 + spec.imag**2
        power = p if power is None else power + p
    assert power is not None
    db = 10.0 * np.log10(np.maximum(power, _POWER_FLOOR))
    normalized = _normalize(db, cfg.normalization)
    doppler = doppler_axis_hz(cfg.nperseg, cfg.prf_hz)
    t0 = (cfg.nperseg / 2.0) / cfg.prf_hz
    time_s = t0 + np.arange(power.shape[1]) * cfg.hop / cfg.prf_hz
    return SpectrogramResult(
        power=power,
        db=db,
        normalized=normalized,
        doppler_hz=doppler,
        velocity_mps=hz_to_velocity_mps(doppler, cfg.carrier_hz),
        time_s=time_s,
        config=cfg,
    )


def _radar_params(cfg: SpectrogramConfig) -> dict[str, Any]:
    params = dict(KTH_RADAR_PARAMS)
    params["prf_hz"] = cfg.prf_hz
    params["carrier_hz"] = cfg.carrier_hz
    params["wavelength_m"] = cfg.wavelength_m
    params["doppler_resolution_hz"] = cfg.doppler_resolution_hz
    params["unambiguous_velocity_mps"] = cfg.unambiguous_velocity_mps
    return params


def segment_to_sample(
    segment: RawSegment, config: SpectrogramConfig | None = None
) -> tuple[SpectrogramSample, SpectrogramResult]:
    """KTH `RawSegment` -> (`SpectrogramSample`, full `SpectrogramResult`).

    The label fields are copied for provenance only (`label_for` is the
    ADR-002 map); nothing in the computation depends on them. Edge-flagged
    segments are processed like any other: excluding them from tuning or
    training is the caller's job (`iter_segments(include_edge=False)`).
    """
    from airews.data.kth import label_for

    cfg = config or SpectrogramConfig()
    result = compute_spectrogram(segment.data, cfg)
    lab = label_for(segment.raw_label)
    sample = SpectrogramSample(
        array=result.normalized,
        source="real_kth",
        project_class=lab.classifier_class,
        raw_label=segment.raw_label,
        mixed_species=segment.mixed_species,
        snr_db=None,  # [A] no ground-truth SNR for real recordings; see features.peak_db
        range_cells=tuple(cfg.range_cells),
        azimuth_index_range=tuple(cfg.azimuth_index_range),
        stft_window=cfg.window,
        stft_nperseg=cfg.nperseg,
        stft_hop=cfg.hop,
        normalization=cfg.normalization_string(),
        radar_params=_radar_params(cfg),
        recording_id=segment.recording_id,
    )
    return sample, result


def array_to_synthetic_sample(
    data: np.ndarray,
    *,
    scenario_id: str,
    simulator_params: dict[str, Any],
    raw_label: str,
    project_class: Literal["drone", "bird", "manned_aircraft"] | None,
    snr_db: float | None = None,
    config: SpectrogramConfig | None = None,
) -> tuple[SpectrogramSample, SpectrogramResult]:
    """Simulator complex block -> `SpectrogramSample`, through `compute_spectrogram`.

    The same function and the same `SpectrogramConfig` as the real path; only
    the provenance fields differ (`source="synthetic"`, `scenario_id`,
    `simulator_params`). Used by Step 2 (micro-Doppler simulator).
    """
    cfg = config or SpectrogramConfig()
    result = compute_spectrogram(data, cfg)
    sample = SpectrogramSample(
        array=result.normalized,
        source="synthetic",
        project_class=project_class,
        raw_label=raw_label,
        snr_db=snr_db,
        range_cells=tuple(cfg.range_cells),
        azimuth_index_range=tuple(cfg.azimuth_index_range),
        stft_window=cfg.window,
        stft_nperseg=cfg.nperseg,
        stft_hop=cfg.hop,
        normalization=cfg.normalization_string(),
        radar_params=_radar_params(cfg),
        simulator_params=simulator_params,
        scenario_id=scenario_id,
    )
    return sample, result
