"""Cadence (periodicity) of the slow-time envelope: the blade-flash feature.

Physical motivation [S3]: a rotor produces periodic "flashes" when a blade is
near broadside; their rate is (number of blades) x (rotation rate), hundreds of
Hz to a few kHz for small multirotors. A flapping bird modulates at a few Hz to
tens of Hz, which is far below the lowest frequency one 8.8 ms segment can
resolve. So a narrow spectral line in the *envelope modulation spectrum* of the
slow-time signal at high frequency is the physically motivated drone cue, and
a flat or low-frequency-only modulation spectrum is the bird-like outcome.

Method [A] (every constant below is an `[A]` default, not tuned on test):
1. Envelope power `e[n] = |x[n]|^2` of the (complex) slow-time samples.
2. Remove the antenna-scan envelope: divide by a cubic polynomial fit of
   `e` (floored at `floor_fraction * mean(e)` so a negative fit cannot blow
   the ratio up). The relative modulation is `m = e / fit - 1`; it is
   amplitude-invariant, so it does not depend on range or gain.
3. Hann-windowed, zero-padded FFT of `m - mean(m)`; power spectrum `P(f)`.
4. Cadence band `[f_lo, PRF/2]` with `f_lo = 1000 Hz` [A]: below it the
   spectrum is dominated by speckle and scan-detrending residue (seen on the
   dev recordings, handoff T-6-12), not by a periodic source.
5. `cadence_hz` = frequency of the maximum of `P` in the band, refined only by
   the zero-padding grid (the true resolution is PRF / N, i.e. 113 Hz for the
   150-sample default window; the number is a location, not a precise rate).
   `cadence_strength` = `P_peak / median(P in band)`: the peak-to-median ratio.
   Measured on 500 complex-Gaussian noise segments
   (`experiments/E-tdoppler-v1/noise_pfa.json`): median 6.4, p10 4.4, p90 9.5.
   So values near 6-9 mean "no line"; only values well above that indicate a
   narrow periodic line.

Limits, stated plainly: 150 samples hold at most 1 flash period for flash
rates below 113 Hz, so slow wingbeats are not measurable here; and the
envelope spectrum of aliased rotor Doppler is itself folded (see
`dsp.spectrogram`). The feature measures "is there a fast periodic
modulation", not the rotor speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CadenceResult:
    """Cadence measurements plus the spectrum they came from (for display)."""

    cadence_hz: float
    cadence_strength: float
    modulation_depth: float
    hf_fraction: float
    freq_hz: np.ndarray
    spectrum: np.ndarray
    modulation: np.ndarray


def envelope_cadence(
    x: np.ndarray,
    prf_hz: float,
    *,
    f_lo_hz: float = 1000.0,
    poly_order: int = 3,
    floor_fraction: float = 0.1,
    nfft: int = 512,
) -> CadenceResult:
    """Cadence features of a complex slow-time signal `x` sampled at `prf_hz`."""
    x = np.asarray(x)
    if x.ndim != 1 or len(x) < 16:
        raise ValueError("x must be a 1-D signal with at least 16 samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or Inf")
    if not 0.0 < f_lo_hz < prf_hz / 2.0:
        raise ValueError("f_lo_hz must lie in (0, PRF/2)")
    env = np.abs(x) ** 2
    mean_env = float(np.mean(env))
    n = np.arange(len(env))
    if mean_env <= 0.0:
        modulation = np.zeros_like(env)
    else:
        fit = np.polyval(np.polyfit(n, env, poly_order), n)
        fit = np.maximum(fit, floor_fraction * mean_env)
        modulation = env / fit - 1.0
    depth = float(np.std(modulation))
    centred = (modulation - modulation.mean()) * np.hanning(len(modulation))
    spec = np.abs(np.fft.rfft(centred, max(nfft, len(x)))) ** 2
    freq = np.fft.rfftfreq(max(nfft, len(x)), 1.0 / prf_hz)
    band = freq >= f_lo_hz
    total = float(spec[1:].sum())
    if total <= 0.0 or not band.any():
        return CadenceResult(0.0, 0.0, depth, 0.0, freq, spec, modulation)
    band_spec = spec[band]
    k = int(np.argmax(band_spec))
    med = float(np.median(band_spec))
    strength = float(band_spec[k] / med) if med > 0.0 else 0.0
    return CadenceResult(
        cadence_hz=float(freq[band][k]),
        cadence_strength=strength,
        modulation_depth=depth,
        hf_fraction=float(band_spec.sum() / total),
        freq_hz=freq,
        spectrum=spec,
        modulation=modulation,
    )
