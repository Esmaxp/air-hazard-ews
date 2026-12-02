"""airews.dsp: STFT time-Doppler spectrograms and slow-time cadence (Step 1K).

Owner: `signal-processing`. `spectrogram.compute_spectrogram` is the single
code path for real KTH segments and synthetic simulator output; the
`SpectrogramSample` it feeds records source range cells, azimuth index range,
window, hop and normalization. `cadence.envelope_cadence` measures the
blade-flash periodicity of the slow-time envelope.

The image-processing chain on the spectrograms lives in `airews.imgproc`
(`tdoppler`, `features`).
"""

from airews.dsp.cadence import CadenceResult, envelope_cadence
from airews.dsp.spectrogram import (
    KTH_RADAR_PARAMS,
    SpectrogramConfig,
    SpectrogramResult,
    array_to_synthetic_sample,
    compute_spectrogram,
    doppler_axis_hz,
    hz_to_velocity_mps,
    segment_to_sample,
    stft_complex,
)

__all__ = [
    "KTH_RADAR_PARAMS",
    "CadenceResult",
    "SpectrogramConfig",
    "SpectrogramResult",
    "array_to_synthetic_sample",
    "compute_spectrogram",
    "doppler_axis_hz",
    "envelope_cadence",
    "hz_to_velocity_mps",
    "segment_to_sample",
    "stft_complex",
]
