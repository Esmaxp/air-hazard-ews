"""Image processing on time-Doppler spectrograms (Step 1K, task T-6-12).

Chain: `SpectrogramResult` -> excess-dB image -> two thresholding branches
(global **Otsu** and a **2-D CFAR** in the time-Doppler plane) -> binary
opening -> binary closing -> connected-component labelling -> component table.
Every intermediate image is kept in `TDopplerStages` (course requirement,
mirrors `video/stages.py` and `imgproc/stages.py`; T-6-15 displays them).

SCOPE NOTE (CLAUDE.md "Do NOT"): this is image processing on a *spectrogram*,
used to isolate the body line and micro-Doppler sidebands of one
target-centred KTH segment. It is **not** CFAR plot extraction: KTH segments
have 5 range cells and no scene, so nothing here produces a `Plot`. Scene CFAR
runs only on synthetic `RadarFrame`s (`imgproc.chain`). It also never sees
video (ADR-003 Section 4).

Assumptions:
- [A] All thresholds are on `excess_db = 10log10(power) - median(10log10(power))`
  of the image, whatever `SpectrogramConfig.normalization` is. Reason: the
  median cell is a robust noise-floor estimate while the signal occupies less
  than half of the image, so `excess_db` is "dB above the typical cell".
- [A] Otsu runs on `excess_db` (256-bin histogram) and is floored at
  `otsu_min_db = 8 dB`: Otsu has no null hypothesis and would split a
  noise-only image anyway. 8 dB is about the 99th percentile of one
  exponential noise cell above the median (6.6 x the mean = 8.2 dB over the
  median, ln 100 / ln 2 = 6.64), so noise alone rarely crosses it.
- [A] CFAR is cell-averaging on **linear power** (exponential noise per cell),
  reference cells along the Doppler axis only on both sides of a guard band
  (`guard_doppler = 3` rows covers the Hann main lobe, `train_doppler = 6`
  rows each side), averaged over `+-time_half_width = 1` frames; nominal
  `pfa = 1e-4`. Time-axis neighbours are NOT guard cells: the persistent body
  line would then poison its own reference estimate and suppress itself.
  Consequence: Hann-windowed, 87.5 % overlapped STFT cells are correlated, so
  the empirical Pfa is higher than nominal. Measured on 2000 noise-only
  segments (`experiments/E-tdoppler-v1/noise_pfa.json`): nominal 1e-4 gives
  empirical 9.3e-4 (about 9x); nominal 1e-3 gives 4.1e-3. The default 1e-4 was
  picked so the empirical rate is about 1e-3; the nominal value is NOT
  achieved and nothing here claims SC7 (that is the radar-frame CFAR).
- [A] The Doppler axis wraps (`mode="wrap"`): slow-time sampling at the PRF
  makes Doppler periodic, so the reference window of a cell at +8.5 kHz
  continues at -8.5 kHz. The time axis uses `mode="nearest"`.
- [A] Morphology defaults of `imgproc.morphology` (opening 4-connected, closing
  8-connected, 1 iteration each); components 8-connected, `min_area_cells = 3`.
  The mask is padded before morphology (Doppler wraps, time replicates) and
  cropped after: `scipy.ndimage.binary_closing` uses `border_value=0`, which
  erodes the first and last time frame of a body line that spans the whole
  segment (found by a failing test, T-6-12; `imgproc.morphology` itself is
  unchanged and still has that behaviour for radar frames).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import ndimage as ndi

from airews.dsp.spectrogram import SpectrogramResult
from airews.imgproc.config import MorphologyConfig
from airews.imgproc.morphology import apply_closing, apply_opening

_POWER_FLOOR = 1e-30
_EIGHT_CONN = ndi.generate_binary_structure(2, 2)

#: Display order of the stage images returned by `stage_images`.
TDOPPLER_STAGE_NAMES: tuple[str, ...] = (
    "power",
    "excess_db",
    "otsu_mask",
    "otsu_opened",
    "otsu_closed",
    "otsu_labels",
    "cfar_threshold_db",
    "cfar_mask",
    "cfar_opened",
    "cfar_closed",
    "cfar_labels",
)


@dataclass(frozen=True)
class TDopplerConfig:
    """Parameters of the time-Doppler image chain (all `[A]`, see module docstring)."""

    otsu_min_db: float = 8.0
    otsu_bins: int = 256
    cfar_pfa: float = 1e-4
    cfar_guard_doppler: int = 3
    cfar_train_doppler: int = 6
    cfar_time_half_width: int = 1
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    min_area_cells: int = 3
    primary: Literal["otsu", "cfar"] = "cfar"

    def __post_init__(self) -> None:
        if not 0.0 < self.cfar_pfa < 1.0:
            raise ValueError("cfar_pfa must lie in (0, 1)")
        if self.cfar_guard_doppler < 0 or self.cfar_train_doppler < 1:
            raise ValueError("need cfar_guard_doppler >= 0 and cfar_train_doppler >= 1")
        if self.cfar_time_half_width < 0 or self.min_area_cells < 1 or self.otsu_bins < 2:
            raise ValueError("invalid time half width, min_area_cells or otsu_bins")
        if self.primary not in ("otsu", "cfar"):
            raise ValueError("primary must be 'otsu' or 'cfar'")


@dataclass(frozen=True)
class Component:
    """One connected component of a spectrogram mask (indices are (doppler, time))."""

    label: int
    area_cells: int
    doppler_slice: tuple[int, int]  # [start, stop)
    time_slice: tuple[int, int]
    centroid_doppler_hz: float
    centroid_time_s: float
    peak_excess_db: float


@dataclass(frozen=True)
class BranchStages:
    """Stages of one thresholding branch. All images are `(doppler, time)`."""

    method: str
    threshold: np.ndarray  # per-cell threshold in excess dB (constant for Otsu)
    mask: np.ndarray  # bool, raw threshold decision
    opened: np.ndarray  # bool
    closed: np.ndarray  # bool
    labels: np.ndarray  # int32, 0 = background, components below min area removed
    components: tuple[Component, ...]

    @property
    def n_components(self) -> int:
        return len(self.components)


@dataclass(frozen=True)
class TDopplerStages:
    """Every intermediate image of the chain, plus the axes to draw them.

    `primary` names the branch (`"otsu"` or `"cfar"`) that
    `imgproc.features` reads; both branches are always computed so the UI can
    show them side by side.
    """

    power: np.ndarray  # linear power, input of the CFAR
    excess_db: np.ndarray  # 10log10(power) minus its median
    otsu: BranchStages
    cfar: BranchStages
    otsu_threshold_db: float
    doppler_hz: np.ndarray
    time_s: np.ndarray
    primary: str

    @property
    def selected(self) -> BranchStages:
        return self.otsu if self.primary == "otsu" else self.cfar


def excess_db_image(power: np.ndarray) -> np.ndarray:
    """dB above the median cell: `10log10(power) - median(10log10(power))`."""
    db = 10.0 * np.log10(np.maximum(power, _POWER_FLOOR))
    return db - float(np.median(db))


def otsu_threshold(image: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of a float image (maximises between-class variance).

    Returns the histogram bin edge that separates the two classes. A constant
    image has no valid split and returns its own value.
    """
    img = np.asarray(image, dtype=np.float64).ravel()
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(img, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64) / hist.sum()
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m = np.cumsum(p * centres)
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1.0
    k = int(np.argmax(between))
    return float(edges[k + 1])


def doppler_ca_cfar(
    power: np.ndarray,
    *,
    pfa: float,
    guard_doppler: int,
    train_doppler: int,
    time_half_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell-averaging CFAR over a `(doppler, time)` linear-power image.

    Reference cells of cell `(d, t)`: Doppler rows `d +- (guard+1 .. guard+train)`
    in the time columns `t +- time_half_width`; the guard band spans the same
    columns. `alpha = N (Pfa^(-1/N) - 1)` with `N` the reference-cell count
    (same derivation as `imgproc.cfar.ca_cfar`, which cannot be used here
    because its config forces reference columns on the time axis; see the
    module docstring). Returns `(threshold, mask)`.
    """
    if power.ndim != 2:
        raise ValueError("doppler_ca_cfar expects a 2-D (doppler, time) array")
    n_d = 2 * (guard_doppler + train_doppler) + 1
    inner_d = 2 * guard_doppler + 1
    n_t = 2 * time_half_width + 1
    n_train = (n_d - inner_d) * n_t
    if n_d > power.shape[0]:
        raise ValueError(
            f"CFAR window of {n_d} Doppler rows exceeds the {power.shape[0]}-row image"
        )
    p = power.astype(np.float64, copy=False)
    mode = ("wrap", "nearest")
    outer = ndi.uniform_filter(p, size=(n_d, n_t), mode=mode) * (n_d * n_t)
    inner = ndi.uniform_filter(p, size=(inner_d, n_t), mode=mode) * (inner_d * n_t)
    noise = (outer - inner) / n_train
    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    threshold = alpha * noise
    return threshold, p > threshold


def _components(
    labels: np.ndarray,
    excess: np.ndarray,
    doppler_hz: np.ndarray,
    time_s: np.ndarray,
    n: int,
) -> tuple[Component, ...]:
    if n == 0:
        return ()
    ids = list(range(1, n + 1))
    areas = ndi.sum_labels(np.ones_like(excess), labels, ids)
    peaks = ndi.maximum(excess, labels, ids)
    cents = ndi.center_of_mass(np.ones_like(excess), labels, ids)
    slices = ndi.find_objects(labels)
    out: list[Component] = []
    for i, lab in enumerate(ids):
        sl = slices[i]
        if sl is None:
            continue
        cd, ct = cents[i]
        out.append(
            Component(
                label=lab,
                area_cells=int(round(float(areas[i]))),
                doppler_slice=(int(sl[0].start), int(sl[0].stop)),
                time_slice=(int(sl[1].start), int(sl[1].stop)),
                centroid_doppler_hz=float(np.interp(cd, np.arange(len(doppler_hz)), doppler_hz)),
                centroid_time_s=float(np.interp(ct, np.arange(len(time_s)), time_s)),
                peak_excess_db=float(peaks[i]),
            )
        )
    return tuple(out)


def _branch(
    method: str,
    threshold: np.ndarray,
    mask: np.ndarray,
    excess: np.ndarray,
    doppler_hz: np.ndarray,
    time_s: np.ndarray,
    cfg: TDopplerConfig,
) -> BranchStages:
    m = cfg.morphology
    pad = 1 + max(m.opening_iterations, m.closing_iterations)
    # scipy's binary_closing erodes with border_value=0, which would eat the
    # first and last time frame of a body line that spans the whole segment.
    # Pad (Doppler wraps, time replicates), process, crop.
    padded = np.pad(np.asarray(mask, dtype=bool), ((pad, pad), (0, 0)), mode="wrap")
    padded = np.pad(padded, ((0, 0), (pad, pad)), mode="edge")
    opened_p = apply_opening(padded, m.opening_structure, m.opening_iterations)
    closed_p = apply_closing(opened_p, m.closing_structure, m.closing_iterations)
    interior = (slice(pad, -pad), slice(pad, -pad))
    opened = opened_p[interior]
    closed = closed_p[interior]
    raw_labels, n = ndi.label(closed, structure=_EIGHT_CONN)
    # Drop components below the minimum area (relabel sequentially).
    if n:
        areas = ndi.sum_labels(np.ones_like(raw_labels), raw_labels, range(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = np.asarray(areas) >= cfg.min_area_cells
        filtered = np.where(keep[raw_labels], raw_labels, 0)
        labels, n = ndi.label(filtered > 0, structure=_EIGHT_CONN)
    else:
        labels = raw_labels
    labels = labels.astype(np.int32)
    return BranchStages(
        method=method,
        threshold=threshold,
        mask=np.asarray(mask, dtype=bool),
        opened=opened,
        closed=closed,
        labels=labels,
        components=_components(labels, excess, doppler_hz, time_s, int(n)),
    )


def process_spectrogram(
    result: SpectrogramResult, config: TDopplerConfig | None = None
) -> TDopplerStages:
    """Run the full time-Doppler chain and keep every intermediate image."""
    cfg = config or TDopplerConfig()
    power = result.power
    excess = excess_db_image(power)

    t_otsu = max(otsu_threshold(excess, cfg.otsu_bins), cfg.otsu_min_db)
    otsu = _branch(
        "otsu",
        np.full_like(excess, t_otsu),
        excess > t_otsu,
        excess,
        result.doppler_hz,
        result.time_s,
        cfg,
    )

    thr_lin, cfar_mask = doppler_ca_cfar(
        power,
        pfa=cfg.cfar_pfa,
        guard_doppler=cfg.cfar_guard_doppler,
        train_doppler=cfg.cfar_train_doppler,
        time_half_width=cfg.cfar_time_half_width,
    )
    median_db = float(np.median(10.0 * np.log10(np.maximum(power, _POWER_FLOOR))))
    thr_db = 10.0 * np.log10(np.maximum(thr_lin, _POWER_FLOOR)) - median_db
    cfar = _branch(
        "cfar", thr_db, cfar_mask, excess, result.doppler_hz, result.time_s, cfg
    )
    return TDopplerStages(
        power=power,
        excess_db=excess,
        otsu=otsu,
        cfar=cfar,
        otsu_threshold_db=float(t_otsu),
        doppler_hz=result.doppler_hz,
        time_s=result.time_s,
        primary=cfg.primary,
    )


def stage_images(stages: TDopplerStages) -> dict[str, np.ndarray]:
    """All stage images by name, in `TDOPPLER_STAGE_NAMES` order (for the web demo)."""
    return {
        "power": stages.power,
        "excess_db": stages.excess_db,
        "otsu_mask": stages.otsu.mask,
        "otsu_opened": stages.otsu.opened,
        "otsu_closed": stages.otsu.closed,
        "otsu_labels": stages.otsu.labels,
        "cfar_threshold_db": stages.cfar.threshold,
        "cfar_mask": stages.cfar.mask,
        "cfar_opened": stages.cfar.opened,
        "cfar_closed": stages.cfar.closed,
        "cfar_labels": stages.cfar.labels,
    }
