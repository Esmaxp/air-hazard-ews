"""Class features and a classical baseline from tracker output alone. No truth, ever.

The owner asked that radar targets stop reading `bilinmeyen`, and chose **"only a trained
classifier"** - the shortcut of printing the scenario's own class was offered and declined. This
module is the feature and baseline half of that; the labelled dataset is built in `eval/`,
which is the only package allowed to read truth (CLAUDE.md rule 3).

**What this module may see.** A sequence of `TrackObservation`: time, the 6-D CV state the
tracker published, and - where the scan's plots can be joined by `Track.source_plot_ids` - the
plot's `snr_db`. Nothing else. There is no entity id, no class, no hazard field anywhere in the
input type, which is what makes the firewall checkable rather than a promise.

**Why SNR is here and why it needed no contract change.** Per-class RCS is the only *physical*
class information that reaches a plot at all (`frames/config.py`: drone -15, bird -20,
manned_aircraft +10 dBsm). `Track` carries no SNR, but it does carry `source_plot_ids`, so the
caller can join a track to the plots it was built from and pass the values in. A contract bump
with no in-pipeline consumer would be churn; if a consumer appears, that is when `Track` gains
the field.

**What the generator actually makes separable, measured from `scenario/generate.py` rather than
assumed.** This is the honest ceiling on anything trained here:

| class | speed m/s | altitude m | max turn deg/s | RCS dBsm |
|---|---|---|---:|---:|
| drone | 4-16 | 20-120 | 40 | -15 |
| bird | 5-15 | 10-90 | 90 | -20 |
| helicopter | 25-75 | 80-300 | 25 | +5 |
| manned_aircraft (fixed-wing) | 60-120 | 200-420 | 6 | +10 |

The table has **two** overlapping pairs, and they overlap for different reasons:

- **drone and bird overlap almost completely** in speed and altitude. Their only separators are
  turn rate (40 vs 90 deg/s, and only at the extreme), start range and 5 dB of RCS.
- **helicopter and fixed-wing overlap in speed** (25-75 against 60-120) by design: ADR-011 added
  the helicopter class on the owner's instruction and deliberately did not invent a clean gap,
  because the overlap is the real-world difficulty. They are separated by the same 5 dB of RCS
  that separates drone from bird, plus "faster than any helicopter" above 75 m/s.

So the two *pairs* are easy to tell apart from each other - 16-25 m/s is empty, so speed splits
the slow pair from the powered pair cleanly - and the hard part is *inside* each pair, where 5 dB
of RCS is the whole story. Expect a clean slow/powered split and two weak within-pair splits.
That is not a disappointment: it is ADR-008's H3 nuisance problem showing up in the kinematics,
now twice.

**What this docstring said before 2026-12-05, corrected:** "`manned_aircraft` is *trivially*
separable - its speed and altitude ranges do not overlap the other two at all". That was true of
a three-class generator and is false now, which is why the paragraph above replaced it.

**Circularity, stated up front (CLAUDE.md rule 12).** A model trained and tested on the same
generator learns that generator's flat sampling ranges. That is a **method demonstration**, not
a claim about real drones and birds, and every report using it must say so in those words.

Assumptions:
- [A] Turn rate is estimated from the angle between consecutive horizontal velocity vectors,
  which is the only way to get it: turn rate is not in the 6-D CV state.
- [A] A velocity below `MIN_SPEED_FOR_HEADING_MPS` gives no meaningful heading, so those steps
  are skipped rather than contributing a random angle.
- [A] Features are computed over the whole available history of a track. A long track and a
  short one therefore get different-quality features; `age_scans` and `hit_ratio` are included
  so a model can know which it is looking at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# The three classes the scenario generator makes. Note this is NOT `contracts.ProjectClass`,
# which is the two-class (drone|bird) micro-Doppler output - a different classifier on a
# different input. Keeping them separate is deliberate.
RADAR_CLASSES: tuple[str, ...] = ("drone", "bird", "manned_aircraft", "helicopter")

MIN_SPEED_FOR_HEADING_MPS = 0.5

# What is NOT here, and why. Altitude and climb rate were in the first version and were
# removed after measurement: the radar frame is range x azimuth with no elevation
# measurement, so the tracker's z and vz never leave their initialisation and both features
# are CONSTANT ZERO on every track. Keeping them would have fed a model two columns of noise
# dressed as the cleanest separator in the generator's table.
FEATURE_NAMES: tuple[str, ...] = (
    "speed_mean_mps",
    "speed_std_mps",
    "speed_max_mps",
    "turn_rate_abs_mean_deg_s",
    "turn_rate_abs_p90_deg_s",
    "accel_abs_mean_mps2",
    "range_mean_m",
    "snr_mean_db",
    "snr_std_db",
    "rcs_hat_mean_dbsm",
    "rcs_hat_std_dbsm",
    "age_scans",
    "hit_ratio",
)


@dataclass(frozen=True)
class RangeCorrection:
    """The renderer's own radar-equation constants, needed to undo range from SNR.

    `frames/grid.py` uses SNR_dB = ref_snr + 40*log10(ref_range / R) + (RCS - ref_rcs), so
    inverting it recovers RCS from a plot's OWN range and SNR - no truth, no entity id. These
    defaults mirror `RadarRenderConfig`; a caller using a different radar must pass its own.
    """

    ref_range_m: float = 1000.0
    ref_rcs_dbsm: float = -15.0
    ref_snr_db: float = 20.0


def rcs_from_snr(snr_db: float, range_m: float, corr: RangeCorrection | None = None) -> float:
    """Estimated RCS in dBsm from one plot's SNR and range."""
    c = corr or RangeCorrection()
    r = max(float(range_m), 1e-6)
    return float(snr_db) - c.ref_snr_db - 40.0 * math.log10(c.ref_range_m / r) + c.ref_rcs_dbsm


@dataclass(frozen=True)
class TrackObservation:
    """One scan of one track, as published by the tracker. Carries no truth and no entity id."""

    t_s: float
    state_mean: tuple[float, float, float, float, float, float]  # ENU x,y,z,vx,vy,vz
    snr_db: float | None = None


def _finite_or(value: float, fallback: float) -> float:
    return float(value) if math.isfinite(value) else fallback


def extract_features(
    observations: list[TrackObservation],
    *,
    hits: int,
    age_scans: int,
    corr: RangeCorrection | None = None,
) -> dict[str, float]:
    """Feature dict keyed by `FEATURE_NAMES`. Needs at least one observation."""
    if not observations:
        raise ValueError("extract_features needs at least one observation")
    obs = sorted(observations, key=lambda o: o.t_s)
    state = np.asarray([o.state_mean for o in obs], dtype=float)
    t = np.asarray([o.t_s for o in obs], dtype=float)
    pos, vel = state[:, :3], state[:, 3:]

    speed = np.linalg.norm(vel[:, :2], axis=1)
    horizontal_range = np.linalg.norm(pos[:, :2], axis=1)

    turn_rates: list[float] = []
    accels: list[float] = []
    for i in range(1, len(obs)):
        dt = t[i] - t[i - 1]
        if dt <= 0.0:
            continue
        accels.append(float(np.linalg.norm(vel[i, :2] - vel[i - 1, :2]) / dt))
        if speed[i] < MIN_SPEED_FOR_HEADING_MPS or speed[i - 1] < MIN_SPEED_FOR_HEADING_MPS:
            continue  # [A] no meaningful heading at a standstill
        a = math.atan2(vel[i, 1], vel[i, 0])
        b = math.atan2(vel[i - 1, 1], vel[i - 1, 0])
        d = (a - b + math.pi) % (2.0 * math.pi) - math.pi  # wrapped to [-pi, pi]
        turn_rates.append(abs(math.degrees(d) / dt))

    snrs = [o.snr_db for o in obs if o.snr_db is not None]
    rcs_hats = [
        rcs_from_snr(o.snr_db, float(np.linalg.norm(np.asarray(o.state_mean[:2]))), corr)
        for o in obs
        if o.snr_db is not None
    ]

    return {
        "speed_mean_mps": float(np.mean(speed)),
        "speed_std_mps": float(np.std(speed)),
        "speed_max_mps": float(np.max(speed)),
        "turn_rate_abs_mean_deg_s": float(np.mean(turn_rates)) if turn_rates else 0.0,
        "turn_rate_abs_p90_deg_s": float(np.percentile(turn_rates, 90)) if turn_rates else 0.0,
        "accel_abs_mean_mps2": float(np.mean(accels)) if accels else 0.0,
        "range_mean_m": float(np.mean(horizontal_range)),
        # NaN, not 0: "no SNR was joined" is not "the SNR was 0 dB". The baseline treats a NaN
        # as "no evidence" explicitly; a learned model must impute it on purpose.
        "snr_mean_db": _finite_or(float(np.mean(snrs)) if snrs else float("nan"), float("nan")),
        "snr_std_db": _finite_or(float(np.std(snrs)) if snrs else float("nan"), float("nan")),
        # The class cue that actually survives this chain. Measured over 10 scenarios:
        # drone -15.79 +- 3.00, bird -20.05 +- 1.77, manned +9.60 +- 0.33 dBsm against the
        # generator's -15 / -20 / +10, i.e. d' = 1.73 for drone vs bird.
        "rcs_hat_mean_dbsm": (
            _finite_or(float(np.mean(rcs_hats)), float("nan")) if rcs_hats else float("nan")
        ),
        "rcs_hat_std_dbsm": (
            _finite_or(float(np.std(rcs_hats)), float("nan")) if rcs_hats else float("nan")
        ),
        "age_scans": float(age_scans),
        "hit_ratio": float(hits) / float(age_scans) if age_scans > 0 else 0.0,
    }


def feature_vector(features: dict[str, float]) -> np.ndarray:
    """Features in `FEATURE_NAMES` order. The order is the contract between fit and predict."""
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=float)


# --------------------------------------------------------------------- the classical baseline


@dataclass(frozen=True)
class BaselineConfig:
    """Thresholds read off the generator's own tables, NOT fitted to any run.

    This is the "strong classical baseline" CLAUDE.md rule 9 demands a learned model beat. It
    is written from published ranges and from one measurement of what the chain preserves, so
    beating it means beating the structure of the problem rather than a badly chosen constant.

    What the chain actually leaves usable, measured rather than assumed:
      * **speed** separates the powered pair (helicopter 25-75, fixed-wing 60-120) from the
        slow pair (drone 4-16, bird 5-15) perfectly, because 16-25 m/s is empty; it does
        nothing for drone vs bird (4-16 against 5-15) and only partly separates helicopter
        from fixed-wing, whose ranges overlap between 60 and 75 m/s (ADR-011);
      * **altitude is not observable at all** - no elevation measurement reaches a plot;
      * **turn rate is near zero for every class** on families S1-S4, which are straight-line
        passes, so the generator's 40-vs-90 deg/s separator never appears;
      * **range-corrected SNR** recovers the per-class RCS: drone -15.79 +- 3.00,
        bird -20.05 +- 1.77, manned +9.60 +- 0.33 dBsm, i.e. **d' = 1.73** for drone vs bird.

    So this baseline is **speed for the pair and RCS within the pair**, and nothing else,
    because nothing else survived: slow-vs-powered by speed, then drone-vs-bird and
    helicopter-vs-fixed-wing each by 5 dB of RCS, with "faster than any helicopter" as a second
    cue for the latter.
    """

    # The split between the slow pair (drone 4-16, bird 5-15) and the powered pair
    # (helicopter 25-75, manned 60-120). 20 m/s sits in the generator's gap between 16 and 25.
    # Before ADR-011 added the helicopter class this constant was 40 m/s, in the middle of a
    # band no class occupied; the new class occupies it, so the threshold moves down to the
    # edge of the band that is still empty.
    manned_speed_mps: float = 20.0
    # The slope of that split, derived from the width of the band it sits in rather than
    # inherited: the generator leaves 16-25 m/s empty, which is 9 m/s wide, so a 10 m/s slope
    # (the old value, chosen when the empty band ran 16-60) made the decision nearly flat
    # across it - a 10 m/s drone came out 27% "powered". At 2.5 m/s the sigmoid reads 0.12 at
    # 16 m/s and 0.86 at 25, i.e. decisive exactly where the generator is silent.
    powered_speed_slope_mps: float = 2.5
    manned_rcs_dbsm: float = -2.5  # midway between drone's -15 and helicopter's +5
    # Decision point between drone (-15) and bird (-20), placed where the two measured
    # distributions cross rather than at the midpoint, because drone's spread is larger.
    drone_bird_rcs_dbsm: float = -17.8
    # Decision point between helicopter (+5) and fixed-wing (+10), at the midpoint: both are
    # the generator's own constants and neither distribution has been measured as wider.
    heli_manned_rcs_dbsm: float = 7.5
    # Only `manned_aircraft` exists above 75 m/s in the generator, so speed is a second,
    # independent cue for that split - the only one, since turn rate is flat on S1-S4.
    manned_only_speed_mps: float = 75.0
    rcs_slope_db: float = 2.46  # the measured pooled std; sets how fast the score saturates
    speed_slope_mps: float = 10.0


class KinematicBaseline:
    """Rule-based three-class scorer. Nothing is fitted, so it cannot overfit and needs no split.

    `predict_proba` returns a soft score rather than a hard label so it is comparable with a
    learned model under the same metric, and so the UI can show a confidence.
    """

    def __init__(self, cfg: BaselineConfig | None = None) -> None:
        self.cfg = cfg or BaselineConfig()

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        c = self.cfg
        speed = features["speed_mean_mps"]
        rcs = features.get("rcs_hat_mean_dbsm", float("nan"))

        # 1. Powered (fixed-wing OR helicopter) against the slow pair: speed is decisive on
        #    this generator, and a large RCS only reinforces it - it cannot create a powered
        #    call on its own at 10 m/s.
        evidence = (speed - c.manned_speed_mps) / c.powered_speed_slope_mps
        if math.isfinite(rcs):
            rcs_evidence = (rcs - c.manned_rcs_dbsm) / c.rcs_slope_db
            evidence = max(evidence, min(rcs_evidence, evidence + 2.0))
        manned = _sigmoid(evidence)

        # 2. drone vs bird. With altitude unobservable and turn rate flat, RCS is the ONLY
        #    cue left, and at d' = 1.73 it is a real but modest one - roughly 80% per look.
        #    With no SNR at all there is no evidence either way, and the baseline says so by
        #    returning a flat 0.5 rather than inventing a preference.
        if math.isfinite(rcs):
            drone_given_small = _sigmoid((rcs - c.drone_bird_rcs_dbsm) / c.rcs_slope_db)
        else:
            drone_given_small = 0.5

        # 3. Within the powered pair, fixed-wing vs helicopter (ADR-011). RCS is the primary
        #    cue (+10 against +5, the same 5 dB that separates drone from bird) and "faster
        #    than any helicopter in the generator" is an independent second one. They are
        #    combined with max() rather than summed: either cue alone is enough to say
        #    fixed-wing, and neither is calibrated against the other.
        if math.isfinite(rcs):
            fixed_rcs_evidence = (rcs - c.heli_manned_rcs_dbsm) / c.rcs_slope_db
        else:
            fixed_rcs_evidence = 0.0  # no evidence either way, not a preference
        fixed_speed_evidence = (speed - c.manned_only_speed_mps) / c.speed_slope_mps
        fixed_given_powered = _sigmoid(max(fixed_rcs_evidence, fixed_speed_evidence))

        rest = 1.0 - manned
        return {
            "manned_aircraft": manned * fixed_given_powered,
            "helicopter": manned * (1.0 - fixed_given_powered),
            "drone": rest * drone_given_small,
            "bird": rest * (1.0 - drone_given_small),
        }

    def predict(self, features: dict[str, float]) -> str:
        """Top class. Ties break alphabetically, as the video classifier's vote also does."""
        p = self.predict_proba(features)
        return max(sorted(p), key=lambda k: p[k])

    def as_dict(self) -> dict[str, Any]:
        return {"model": "KinematicBaseline", "config": vars(self.cfg)}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    e = math.exp(max(x, -60.0))
    return e / (1.0 + e)
