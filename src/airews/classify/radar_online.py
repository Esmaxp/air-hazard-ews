"""Naming a live radar track, from tracker output only.

This is the demo-facing half of E-radar-class-v1. The experiment fits and scores; this module
answers one question per scan: *given the observations of this track so far, what is it?*

Three rules it keeps, each for a reason that was measured elsewhere in this project:

1. **Detection gates classification.** `observe` is only ever called for a track the tracker
   believes (never `tentative`), and `opinion` returns `None` until the track has at least as
   many observations as the experiment required of a training row. T-6-13 measured what the
   alternative costs: the KTH baseline called 91% of target-free noise segments `drone` at mean
   confidence 0.83, because a closed-set classifier cannot say "nothing here".

2. **A live track is not a finished track.** The experiment extracts features over a *whole*
   track; here the same function runs over a *prefix*. That is a genuine distribution shift and
   it is not hidden: `opinion` reports `n_obs`, the page shows it, and the first naming of a
   track waits for `min_observations`. No number from the experiment is claimed to transfer to
   the first scan of a track.

3. **The class is a display, not a decision.** Nothing here reaches the risk engine, the
   forecaster or the alarm (CLAUDE.md rule 7, and the pre-registration's own fence). The
   measured false-alert rate in `configs/radar/demo_operating_point.json` was frozen on a
   class-agnostic chain, and a class that fed the alarm would silently invalidate it.

The SNR bookkeeping mirrors `eval.radar_class_dataset.collect_scenario` exactly: only a plot
seen on *this* scan carries SNR, so a coasting scan contributes an observation with `snr_db =
None`, and the features see a NaN rather than a 0 dB reading that nothing measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from airews.classify.radar_kinematic import (
    RADAR_CLASSES,
    TrackObservation,
    extract_features,
)

# The generator's four classes, mapped to the names the wire and the page use.
#
# ADR-011 (owner decision 2026-12-05) split `helicopter` out of `manned_aircraft`, so the page
# now shows all four names the owner asked for. The honest part is in the measurement, not in
# the mapping: the radar chain has **no rotor micro-Doppler**, so helicopter and fixed-wing are
# told apart only by speed (overlapping ranges) and a 5 dB RCS difference, and the experiment's
# per-class numbers are what say how well that works. The old collapsed name `manned` is gone;
# a reader of an older recording will still see it, which is why the page keeps translating it.
WIRE_CLASS: dict[str, str] = {
    "drone": "drone",
    "bird": "bird",
    "manned_aircraft": "airplane",
    "helicopter": "helicopter",
}

ClassArm = Literal["baseline", "logreg"]


class Predictor(Protocol):
    """What both arms of the experiment expose."""

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]: ...


@dataclass(frozen=True)
class FrozenLinearModel:
    """The experiment's learned arm, as plain numbers instead of a pickle.

    The arm is `SimpleImputer(median) -> StandardScaler -> LogisticRegression`. Serving it from
    a pickle would tie the demo to one scikit-learn version and put a binary artefact in a
    git-ignored folder, so the three stages are stored as arrays in the frozen JSON and
    replayed here in the same order:

        x[nan] <- median ; x <- (x - mean) / scale ; softmax(x @ coef.T + intercept)

    The feature order is `FEATURE_NAMES` followed by the `rcs_missing` indicator, exactly as
    `experiments/E-radar-class-v1/run.py:_matrix` builds it. A length mismatch raises instead of
    broadcasting, because a silently reordered feature vector is the quietest way to ship a
    model that scores nothing like the one that was measured.
    """

    classes: tuple[str, ...]
    feature_names: tuple[str, ...]
    medians: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[tuple[float, ...], ...]
    intercept: tuple[float, ...]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrozenLinearModel:
        return cls(
            classes=tuple(str(c) for c in d["classes"]),
            feature_names=tuple(str(f) for f in d["feature_names"]),
            medians=tuple(float(v) for v in d["medians"]),
            mean=tuple(float(v) for v in d["mean"]),
            scale=tuple(float(v) for v in d["scale"]),
            coef=tuple(tuple(float(v) for v in row) for row in d["coef"]),
            intercept=tuple(float(v) for v in d["intercept"]),
        )

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        import math as _math

        raw = [float(features[n]) for n in self.feature_names]
        missing = 1.0 if any(_math.isnan(v) for v in raw) else 0.0
        x = [*raw, missing]
        if len(x) != len(self.medians) or len(x) != len(self.mean):
            raise ValueError(
                f"frozen model expects {len(self.medians)} columns, got {len(x)}: the feature "
                "list in the file and the one in the code have diverged"
            )
        z = []
        for k in range(len(self.classes)):
            acc = self.intercept[k]
            for j, v in enumerate(x):
                vv = self.medians[j] if _math.isnan(v) else v
                acc += self.coef[k][j] * (vv - self.mean[j]) / (self.scale[j] or 1.0)
            z.append(acc)
        top = max(z)
        exps = [_math.exp(v - top) for v in z]
        total = sum(exps)
        return {c: e / total for c, e in zip(self.classes, exps, strict=True)}


@dataclass
class _History:
    observations: list[TrackObservation] = field(default_factory=list)
    hits: int = 0
    age_scans: int = 0


@dataclass(frozen=True)
class ClassOpinion:
    """One track's name this scan, with everything needed to doubt it."""

    cls: str  # a WIRE_CLASS value, never a generator class name
    confidence: float  # the winning posterior
    margin: float  # top-1 minus top-2; small means the two are not separated
    n_obs: int
    source: str  # which arm produced it, for the UI label and the session record
    probs: dict[str, float] = field(default_factory=dict)


class OnlineRadarClassifier:
    """Per-track observation history plus one predictor. Not thread-safe; one per session."""

    def __init__(
        self,
        predictor: Predictor,
        *,
        arm: str,
        min_observations: int,
        experiment_id: str,
    ) -> None:
        if min_observations < 1:
            raise ValueError("min_observations must be >= 1")
        self._predictor = predictor
        self._arm = str(arm)
        self._min_obs = int(min_observations)
        self._experiment_id = str(experiment_id)
        self._hist: dict[int, _History] = {}

    # ------------------------------------------------------------------ accumulate
    def observe(
        self,
        *,
        track_id: int,
        t_s: float,
        state_mean: tuple[float, ...],
        hits: int,
        age_scans: int,
        snr_db: float | None,
    ) -> None:
        """Record one scan of one believed track. `snr_db` is None on a coasting scan."""
        h = self._hist.setdefault(int(track_id), _History())
        h.observations.append(
            TrackObservation(
                t_s=float(t_s),
                state_mean=tuple(float(v) for v in state_mean),  # type: ignore[arg-type]
                snr_db=None if snr_db is None else float(snr_db),
            )
        )
        h.hits, h.age_scans = int(hits), int(age_scans)

    def prune(self, live_track_ids: list[int] | tuple[int, ...]) -> None:
        """Forget tracks the tracker no longer reports, so a long session stays bounded."""
        live = {int(i) for i in live_track_ids}
        for gone in [k for k in self._hist if k not in live]:
            del self._hist[gone]

    # --------------------------------------------------------------------- decide
    def n_obs(self, track_id: int) -> int:
        h = self._hist.get(int(track_id))
        return 0 if h is None else len(h.observations)

    def opinion(self, track_id: int) -> ClassOpinion | None:
        """The track's name, or None while there is not yet enough of a track to name."""
        h = self._hist.get(int(track_id))
        if h is None or len(h.observations) < self._min_obs:
            return None
        features = extract_features(
            h.observations, hits=h.hits, age_scans=max(h.age_scans, len(h.observations))
        )
        probs = self._predictor.predict_proba(features)
        ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
        best, p_best = ordered[0]
        p_second = ordered[1][1] if len(ordered) > 1 else 0.0
        if best not in WIRE_CLASS:
            raise ValueError(
                f"predictor returned an unknown class {best!r}; expected {RADAR_CLASSES}"
            )
        return ClassOpinion(
            cls=WIRE_CLASS[best],
            confidence=float(p_best),
            margin=float(p_best - p_second),
            n_obs=len(h.observations),
            source=self._arm,
            probs={WIRE_CLASS[k]: float(v) for k, v in probs.items() if k in WIRE_CLASS},
        )

    # ----------------------------------------------------------------------- meta
    def label(self) -> str:
        """One short line for the UI, naming the arm and the experiment behind it."""
        return f"{self._arm} · {self._experiment_id}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self._arm,
            "experiment_id": self._experiment_id,
            "min_observations": self._min_obs,
            "wire_classes": sorted(set(WIRE_CLASS.values())),
        }
