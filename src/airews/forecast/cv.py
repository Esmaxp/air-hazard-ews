"""Constant-velocity (CV) forecaster: Track -> ForecastResult.

Scope for this sprint (ADR-005 Section 6, task T-3-01): CV only. No IMM, no
GRU/Transformer, no conformal calibration. IMM/learned-vs-IMM comparisons and
split conformal calibration are deferred to later steps per
`docs/knowledge/forecaster.md` and are explicitly out of scope here.

Assumptions:
- [A] Motion model: constant-velocity (CV) in local ENU, state
  `[x, y, z, vx, vy, vz]` (STATE_DIM=6, matches `contracts.radar.Track` and
  `contracts.risk.ForecastResult`). The state-transition matrix for a lag
  `T` is the standard block form
      F(T) = [[I3, T*I3], [0, I3]]
  i.e. position advances by velocity * T, velocity is unchanged. This is the
  textbook CV model (see `docs/knowledge/forecaster.md` "Key facts":
  `x(t0+T) = x(t0) + v*T`).
- [A] Process noise: a continuous white-noise-acceleration (piecewise
  constant acceleration) model, the standard way to inflate a CV filter's
  covariance for an un-modelled acceleration. For a scalar axis the
  discrete-time process-noise covariance block over a lag `T` is
      Q_axis(T) = sigma_a^2 * [[T^3/3, T^2/2], [T^2/2, T]]
  applied identically and independently to each of the 3 ENU axes (block
  diagonal across axes; no cross-axis coupling), where `sigma_a` (m/s^2) is
  the configured std. dev. of unmodelled acceleration
  (`CVProcessNoiseConfig.sigma_a_mps2`). This is the single process-noise
  "magic number" the task card asks to keep in config, not hard-coded.
  Growing with T (T, T^2, T^3 terms) is exactly what makes forecast
  uncertainty increase with horizon, per the task's acceptance criterion.
- [A] Single Gaussian component per horizon (`kind="gaussian_mixture"`,
  `K=1`, `mixture_weights` identically 1). A single component is the
  natural degenerate case of a Gaussian mixture for a CV model: there is
  only one hypothesis (no manoeuvre switching, that is IMM's job, cut this
  sprint).
- [A] Independent per-horizon propagation from the track's `t0 = track.t_s`
  state; horizons are elapsed seconds from `t0`, not absolute times,
  matching `ForecastResult.horizons_s` and `t0_s`.
- No `numpy.random.Generator` is threaded through this module: nothing here
  samples from a distribution. The output is the exact analytic mean and
  covariance of a linear-Gaussian CV propagation, not a Monte-Carlo
  estimate, so there is nothing to seed (shared-rules.md rule 5 applies to
  *stochastic* functions; this one is deterministic given its inputs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contracts.radar import Track
from contracts.risk import ForecastResult

_N_DIM_PER_AXIS = 2  # [position, velocity] per spatial axis
_N_AXES = 3  # x, y, z
_STATE_DIM = _N_AXES * _N_DIM_PER_AXIS  # 6, matches contracts._base.STATE_DIM


@dataclass(frozen=True)
class CVProcessNoiseConfig:
    """Config for the CV forecaster's process-noise inflation.

    Attributes:
        sigma_a_mps2: [A] std. dev. (m/s^2) of the unmodelled acceleration
            driving the white-noise-acceleration process-noise model,
            applied identically to each of the x/y/z axes. This is the
            single tunable "how fast does uncertainty grow with horizon"
            knob; it is a config value, not a hard-coded magic number, per
            the task card's constraint. A larger value models a more
            manoeuvrable target (e.g. a drone) and inflates long-horizon
            covariance faster; a smaller value suits a near-ballistic
            target. No default is asserted as "correct" -- callers pick a
            value appropriate to the scenario / target class and should
            log it alongside the experiment config (CLAUDE.md rule 10).
    """

    sigma_a_mps2: float

    def __post_init__(self) -> None:
        if not (self.sigma_a_mps2 >= 0.0) or not np.isfinite(self.sigma_a_mps2):
            raise ValueError("sigma_a_mps2 must be a finite value >= 0")


def _state_transition_matrix(horizon_s: float) -> np.ndarray:
    """CV state-transition matrix F(T) for state [x, y, z, vx, vy, vz]. [A]"""
    f = np.eye(_STATE_DIM)
    for axis in range(_N_AXES):
        pos_idx = axis
        vel_idx = _N_AXES + axis
        f[pos_idx, vel_idx] = horizon_s
    return f


def _process_noise_matrix(horizon_s: float, sigma_a_mps2: float) -> np.ndarray:
    """White-noise-acceleration process-noise covariance Q(T), block per axis. [A]"""
    t = horizon_s
    q_scalar = (sigma_a_mps2**2) * np.array(
        [[t**3 / 3.0, t**2 / 2.0], [t**2 / 2.0, t]]
    )
    q = np.zeros((_STATE_DIM, _STATE_DIM))
    for axis in range(_N_AXES):
        pos_idx = axis
        vel_idx = _N_AXES + axis
        idx = [pos_idx, vel_idx]
        q[np.ix_(idx, idx)] = q_scalar
    return q


def forecast_cv(
    track: Track,
    horizons_s: tuple[float, ...],
    process_noise_config: CVProcessNoiseConfig,
    model_id: str = "cv",
) -> ForecastResult:
    """Propagate a `Track`'s state under a constant-velocity model.

    Input is a `contracts.radar.Track` only (tracker output), never truth,
    per CLAUDE.md rule 7 / shared-rules.md rule 11 and
    `docs/knowledge/forecaster.md` ("In: Track only (never truth; add an
    assertion)."). This function never imports `contracts.truth`.

    For each horizon `T` in `horizons_s`, the mean is propagated by the
    standard CV state-transition matrix `F(T)` and the covariance by
    `F(T) P F(T)^T + Q(T)`, where `Q(T)` is a white-noise-acceleration
    process-noise term that grows with `T` (see module docstring [A]s).
    The result is returned as a single-component (`K=1`) Gaussian mixture
    per horizon, the degenerate case of `ForecastResult`'s
    `kind="gaussian_mixture"` representation.

    Args:
        track: tracker output; its `state_mean` (6,) / `state_cov` (6, 6)
            are the t0 state in local ENU, `track.t_s` is `t0`.
        horizons_s: strictly increasing positive horizons in seconds,
            elapsed from `track.t_s`. The project default is
            `(10.0, 30.0, 60.0)` [A] (CLAUDE.md "Architecture").
        process_noise_config: config-driven process-noise parameters
            (`CVProcessNoiseConfig`); no hard-coded magic numbers.
        model_id: identifies this forecaster in `ForecastResult.model_id`
            for experiment tracing (CLAUDE.md rule 10); defaults to "cv".

    Returns:
        A `ForecastResult` that validates against the contract
        (`kind="gaussian_mixture"`, `calibration_set_id=None`,
        `coverage_levels=()` -- this sprint drops conformal calibration,
        ADR-005 Section 6).

    Raises:
        TypeError: if `track` is not a `contracts.radar.Track` instance
            (the required "never truth" input assertion).
    """
    if not isinstance(track, Track):
        raise TypeError(
            f"forecast_cv requires a contracts.radar.Track, got {type(track)!r}; "
            "forecasters consume tracker output, never truth (CLAUDE.md rule 7)"
        )

    horizons = np.asarray(horizons_s, dtype=float)

    n_h = horizons.shape[0]
    mixture_weights = np.ones((n_h, 1))
    mixture_means = np.empty((n_h, 1, _STATE_DIM))
    mixture_covs = np.empty((n_h, 1, _STATE_DIM, _STATE_DIM))

    x0 = np.asarray(track.state_mean, dtype=float)
    p0 = np.asarray(track.state_cov, dtype=float)

    for i, horizon_s in enumerate(horizons):
        f = _state_transition_matrix(float(horizon_s))
        q = _process_noise_matrix(float(horizon_s), process_noise_config.sigma_a_mps2)
        mixture_means[i, 0, :] = f @ x0
        mixture_covs[i, 0, :, :] = f @ p0 @ f.T + q

    return ForecastResult(
        track_id=track.track_id,
        t0_s=track.t_s,
        horizons_s=tuple(float(h) for h in horizons_s),
        kind="gaussian_mixture",
        mixture_weights=mixture_weights,
        mixture_means=mixture_means,
        mixture_covs=mixture_covs,
        model_id=model_id,
        calibration_set_id=None,
        coverage_levels=(),
    )
