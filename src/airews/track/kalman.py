"""Constant-velocity EKF core for the GNN+EKF radar tracker, in local ENU.

State: ``[x, y, z, vx, vy, vz]`` (m, m/s), per ``contracts._base`` (STATE_DIM
= 6). This module has no dependency on ``contracts`` so it stays reusable
(see docs/knowledge/tracker.md "Reusable core for video").

Assumptions ([A], CLAUDE.md rule 10):
- [A] Motion model: constant velocity (CV) with white-noise-acceleration
  process noise (one scalar ``sigma_a_mps2`` shared by x, y, z); see
  `predict_cv`. This is the GNN+EKF *baseline*
  (docs/knowledge/tracker.md "Methods" table / CLAUDE.md rule 9). IMM (CV +
  coordinated turn) is a later upgrade, kept only if it beats this baseline
  on E2.
- [A] The measurement model (range, azimuth, optional elevation, optional
  range-rate, built from a Cartesian ENU state) is nonlinear, so an EKF --
  linearizing ``h()`` at the predicted state on every update -- is used
  instead of a linear KF run on Cartesian-converted measurements, which
  would introduce a range-dependent bias (docs/knowledge/tracker.md "Key
  facts": "convert with care (bias at long range)").
- [A] Azimuth/elevation-to-ENU convention (not fixed anywhere in
  ``contracts`` v0.2): azimuth is measured from local North (+y) towards
  East (+x); elevation from the local horizontal plane towards +z (up)::

      x = r * cos(el) * sin(az)
      y = r * cos(el) * cos(az)
      z = r * sin(el)

  This choice is internally consistent (used by every test in this
  package) but has not been cross-checked against
  ``src/airews/frames/render.py``'s actual convention, which lives in
  another agent's unmerged worktree. Flagged in the handoff note as an
  integration risk to verify before wiring this tracker to the real frame
  chain.
- [A] ``contracts.radar.Plot`` carries no measurement-noise field in
  contracts v0.2 (no per-plot covariance, only ``snr_db``), so the
  measurement covariance R used here is a fixed diagonal built from
  `MeasurementNoiseConfig`, independent of ``snr_db``. Using ``snr_db`` to
  scale R per plot is a documented follow-up (see handoff note).
- [A] When a plot's elevation/range-rate is absent (the expected common
  case: range-azimuth ``RadarFrame``s carry no elevation, per
  ``docs/handoffs/T-0-02b.md``), the corresponding measurement row is
  simply dropped from ``h``/``H``/R for that update; the z/vz sub-state
  then evolves by the process model alone (and starts at 0 for a new
  track), so it is only meaningful once at least one plot supplies
  elevation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

StateVector = np.ndarray  # shape (6,)
StateCov = np.ndarray  # shape (6, 6)

_EPS = 1e-9


def wrap_to_pi(angle_rad: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (or array of angles), in radians, to (-pi, pi]."""
    return np.mod(angle_rad + np.pi, 2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class CVMotionConfig:
    """Constant-velocity process noise.

    [A] one isotropic ``sigma_a_mps2`` shared by x, y, z; tune on validation
    scenarios only (CLAUDE.md rule 11), never on the frozen test set.
    """

    sigma_a_mps2: float = 2.0


def predict_cv(
    mean: StateVector, cov: StateCov, dt_s: float, motion: CVMotionConfig
) -> tuple[StateVector, StateCov]:
    """Predict a CV state ``[x,y,z,vx,vy,vz]`` forward by ``dt_s``.

    Uses the standard discretized white-noise-acceleration process model,
    with x, y, z treated as independent axes (shared scalar
    ``sigma_a_mps2``).
    """
    if dt_s < 0:
        raise ValueError(f"dt_s must be >= 0, got {dt_s}")
    eye3 = np.eye(3)
    zeros3 = np.zeros((3, 3))
    f = np.block([[eye3, dt_s * eye3], [zeros3, eye3]])
    sigma_a2 = motion.sigma_a_mps2**2
    q_pp = (dt_s**4 / 4.0) * sigma_a2 * eye3
    q_pv = (dt_s**3 / 2.0) * sigma_a2 * eye3
    q_vv = (dt_s**2) * sigma_a2 * eye3
    q = np.block([[q_pp, q_pv], [q_pv.T, q_vv]])
    mean_pred = f @ mean
    cov_pred = f @ cov @ f.T + q
    cov_pred = 0.5 * (cov_pred + cov_pred.T)  # guard against asymmetric float drift
    return mean_pred, cov_pred


@dataclass(frozen=True)
class MeasurementNoiseConfig:
    """[A] Fixed per-plot measurement noise std (see module docstring: a
    ``Plot`` carries no noise covariance in contracts v0.2)."""

    sigma_range_m: float = 5.0
    sigma_azimuth_rad: float = 0.02
    sigma_elevation_rad: float = 0.02
    sigma_range_rate_mps: float = 1.0


@dataclass(frozen=True)
class MeasurementSpec:
    """Which optional measurement components a given plot provides.

    Measurement order is always ``[range, azimuth, elevation?, range_rate?]``.
    """

    use_elevation: bool
    use_range_rate: bool

    @property
    def dim(self) -> int:
        return 2 + int(self.use_elevation) + int(self.use_range_rate)


def measurement_vector(
    range_m: float,
    azimuth_rad: float,
    elevation_rad: float | None,
    range_rate_mps: float | None,
    spec: MeasurementSpec,
) -> np.ndarray:
    """Build the raw measurement vector ``z`` for a plot, per ``spec``."""
    z = [range_m, azimuth_rad]
    if spec.use_elevation:
        if elevation_rad is None:
            raise ValueError("spec.use_elevation=True but elevation_rad is None")
        z.append(elevation_rad)
    if spec.use_range_rate:
        if range_rate_mps is None:
            raise ValueError("spec.use_range_rate=True but range_rate_mps is None")
        z.append(range_rate_mps)
    return np.asarray(z, dtype=float)


def measurement_noise_cov(noise: MeasurementNoiseConfig, spec: MeasurementSpec) -> np.ndarray:
    """Diagonal measurement-noise covariance R for the components in ``spec``."""
    diag = [noise.sigma_range_m**2, noise.sigma_azimuth_rad**2]
    if spec.use_elevation:
        diag.append(noise.sigma_elevation_rad**2)
    if spec.use_range_rate:
        diag.append(noise.sigma_range_rate_mps**2)
    return np.diag(diag)


def predicted_measurement_and_jacobian(
    mean: StateVector, spec: MeasurementSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``h(state)`` and its Jacobian ``H = dh/dstate``.

    Only the components selected by ``spec`` are returned (length
    ``spec.dim``, same fixed order as `measurement_vector`).

    [A] Range is the 3-D slant range ``sqrt(x^2+y^2+z^2)``; azimuth and
    elevation follow the convention documented in the module docstring. A
    small floor (``_EPS``) guards the horizontal range ``rho`` and slant
    range ``r`` against division by zero exactly at the sensor origin
    (never expected for a real plot, but kept finite for robustness).
    """
    x, y, z, vx, vy, vz = mean
    rho2 = x * x + y * y
    r2 = rho2 + z * z
    rho = float(np.sqrt(max(rho2, _EPS)))
    r = float(np.sqrt(max(r2, _EPS)))

    h = [r, float(np.arctan2(x, y))]
    jac = np.zeros((spec.dim, 6))
    jac[0, 0] = x / r
    jac[0, 1] = y / r
    jac[0, 2] = z / r
    jac[1, 0] = y / rho2 if rho2 > _EPS else 0.0
    jac[1, 1] = -x / rho2 if rho2 > _EPS else 0.0

    row = 2
    if spec.use_elevation:
        h.append(float(np.arctan2(z, rho)))
        jac[row, 0] = -x * z / (r2 * rho) if rho > _EPS else 0.0
        jac[row, 1] = -y * z / (r2 * rho) if rho > _EPS else 0.0
        jac[row, 2] = rho / r2
        row += 1

    if spec.use_range_rate:
        rr = (x * vx + y * vy + z * vz) / r
        h.append(rr)
        jac[row, 0] = vx / r - rr * x / r2
        jac[row, 1] = vy / r - rr * y / r2
        jac[row, 2] = vz / r - rr * z / r2
        jac[row, 3] = x / r
        jac[row, 4] = y / r
        jac[row, 5] = z / r

    return np.asarray(h, dtype=float), jac


def polar_to_enu(range_m: float, azimuth_rad: float, elevation_rad: float | None) -> np.ndarray:
    """Direct (non-EKF) polar -> ENU position conversion, for track
    initialisation only (see `tracker._init_track_from_plot`). Uses the same
    convention as `predicted_measurement_and_jacobian` (module docstring).
    [A] elevation defaults to 0 when absent (ground-plane assumption).
    """
    el = 0.0 if elevation_rad is None else elevation_rad
    x = range_m * np.cos(el) * np.sin(azimuth_rad)
    y = range_m * np.cos(el) * np.cos(azimuth_rad)
    z = range_m * np.sin(el)
    return np.array([x, y, z])


def innovation_and_cov(
    mean: StateVector,
    cov: StateCov,
    z: np.ndarray,
    r_cov: np.ndarray,
    spec: MeasurementSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Innovation ``z - h(mean)`` (angle-wrapped) and its covariance S, plus H.

    Shared by `ekf_update` and `association.mahalanobis_sq_for_pair` so
    gating and the committed update use exactly the same linearization.
    """
    h, jac = predicted_measurement_and_jacobian(mean, spec)
    innovation = z - h
    innovation[1] = wrap_to_pi(innovation[1])
    if spec.use_elevation:
        innovation[2] = wrap_to_pi(innovation[2])
    s = jac @ cov @ jac.T + r_cov
    s = 0.5 * (s + s.T)
    return innovation, s, jac


def ekf_update(
    mean: StateVector,
    cov: StateCov,
    z: np.ndarray,
    r_cov: np.ndarray,
    spec: MeasurementSpec,
) -> tuple[StateVector, StateCov, np.ndarray, np.ndarray]:
    """One EKF measurement update.

    Returns ``(mean, cov, innovation, innovation_cov)``.
    """
    innovation, s, jac = innovation_and_cov(mean, cov, z, r_cov, spec)
    k_gain = cov @ jac.T @ np.linalg.inv(s)
    mean_new = mean + k_gain @ innovation
    identity = np.eye(mean.shape[0])
    cov_new = (identity - k_gain @ jac) @ cov
    cov_new = 0.5 * (cov_new + cov_new.T)
    return mean_new, cov_new, innovation, s
