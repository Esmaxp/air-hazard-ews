"""H1 (protected-volume intrusion) event probability and time-to-event.

Input: a `contracts.risk.ForecastResult` (tracker-derived, never truth, rule 7)
and a `contracts.scenario.ProtectedVolume` (public geometry, not truth).
Output: an `H1Estimate` holding one first-entry time per forecast trajectory,
from which P(event within T_h) and time-to-event quantiles are read.

Method [A]:
1. Trajectories. The forecast gives a state distribution only at discrete
   horizons. To estimate a *first-passage* probability ("enters V at any time
   within T_h", ROADMAP 9.1) we need coherent trajectories across horizons:
   - `kind="gaussian_mixture"`, method "monte_carlo": draw one standard-normal
     vector z (6,) and one uniform u per trajectory and reuse them at every
     horizon (common random numbers). At horizon h the component is chosen by
     inverse-CDF of the horizon's weights with u, and the state is
     mu_h,k + L_h,k z with L the Cholesky factor of the covariance. Every
     per-horizon marginal is exact; the coupling across horizons is an
     approximation that is exact for a linear-Gaussian forecast whose
     uncertainty comes from the initial state (CV without process noise) and
     close to it for small process noise. [A]
   - `kind="samples"`: sample index s is assumed to be the same trajectory at
     every horizon (forecaster convention to be confirmed). The provided
     samples are used as is; `n_samples` is ignored. [A]
   - method "mean_path" (deterministic baseline, no RNG): the single
     mixture-mean (or sample-mean) trajectory. p_event is then 0 or 1. [A]
2. Densification. Positions are evaluated on a grid of step `time_step_s`
   (plus the exact horizons). Before the first horizon h1 the position is
   back-extrapolated with constant velocity from the h1 state; between horizons
   cubic Hermite interpolation of position and velocity is used. Entries that
   start and end between two grid points are missed (at 0.5 s and 20 m/s this
   is a 10 m step). [A]
3. First-entry time per trajectory = first grid time at which the ENU position
   is inside V (vertical cylinder or polygon prism, inclusive boundary,
   even-odd rule for polygons). No entry within coverage -> +inf.
4. P(event within T_h) = fraction of trajectories with first-entry time
   <= T_h. It is non-decreasing in T_h by construction (the contract requires
   this). It is a Monte-Carlo estimate, NOT calibrated (no conformal/
   calibration step this sprint).
5. Staleness. If the assessment time t_s is later than the forecast origin t0,
   the grid starts at t_s - t0 and horizons count from t_s. The forecast only
   covers up to t0 + H_max, so P(event within T_h) for t_s + T_h beyond that is
   a lower bound and is flagged by `H1Estimate.truncated`. [A]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contracts import ForecastResult
from contracts.scenario import ProtectedVolume

_POS = slice(0, 3)
_VEL = slice(3, 6)


# --------------------------------------------------------------------------- geometry
def volume_contains(volume: ProtectedVolume, xyz: np.ndarray) -> np.ndarray:
    """Boolean mask: which ENU points (..., 3) lie inside `volume` (boundary inclusive)."""
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    in_z = (z >= volume.z_min_m) & (z <= volume.z_max_m)
    if volume.kind == "cylinder":
        assert volume.center_en_m is not None and volume.radius_m is not None
        cx, cy = volume.center_en_m
        in_xy = (x - cx) ** 2 + (y - cy) ** 2 <= volume.radius_m**2
    else:
        assert volume.polygon_en_m is not None
        in_xy = _points_in_polygon(x, y, np.asarray(volume.polygon_en_m, dtype=float))
    return in_z & in_xy


def _points_in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised even-odd point-in-polygon test, plus points on an edge count as inside."""
    inside = np.zeros(np.shape(x), dtype=bool)
    on_edge = np.zeros(np.shape(x), dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[i - 1]
        crosses = (yi > y) != (yj > y)
        dy = yj - yi
        safe_dy = dy if dy != 0.0 else 1.0
        x_at_y = (xj - xi) * (y - yi) / safe_dy + xi
        inside ^= crosses & (x < x_at_y)
        # boundary: collinear with the edge and within its bounding box
        cross = (xj - xi) * (y - yi) - (yj - yi) * (x - xi)
        scale = max(abs(xj - xi), abs(yj - yi), 1.0)
        within = (
            (x >= min(xi, xj) - 1e-9)
            & (x <= max(xi, xj) + 1e-9)
            & (y >= min(yi, yj) - 1e-9)
            & (y <= max(yi, yj) + 1e-9)
        )
        on_edge |= within & (np.abs(cross) <= 1e-9 * scale)
    return inside | on_edge


# --------------------------------------------------------------------------- sampling
def _sqrt_cov(cov: np.ndarray) -> np.ndarray:
    """Lower-triangular square root; small jitter, eigen fallback for PSD-singular covs."""
    cov = 0.5 * (cov + cov.T)
    scale = max(float(np.max(np.abs(np.diag(cov)))), 1.0)
    try:
        return np.linalg.cholesky(cov + 1e-12 * scale * np.eye(cov.shape[0]))
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(cov)
        return v * np.sqrt(np.clip(w, 0.0, None))


def forecast_trajectories(
    forecast: ForecastResult,
    method: str,
    n_samples: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Coherent trajectories at the forecast horizons, shape (S, H, 6). See module doc."""
    n_h = len(forecast.horizons_s)
    if forecast.kind == "samples":
        assert forecast.samples is not None
        samples = np.asarray(forecast.samples, dtype=float)  # (H, S, 6)
        if method == "mean_path":
            return samples.mean(axis=1)[None, :, :]
        return np.transpose(samples, (1, 0, 2)).copy()

    assert forecast.mixture_weights is not None
    assert forecast.mixture_means is not None
    assert forecast.mixture_covs is not None
    w = np.asarray(forecast.mixture_weights, dtype=float)  # (H, K)
    mu = np.asarray(forecast.mixture_means, dtype=float)  # (H, K, 6)
    cov = np.asarray(forecast.mixture_covs, dtype=float)  # (H, K, 6, 6)
    if method == "mean_path":
        return np.einsum("hk,hkd->hd", w, mu)[None, :, :]

    if rng is None:
        raise ValueError("method 'monte_carlo' needs an explicit numpy.random.Generator")
    dim = mu.shape[2]
    z = rng.standard_normal((n_samples, dim))
    u = rng.random(n_samples)
    out = np.empty((n_samples, n_h, dim))
    for h in range(n_h):
        cdf = np.cumsum(w[h])
        comp = np.minimum(np.searchsorted(cdf, u * cdf[-1], side="right"), w.shape[1] - 1)
        for k in np.unique(comp):
            sel = comp == k
            out[sel, h, :] = mu[h, k] + z[sel] @ _sqrt_cov(cov[h, k]).T
    return out


def densify_positions(
    traj: np.ndarray, horizons_s: np.ndarray, times_s: np.ndarray
) -> np.ndarray:
    """Positions (S, T, 3) at `times_s` (relative to t0, within [0, H_max]). See module doc."""
    pos = traj[:, :, _POS]
    vel = traj[:, :, _VEL]
    out = np.empty((traj.shape[0], times_s.size, 3))
    h1 = horizons_s[0]
    before = times_s <= h1
    if np.any(before):
        dt = (times_s[before] - h1)[None, :, None]
        out[:, before, :] = pos[:, None, 0, :] + vel[:, None, 0, :] * dt
    for i in range(horizons_s.size - 1):
        a, b = horizons_s[i], horizons_s[i + 1]
        seg = (times_s > a) & (times_s <= b)
        if not np.any(seg):
            continue
        span = b - a
        s = ((times_s[seg] - a) / span)[None, :, None]
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        p0, p1 = pos[:, None, i, :], pos[:, None, i + 1, :]
        v0, v1 = vel[:, None, i, :], vel[:, None, i + 1, :]
        out[:, seg, :] = h00 * p0 + h10 * span * v0 + h01 * p1 + h11 * span * v1
    return out


# --------------------------------------------------------------------------- estimate
@dataclass(frozen=True)
class H1Estimate:
    """First-entry times (s, counted from the assessment time; +inf = no entry
    within coverage) and the time span the forecast covers from the assessment time."""

    entry_times_s: np.ndarray
    coverage_s: float
    method: str

    @property
    def n(self) -> int:
        return int(self.entry_times_s.size)

    def p_within(self, horizon_s: float) -> float:
        """P(event within `horizon_s`) = fraction of trajectories entering by then."""
        return float(np.mean(self.entry_times_s <= horizon_s))

    def p_event(self, horizons_s: tuple[float, ...]) -> tuple[float, ...]:
        """Per-horizon probabilities; non-decreasing because horizons increase."""
        return tuple(self.p_within(h) for h in horizons_s)

    def truncated(self, horizon_s: float) -> bool:
        """True if `horizon_s` reaches beyond the forecast coverage (lower bound only)."""
        return horizon_s > self.coverage_s + 1e-9

    def tte_quantiles(
        self, levels: tuple[float, ...]
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Time-to-event quantiles. A level is reported only if that quantile is
        reached within coverage (otherwise it is censored and omitted)."""
        out_l: list[float] = []
        out_v: list[float] = []
        for q in levels:
            v = float(np.quantile(self.entry_times_s, q, method="inverted_cdf"))
            if np.isfinite(v):
                out_l.append(q)
                out_v.append(max(v, 0.0))
        return tuple(out_l), tuple(out_v)


def estimate_h1(
    forecast: ForecastResult,
    volume: ProtectedVolume,
    t_s: float,
    *,
    method: str = "monte_carlo",
    n_samples: int = 512,
    time_step_s: float = 0.5,
    rng: np.random.Generator | None = None,
) -> H1Estimate:
    """Estimate H1 first-entry times for one track and one volume.

    Args:
        forecast: tracker-based forecast (gaussian_mixture or samples).
        volume: protected volume in ENU metres.
        t_s: assessment time (s); must be >= forecast.t0_s (caller checks jitter).
        method: "monte_carlo" or "mean_path".
        n_samples: Monte-Carlo trajectories (gaussian_mixture only).
        time_step_s: membership grid step (s).
        rng: required for gaussian_mixture + monte_carlo (rule 5).
    """
    horizons = np.asarray(forecast.horizons_s, dtype=float)
    elapsed = max(float(t_s - forecast.t0_s), 0.0)
    h_max = float(horizons[-1])
    coverage = h_max - elapsed
    if coverage < 0:
        return H1Estimate(np.full(1, np.inf), 0.0, method)
    grid = np.arange(elapsed, h_max + 1e-9, time_step_s)
    times = np.unique(np.concatenate([grid, horizons[horizons >= elapsed], [elapsed]]))
    traj = forecast_trajectories(forecast, method, n_samples, rng)
    pos = densify_positions(traj, horizons, times)
    inside = volume_contains(volume, pos)  # (S, T)
    any_in = inside.any(axis=1)
    first_idx = np.argmax(inside, axis=1)
    entry = np.where(any_in, times[first_idx] - elapsed, np.inf)
    return H1Estimate(entry_times_s=entry, coverage_s=coverage, method=method)
