"""Pixel-space multi-target tracker: constant-velocity Kalman + Hungarian.

This mirrors the Track P tracking idea (ADR-003 Section 1 step 8: "pixel
tracker (Kalman + Hungarian/GNN, reusing Track P logic)") but is a
self-contained implementation local to the video front end: `tracker`
(`src/airews/track/`) owns the ENU/`Track`-contract tracker and is not
imported here, to respect single ownership (CLAUDE.md rule 2). If the two
trackers should share code later, that is a request for `tracker` via a
handoff note, not something this module does unilaterally.

State per track: `[x, y, vx, vy]` in pixels and pixels/second (image-plane
convention: x right, y down, per `contracts/video.py`).

[A] Everything here is deterministic given the input detections: the Kalman
filter and the Hungarian assignment (`scipy.optimize.linear_sum_assignment`)
take no random draws, so no `numpy.random.Generator` is threaded through
this module (shared-rules.md rule 5 only applies to stochastic functions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from airews.video.appearance import is_appearance_detection
from airews.video.config import TrackerConfig
from contracts import VideoDetection

TrackStatus = Literal["tentative", "confirmed", "coasting"]


@dataclass
class PixelTrack:
    """One tracked blob in pixel space. Not a `contracts/` type: it carries
    no entity id and is never handed across a module boundary as-is; the
    risk module reads its public fields to build `HazardAssessment`/`Alert`.
    """

    track_id: int
    state: np.ndarray  # shape (4,): [x, y, vx, vy]
    covariance: np.ndarray  # shape (4, 4)
    status: TrackStatus = "tentative"
    hits: int = 0
    misses: int = 0
    age: int = 0
    last_t_s: float = 0.0
    last_detection: VideoDetection | None = None
    # Hysteresis state for the risk module (Section below): the alert tier
    # currently considered active for this track, or "none".
    active_alert_level: str = "none"
    active_assessment_ids: tuple[str, ...] = field(default_factory=tuple)
    # Trajectory + visual-class handoff (ADR-005 Section 2, for the
    # scenario-sim `video` adapter via `trajectory.py`): only appended when a
    # track is actually matched to a detection this frame (observed
    # positions, not Kalman-predicted ones, so a trajectory never includes
    # unobserved extrapolation).
    history_px: list[tuple[float, float]] = field(default_factory=list)
    history_t_s: list[float] = field(default_factory=list)
    # The visual classifier's dominant class over the track's history so far,
    # and the mean confidence of the frames that voted for it. `None` until at
    # least one matched detection carries a `visual_class` (ADR-005 Section 3).
    #
    # The vote is **confidence-weighted evidence**, not a head count: a frame
    # that is 99% sure of `airplane` outweighs a frame that is 51% sure of
    # `bird`, and a frame that abstained (`visual_class is None`) adds nothing.
    # A tie on evidence breaks alphabetically, so the result never depends on
    # which class happened to be seen first.
    visual_class: str | None = None
    visual_class_confidence: float | None = None
    _class_votes: dict[str, int] = field(default_factory=dict, repr=False)
    _class_evidence: dict[str, float] = field(default_factory=dict, repr=False)
    # True once any matched detection came from the appearance detector
    # (ADR-007); such a track may be static in the image and still be real.
    has_appearance_hit: bool = False

    @property
    def position_px(self) -> tuple[float, float]:
        return float(self.state[0]), float(self.state[1])

    @property
    def velocity_px_s(self) -> tuple[float, float]:
        return float(self.state[2]), float(self.state[3])

    @property
    def displacement_px(self) -> float:
        """Straight-line distance from the first to the latest observed position."""
        if len(self.history_px) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.history_px[0], self.history_px[-1]
        return float(np.hypot(x1 - x0, y1 - y0))

    def _observe(self, t_s: float, detection: VideoDetection) -> None:
        """Record one matched detection: trajectory point + class vote."""
        self.history_px.append(self.position_px)
        self.history_t_s.append(t_s)
        if is_appearance_detection(detection):
            self.has_appearance_hit = True
        if detection.visual_class is not None:
            cls = detection.visual_class
            # A class with no stated confidence still counts, at the weight of a
            # bare majority-vote frame, so legacy producers behave as before.
            weight = (
                detection.visual_class_confidence
                if detection.visual_class_confidence is not None
                else 1.0
            )
            self._class_votes[cls] = self._class_votes.get(cls, 0) + 1
            self._class_evidence[cls] = self._class_evidence.get(cls, 0.0) + weight
            winner = max(sorted(self._class_evidence), key=lambda k: self._class_evidence[k])
            self.visual_class = winner
            self.visual_class_confidence = self._class_evidence[winner] / self._class_votes[winner]


def _predict(state: np.ndarray, cov: np.ndarray, dt: float, config: TrackerConfig) -> tuple:
    f = np.array(
        [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64
    )
    q_scale = config.process_noise_accel_px_s2**2
    # Standard discretized constant-velocity process noise (piecewise-constant
    # acceleration white noise), [A] simplified to a diagonal approximation.
    q = q_scale * np.array(
        [
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2],
        ]
    )
    pred_state = f @ state
    pred_cov = f @ cov @ f.T + q
    return pred_state, pred_cov


def _update(
    pred_state: np.ndarray, pred_cov: np.ndarray, measurement: np.ndarray, config: TrackerConfig
) -> tuple:
    h = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    r = (config.measurement_noise_std_px**2) * np.eye(2)
    innovation = measurement - h @ pred_state
    s = h @ pred_cov @ h.T + r
    k = pred_cov @ h.T @ np.linalg.inv(s)
    new_state = pred_state + k @ innovation
    new_cov = (np.eye(4) - k @ h) @ pred_cov
    return new_state, new_cov


class PixelTracker:
    """Frame-by-frame multi-target pixel tracker.

    Call `update(detections, t_s)` once per frame, in increasing `t_s` order.
    Returns the list of live `PixelTrack`s after the update (tentative,
    confirmed and coasting all included; callers filter by `.status` if they
    only want confirmed tracks, as the risk module does).
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self._config = config or TrackerConfig()
        self._tracks: list[PixelTrack] = []
        self._next_id = 0
        self._last_t_s: float | None = None

    @property
    def tracks(self) -> list[PixelTrack]:
        return list(self._tracks)

    def update(self, detections: tuple[VideoDetection, ...], t_s: float) -> list[PixelTrack]:
        c = self._config
        dt = 0.0 if self._last_t_s is None else max(t_s - self._last_t_s, 0.0)
        self._last_t_s = t_s

        for tr in self._tracks:
            pred_state, pred_cov = _predict(tr.state, tr.covariance, dt, c)
            tr.state, tr.covariance = pred_state, pred_cov
            tr.age += 1

        assigned_tracks, assigned_dets = self._associate(detections)

        for ti, di in zip(assigned_tracks, assigned_dets, strict=True):
            tr = self._tracks[ti]
            det = detections[di]
            meas = np.array(det.centroid_xy_px, dtype=np.float64)
            tr.state, tr.covariance = _update(tr.state, tr.covariance, meas, c)
            tr.hits += 1
            tr.misses = 0
            tr.last_t_s = t_s
            tr.last_detection = det
            tr._observe(t_s, det)
            if (
                tr.status == "tentative"
                and tr.hits >= c.min_hits_to_confirm
                and (
                    tr.has_appearance_hit
                    or (
                        not c.require_appearance_confirmation
                        and tr.displacement_px >= c.min_displacement_to_confirm_px
                    )
                )
            ):
                tr.status = "confirmed"
            elif tr.status == "coasting":
                tr.status = "confirmed"

        unmatched_track_idx = set(range(len(self._tracks))) - set(assigned_tracks)
        for ti in unmatched_track_idx:
            tr = self._tracks[ti]
            tr.misses += 1
            if tr.status == "confirmed":
                tr.status = "coasting"

        unmatched_det_idx = set(range(len(detections))) - set(assigned_dets)
        for di in sorted(unmatched_det_idx):
            det = detections[di]
            vx, vy = 0.0, 0.0
            state = np.array([*det.centroid_xy_px, vx, vy], dtype=np.float64)
            cov = np.diag(
                [
                    c.measurement_noise_std_px**2,
                    c.measurement_noise_std_px**2,
                    c.init_velocity_var_px_s2,
                    c.init_velocity_var_px_s2,
                ]
            )
            new_track = PixelTrack(
                track_id=self._next_id,
                state=state,
                covariance=cov,
                status="tentative",
                hits=1,
                misses=0,
                age=0,
                last_t_s=t_s,
                last_detection=det,
            )
            new_track._observe(t_s, det)
            self._tracks.append(new_track)
            self._next_id += 1

        self._tracks = [tr for tr in self._tracks if tr.misses <= c.max_misses_before_drop]
        return list(self._tracks)

    def _associate(self, detections: tuple[VideoDetection, ...]) -> tuple[list[int], list[int]]:
        if not self._tracks or not detections:
            return [], []
        n_t, n_d = len(self._tracks), len(detections)
        cost = np.full((n_t, n_d), fill_value=1e6, dtype=np.float64)
        gate = self._config.max_association_distance_px
        for ti, tr in enumerate(self._tracks):
            tx, ty = tr.position_px
            for di, det in enumerate(detections):
                dx, dy = det.centroid_xy_px
                dist = float(np.hypot(tx - dx, ty - dy))
                if dist <= gate:
                    cost[ti, di] = dist
        row_idx, col_idx = linear_sum_assignment(cost)
        assigned_tracks, assigned_dets = [], []
        for ti, di in zip(row_idx, col_idx, strict=True):
            if cost[ti, di] <= gate:
                assigned_tracks.append(int(ti))
                assigned_dets.append(int(di))
        return assigned_tracks, assigned_dets
