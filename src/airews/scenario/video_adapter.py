"""Video-to-scenario adapter (ADR-003 Section 4, ADR-005 Section 2,
ROADMAP.md Section 6.6 "radar-conversion mode").

Converts a pixel trajectory produced by the video front end (`signal-processing`,
`src/airews/video/`, not this package) into a `contracts.truth.Scenario` with
`family="video"` (the value `contracts/scenario.py` already reserves), so
`radar-sensor-sim` can render it exactly as it renders any other synthetic
scenario -- no special-casing needed on that side.

Chain this module sits in (ADR-005 Section 2):
    pixel trajectory + VisualClass  -->  THIS MODULE  -->  Scenario(family="video")
        --> radar-sensor-sim renders RadarFrame(s) --> ... --> Track P as usual.

IMPORTANT -- epistemic status of the output. This is NOT ground truth in the
normal synthetic-scenario sense. Every other `Scenario` this package builds
(S1-S8) encodes an exact trajectory the generator itself chose; by
construction it IS the ground truth. The ENU states this adapter writes into
`EntityTruth.states_enu` are instead an *estimate*, derived from three stacked
[A] assumptions that must all be shown on screen by the web demo (CLAUDE.md
rule 4, ADR-005 Section 4):
  1. a pinhole camera model (`camera.py`: FOV, resolution, position/bearing/
     elevation in ENU);
  2. a real-world target-size table keyed by `VisualClass`, from the video
     front end's own RGB classifier (ADR-005 Section 2's numbers: airplane
     ~35 m wingspan, helicopter ~12 m rotor span, drone ~0.5 m, bird ~0.3 m);
  3. finite-difference velocities computed from those estimated positions
     (no separate motion model -- there is nothing else to base a velocity
     on for a one-shot video trajectory).
Downstream code (`radar-sensor-sim`, `eval/`, `demo-web`) must not treat this
`Scenario`'s truth as more reliable than it is; `EntityTruth.motion_model` is
set to `"video_pinhole_estimate"` precisely so it is easy to detect and
special-case (e.g. exclude from any "ground truth accuracy" statistic that
assumes exact truth).

Contracts note (read before touching this file). This worktree's
`contracts/_base.py` / `contracts/video.py` still predate ADR-005 (contracts
v0.3.0 is landed on the lead's `main` working tree but not yet committed /
merged into this branch -- see docs/handoffs/T-1-02.md). `VisualClass` below
is therefore a *local* alias with the identical value set, not an import from
`contracts._base`. Once contracts v0.3.0 is merged into this branch, replace
the local alias with `from contracts._base import VisualClass` (one line) and
delete the alias; nothing else in this module needs to change, since the
value set and semantics are identical by construction.

No randomness: this is a deterministic geometric conversion. It does not take
a `numpy.random.Generator` (shared-rules.md rule 5 is about *stochastic*
functions; any randomness here already happened upstream, in the video
front end's detector/classifier).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from contracts._base import EntityClass
from contracts.scenario import ProtectedVolume, ScenarioSpec
from contracts.truth import EntityTruth, HazardEvent, Scenario

from airews.scenario.camera import CameraConfig, pinhole_range_m, pixel_to_enu
from airews.scenario.hazards import first_intrusion_time_s

# TODO(T-1-02 follow-up): replace with `from contracts._base import VisualClass`
# once contracts v0.3.0 (ADR-005) is merged into this branch. Same four values.
VisualClass = Literal["airplane", "helicopter", "drone", "bird"]

# [A] ADR-005 Section 2's real-world characteristic-size table, used by the
# pinhole range estimate (`camera.pinhole_range_m`). Shown on screen by the
# web demo per CLAUDE.md rule 4. Never hard-code a different number elsewhere;
# override via `target_size_table` instead of editing this dict.
DEFAULT_TARGET_SIZE_M: dict[VisualClass, float] = {
    "airplane": 35.0,  # [A] airliner wingspan
    "helicopter": 12.0,  # [A] rotor span
    "drone": 0.5,  # [A] small quadrotor, longest dimension
    "bird": 0.3,  # [A] wingspan, medium bird
}

# [A] ADR-005 Section 6 kill criterion: if the visual classifier is disabled
# or rejects, fall back to a single default target-size assumption (shown as
# [A] in the UI) rather than guessing a class. Defaults to the smallest
# (drone) size in the table, the most conservative choice for an early-warning
# system: a too-small size assumption under-estimates range, which keeps an
# unclassified object "closer" and so no less alerting than its true class
# would produce (never silently makes an unclassified object seem farther,
# i.e. safer, than it may be).
DEFAULT_FALLBACK_TARGET_SIZE_M: float = DEFAULT_TARGET_SIZE_M["drone"]

# [A] `contracts.truth.EntityClass` is only {"drone", "bird", "manned_aircraft"}
# -- no "airplane"/"helicopter" split and no "unknown" -- so both powered
# visual classes collapse onto `manned_aircraft` for the truth entity. This is
# a genuine information loss (airplane vs. helicopter is visible to the
# classifier but not representable in `EntityTruth.entity_class`); the visual
# class itself is preserved in full in `EntityTruth.parameters["visual_class"]`
# for anything downstream that wants it (e.g. a future EntityClass extension).
VISUAL_TO_ENTITY_CLASS: dict[VisualClass, EntityClass] = {
    "airplane": "manned_aircraft",
    "helicopter": "manned_aircraft",
    "drone": "drone",
    "bird": "bird",
}

# [A] entity_class used when visual_class is None (classifier disabled or
# rejected the detection); same conservative reasoning as the size fallback.
DEFAULT_FALLBACK_ENTITY_CLASS: EntityClass = "drone"

# [A] ROADMAP.md / docs/knowledge/scenario-sim.md: H1 is specifically a
# *drone* protected-volume intrusion. A video-derived entity only gets an
# automatic H1 label (see `label_h1` below) when its entity_class is drone.
H1_ENTITY_CLASSES: frozenset[EntityClass] = frozenset({"drone"})


@dataclass(frozen=True)
class PixelObservation:
    """One timestamped pixel observation of a single tracked video object.

    Deliberately a small, local type rather than `contracts.video.VideoDetection`:
    this adapter only needs centroid + bounding-box size + time, and keeping it
    decoupled from `signal-processing`'s contract means neither side has to
    agree on a shared per-frame schema (confidence, method_id, frame_idx, ...)
    that this module never uses. See `from_video_detection` below for the glue.

    [A] Apparent size for the pinhole range estimate (`apparent_size_px`) is
    `max(bbox_w_px, bbox_h_px)`, i.e. we assume the object's longest visible
    image dimension corresponds to the target's characteristic real-world size
    in `DEFAULT_TARGET_SIZE_M` (wingspan / rotor span / body length) --
    ignoring aspect and pose (e.g. a bird seen head-on looks far smaller than
    its wingspan, which over-estimates its range).
    """

    t_s: float
    centroid_x_px: float
    centroid_y_px: float
    bbox_w_px: float
    bbox_h_px: float

    def __post_init__(self) -> None:
        if self.t_s < 0:
            raise ValueError(f"t_s must be non-negative, got {self.t_s}")
        if self.bbox_w_px <= 0 or self.bbox_h_px <= 0:
            raise ValueError(
                f"bbox_w_px/bbox_h_px must be positive, got "
                f"{(self.bbox_w_px, self.bbox_h_px)}"
            )

    @property
    def apparent_size_px(self) -> float:
        return max(self.bbox_w_px, self.bbox_h_px)


def from_video_detection(detection: object) -> PixelObservation:
    """Build a `PixelObservation` from a `contracts.video.VideoDetection`-shaped
    object (duck-typed deliberately: accepts the real contract once
    `signal-processing` produces one, without this module importing
    `contracts.video` and coupling to its exact field set).

    Expects `.t_s`, `.centroid_xy_px` (tuple) and `.bbox_xywh_px` (x, y, w, h).
    """
    cx, cy = detection.centroid_xy_px
    _, _, w, h = detection.bbox_xywh_px
    return PixelObservation(t_s=detection.t_s, centroid_x_px=cx, centroid_y_px=cy,
                             bbox_w_px=w, bbox_h_px=h)


def _resolve_target_size_m(
    visual_class: VisualClass | None,
    target_size_table: Mapping[VisualClass, float] | None,
    fallback_target_size_m: float,
) -> float:
    table: dict[VisualClass, float] = dict(DEFAULT_TARGET_SIZE_M)
    if target_size_table is not None:
        table.update(target_size_table)
    if visual_class is None:
        return fallback_target_size_m
    if visual_class not in table:
        raise ValueError(
            f"visual_class {visual_class!r} has no entry in the target-size table "
            f"(known: {sorted(table)}); pass it via target_size_table"
        )
    return table[visual_class]


def _resolve_entity_class(
    visual_class: VisualClass | None, fallback_entity_class: EntityClass
) -> EntityClass:
    if visual_class is None:
        return fallback_entity_class
    return VISUAL_TO_ENTITY_CLASS.get(visual_class, fallback_entity_class)


def _finite_difference_velocities(t_s: np.ndarray, positions_enu: np.ndarray) -> np.ndarray:
    """[A] Velocity by finite differences of the pinhole-estimated positions:
    central difference at interior samples, forward/backward at the two ends.
    There is no independent velocity observation for a video-derived
    trajectory, so this is the only estimate available; it inherits (and
    amplifies, via the division by dt) all the range-estimate noise above.
    """
    n = positions_enu.shape[0]
    velocities = np.zeros_like(positions_enu)
    if n == 1:
        return velocities
    velocities[0] = (positions_enu[1] - positions_enu[0]) / (t_s[1] - t_s[0])
    velocities[-1] = (positions_enu[-1] - positions_enu[-2]) / (t_s[-1] - t_s[-2])
    for i in range(1, n - 1):
        velocities[i] = (positions_enu[i + 1] - positions_enu[i - 1]) / (t_s[i + 1] - t_s[i - 1])
    return velocities


def video_trajectory_to_scenario(
    observations: Sequence[PixelObservation],
    *,
    camera: CameraConfig,
    scenario_id: str,
    seed: int,
    radar_config_ref: str,
    visual_class: VisualClass | None,
    visual_class_confidence: float | None = None,
    entity_id: str = "video-0",
    target_size_table: Mapping[VisualClass, float] | None = None,
    fallback_target_size_m: float = DEFAULT_FALLBACK_TARGET_SIZE_M,
    fallback_entity_class: EntityClass = DEFAULT_FALLBACK_ENTITY_CLASS,
    protected_volumes: tuple[ProtectedVolume, ...] = (),
    duration_s: float | None = None,
    label_h1: bool = True,
) -> Scenario:
    """Build a `Scenario(family="video", ...)` from a video-derived pixel trajectory.

    Parameters
    ----------
    observations: time-ordered (strictly increasing `t_s`) pixel observations
        of one tracked object, as produced (after per-frame-to-track
        aggregation, which is `tracker`'s/`signal-processing`'s job, not this
        module's) by the video front end. At least one observation.
    camera: `CameraConfig`, every field [A] and explicit -- see `camera.py`.
    scenario_id, seed, radar_config_ref: `ScenarioSpec` fields; `seed` is
        carried through for logging/reproducibility only -- this function
        itself draws no random numbers (see module docstring).
    visual_class: the video front end's own RGB classifier decision for this
        track (ADR-005 Section 3), or `None` if disabled/rejected (ADR-005
        Section 6 kill criterion) -- see `fallback_target_size_m` and
        `fallback_entity_class` for what happens then.
    visual_class_confidence: carried through into `EntityTruth.parameters`
        for display only; not used in the geometry.
    target_size_table: override/extend `DEFAULT_TARGET_SIZE_M` (e.g. a
        different airliner assumption for a specific demo video); merged on
        top of the defaults, so you only need to pass the entries you change.
    protected_volumes: if given and the resolved `entity_class` is one of
        `H1_ENTITY_CLASSES` and `label_h1` is true, an H1 `HazardEvent` is
        computed by geometry (`hazards.first_intrusion_time_s`) against this
        *estimated* trajectory for every volume the entity enters.
    duration_s: `ScenarioSpec.duration_s`. Defaults to the last observation's
        `t_s`; must then be > 0 (pass it explicitly for a single observation
        at `t_s == 0`, since `ScenarioSpec` requires `duration_s > 0`).

    Returns
    -------
    A validated `contracts.truth.Scenario`. See the module docstring for why
    its truth is an *estimate*, not generator ground truth.
    """
    if len(observations) == 0:
        raise ValueError("observations must be non-empty")
    t_s_list = [obs.t_s for obs in observations]
    if any(b <= a for a, b in zip(t_s_list, t_s_list[1:], strict=False)):
        raise ValueError("observations must be strictly increasing in t_s")

    real_size_m = _resolve_target_size_m(visual_class, target_size_table, fallback_target_size_m)
    entity_class = _resolve_entity_class(visual_class, fallback_entity_class)

    positions_enu = np.empty((len(observations), 3), dtype=float)
    ranges_m = np.empty(len(observations), dtype=float)
    for i, obs in enumerate(observations):
        range_m = pinhole_range_m(obs.apparent_size_px, real_size_m, camera.focal_length_px)
        ranges_m[i] = range_m
        positions_enu[i] = pixel_to_enu(obs.centroid_x_px, obs.centroid_y_px, range_m, camera)

    t_s_arr = np.asarray(t_s_list, dtype=float)
    velocities_enu = _finite_difference_velocities(t_s_arr, positions_enu)
    states_enu = np.concatenate([positions_enu, velocities_enu], axis=1)

    entity = EntityTruth(
        entity_id=entity_id,
        entity_class=entity_class,
        motion_model="video_pinhole_estimate",
        parameters={
            "visual_class": visual_class,
            "visual_class_confidence": visual_class_confidence,
            "target_size_m": real_size_m,
            "camera_position_enu_m": list(camera.position_enu_m),
            "camera_bearing_rad": camera.bearing_rad,
            "camera_elevation_rad": camera.elevation_rad,
            "camera_horizontal_fov_rad": camera.horizontal_fov_rad,
            "camera_resolution_wh": list(camera.resolution_wh),
            "estimated_range_m": ranges_m.tolist(),
            "is_estimated_truth": True,
        },
        t_s=t_s_arr,
        states_enu=states_enu,
    )

    if duration_s is None:
        duration_s = float(t_s_arr[-1])
        if duration_s <= 0.0:
            raise ValueError(
                "cannot default duration_s from a single observation at t_s == 0; "
                "pass duration_s explicitly"
            )

    spec = ScenarioSpec(
        scenario_id=scenario_id,
        seed=seed,
        family="video",
        duration_s=duration_s,
        radar_config_ref=radar_config_ref,
        protected_volumes=protected_volumes,
    )

    hazard_events: tuple[HazardEvent, ...] = ()
    if label_h1 and protected_volumes and entity_class in H1_ENTITY_CLASSES:
        events = []
        for volume in protected_volumes:
            t_event = first_intrusion_time_s(entity, volume)
            if t_event is not None:
                events.append(
                    HazardEvent(
                        hazard_type="H1",
                        entity_ids=(entity_id,),
                        t_event_s=t_event,
                        volume_id=volume.volume_id,
                        geometry={"source": "video_pinhole_estimate"},
                    )
                )
        hazard_events = tuple(events)

    return Scenario(spec=spec, entities=(entity,), hazard_events=hazard_events)
