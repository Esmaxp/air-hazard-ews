"""Deterministic scenario generator for Track P (ROADMAP 8.2 families S1-S4, Step 1).

One call to `generate_set(config)` returns the same scenarios for the same config, because
every scenario draws from `numpy.random.SeedSequence(config.seed, spawn_key=(index,))` and no
global seed is touched (CLAUDE.md rule 5). Truth is produced here and nowhere else; the H1
labels are taken from `scenario.hazards.first_intrusion_time_s`, the project's intrusion oracle,
so the label and the risk engine's target cannot drift apart.

Families built (ROADMAP 8.2):
- S1 benign mixed traffic: 2-4 entities (manned aircraft / bird / drone) that never enter the
  protected volume. This is the false-alert measurement set.
- S2 drone transit outside the volume, straight or gently turning.
- S3 drone loiter / hover / stop-and-go. May or may not intrude (the oracle decides).
- S4 drone intrusion with varied approach geometry. Always an H1 event.
S5-S8 are NOT built here (S5 is H2, out of Step 1; S6 approach-and-abort, S7 flocks and S8
degraded sensing are named in the roadmap and remain unbuilt - do not read their absence as
"no hard negatives exist", read it as a gap).

Assumptions (all [A], and all visible in `ScenarioSetConfig` so an experiment records them):
- [A] Geometry is sized for the MEASURED limits of this project's radar sim, not for realism:
  a drone-RCS target is lost beyond about 450 m (`docs/SCOPE-FENCE.md`). The protected volume
  therefore sits close to the radar (default centre 150 m north, radius 60 m), so an approach
  has ~200 m of detectable run before the boundary - about 25 s at 8 m/s, which is what a
  20 s lead-time claim needs to be measurable at all.
- [A] Kinematics: horizontal heading turns at a bounded rate, speed changes at a bounded
  acceleration, vertical speed is commanded directly. No wind, no attitude, no rotor dynamics.
- [A] Speeds and altitudes per class are flat ranges (see `_CLASS_KINEMATICS`), not fitted to
  any dataset.
- [A] Non-intruding entities are built with a geometric margin and then CHECKED with the
  oracle; a scenario that still intrudes is re-drawn up to `_MAX_REDRAWS` times and otherwise
  raises, so a silent label error is impossible.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from airews.scenario.hazards import first_intrusion_time_s
from contracts.scenario import ProtectedVolume, ScenarioSpec
from contracts.truth import EntityTruth, HazardEvent, Scenario

FAMILIES: tuple[str, ...] = ("S1", "S2", "S3", "S4")
_MAX_REDRAWS = 40


@dataclass(frozen=True)
class ClassKinematics:
    """Flat [A] ranges per entity class: speed (m/s), altitude (m), start range (m)."""

    speed_mps: tuple[float, float]
    altitude_m: tuple[float, float]
    start_range_m: tuple[float, float]
    max_accel_mps2: float
    max_turn_rate_deg_s: float


_CLASS_KINEMATICS: dict[str, ClassKinematics] = {
    # Start ranges stay inside the measured detection reach of each RCS class so that a miss
    # is a chain failure, not a geometry choice: drone-RCS fades by ~450 m, bird-RCS sooner.
    "drone": ClassKinematics((4.0, 16.0), (20.0, 120.0), (300.0, 430.0), 3.0, 40.0),
    "bird": ClassKinematics((5.0, 15.0), (10.0, 90.0), (120.0, 330.0), 4.0, 90.0),
    "manned_aircraft": ClassKinematics((60.0, 120.0), (200.0, 420.0), (400.0, 580.0), 2.0, 6.0),
    # [A] helicopter, added 2026-12-05 (ADR-011). Every number is an assumption from published
    # civil rotorcraft figures, not a measurement: cruise 25-75 m/s (90-270 km/h, which spans a
    # light helicopter to a fast medium one), 80-300 m AGL, turn rate well above a fixed wing's
    # and below a drone's. The speed range **deliberately overlaps** manned_aircraft's lower end,
    # because that overlap is the real problem and hiding it in the generator would manufacture a
    # separation the radar cannot make.
    "helicopter": ClassKinematics((25.0, 75.0), (80.0, 300.0), (350.0, 560.0), 3.0, 25.0),
}


@dataclass(frozen=True)
class ScenarioSetConfig:
    """Everything that decides the scenario set. Hashed into every experiment record (SC5)."""

    set_id: str = "P1-v1"
    seed: int = 20261205
    n_scenarios: int = 200
    duration_s: float = 60.0
    truth_dt_s: float = 0.1
    families: tuple[str, ...] = FAMILIES
    family_weights: tuple[float, ...] = (0.3, 0.2, 0.2, 0.3)
    volume_center_en_m: tuple[float, float] = (0.0, 150.0)
    volume_radius_m: float = 60.0
    volume_z_min_m: float = 0.0
    volume_z_max_m: float = 150.0
    volume_margin_m: float = 25.0  # [A] clearance demanded of every non-intruding entity
    radar_config_ref: str = "sim/radar_e1"

    def __post_init__(self) -> None:
        if len(self.families) != len(self.family_weights):
            raise ValueError("families and family_weights must have the same length")
        if not set(self.families) <= set(FAMILIES):
            raise ValueError(f"unknown family in {self.families}")
        if abs(sum(self.family_weights) - 1.0) > 1e-9:
            raise ValueError("family_weights must sum to 1")

    def protected_volume(self) -> ProtectedVolume:
        return ProtectedVolume(
            volume_id="PV1",
            kind="cylinder",
            z_min_m=self.volume_z_min_m,
            z_max_m=self.volume_z_max_m,
            center_en_m=self.volume_center_en_m,
            radius_m=self.volume_radius_m,
        )

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class _Flight:
    """A trajectory under construction: position/velocity integrated step by step."""

    pos: np.ndarray
    vel: np.ndarray
    states: list[np.ndarray] = field(default_factory=list)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else np.array([0.0, 1.0, 0.0])


def _steer(vel: np.ndarray, desired: np.ndarray, dt: float, k: ClassKinematics) -> np.ndarray:
    """Turn the horizontal heading and change speed, both rate-limited; z speed is free [A]."""
    max_turn = math.radians(k.max_turn_rate_deg_s) * dt
    cur_h, des_h = vel[:2], desired[:2]
    cur_speed, des_speed = float(np.linalg.norm(cur_h)), float(np.linalg.norm(des_h))
    if cur_speed < 1e-6:
        heading = math.atan2(des_h[1], des_h[0]) if des_speed > 1e-6 else 0.0
    else:
        cur_a = math.atan2(cur_h[1], cur_h[0])
        des_a = math.atan2(des_h[1], des_h[0]) if des_speed > 1e-6 else cur_a
        delta = (des_a - cur_a + math.pi) % (2 * math.pi) - math.pi
        heading = cur_a + max(-max_turn, min(max_turn, delta))
    dv = max(-k.max_accel_mps2 * dt, min(k.max_accel_mps2 * dt, des_speed - cur_speed))
    speed = max(0.0, cur_speed + dv)
    vz = float(np.clip(desired[2], vel[2] - k.max_accel_mps2 * dt, vel[2] + k.max_accel_mps2 * dt))
    return np.array([speed * math.cos(heading), speed * math.sin(heading), vz])


def _integrate(p0, v0, command, n: int, dt: float, k: ClassKinematics) -> np.ndarray:
    """Run `command(i, t, pos, vel) -> desired velocity` for `n` steps; return (n, 6) states."""
    pos, vel = np.asarray(p0, float).copy(), np.asarray(v0, float).copy()
    out = np.empty((n, 6))
    for i in range(n):
        t = i * dt
        out[i, :3], out[i, 3:] = pos, vel
        vel = _steer(vel, command(i, t, pos, vel), dt, k)
        pos = pos + vel * dt
    return out


def _start_position(rng: np.random.Generator, k: ClassKinematics, bearing_rad: float) -> np.ndarray:
    r = float(rng.uniform(*k.start_range_m))
    z = float(rng.uniform(*k.altitude_m))
    horizontal = math.sqrt(max(r * r - z * z, 1.0))
    return np.array([horizontal * math.sin(bearing_rad), horizontal * math.cos(bearing_rad), z])


def _entity(
    entity_id: str, cls: str, motion: str, params: dict, t_s: np.ndarray, states: np.ndarray
) -> EntityTruth:
    return EntityTruth(
        entity_id=entity_id,
        entity_class=cls,
        motion_model=motion,
        parameters=params,
        t_s=t_s,
        states_enu=states,
    )


def _closest_horizontal_distance(states: np.ndarray, centre: tuple[float, float]) -> float:
    d = np.hypot(states[:, 0] - centre[0], states[:, 1] - centre[1])
    return float(d.min())


def _transit_entity(
    rng: np.random.Generator,
    cfg: ScenarioSetConfig,
    cls: str,
    n: int,
    t_s: np.ndarray,
    entity_id: str,
    *,
    must_clear: bool,
) -> EntityTruth:
    """A straight-or-gently-turning pass. `must_clear` keeps it outside volume + margin."""
    k = _CLASS_KINEMATICS[cls]
    centre = cfg.volume_center_en_m
    clearance = cfg.volume_radius_m + cfg.volume_margin_m
    for _ in range(_MAX_REDRAWS):
        bearing = float(rng.uniform(-math.pi, math.pi))
        p0 = _start_position(rng, k, bearing)
        speed = float(rng.uniform(*k.speed_mps))
        # Aim at a point offset from the volume centre; a large offset passes wide.
        offset_dir = float(rng.uniform(-math.pi, math.pi))
        offset_m = float(rng.uniform(clearance * 1.4, clearance * 4.0)) if must_clear else 0.0
        aim = np.array(
            [
                centre[0] + offset_m * math.cos(offset_dir),
                centre[1] + offset_m * math.sin(offset_dir),
                float(rng.uniform(*k.altitude_m)),
            ]
        )
        direction = _unit(aim - p0)
        v0 = direction * speed
        turn = float(rng.uniform(-0.3, 0.3))  # [A] gentle constant turn, rad over the whole run

        def command(i, t, pos, vel, _d=direction, _s=speed, _turn=turn, _dur=cfg.duration_s):
            a = _turn * (t / _dur)
            c, s = math.cos(a), math.sin(a)
            return np.array([c * _d[0] - s * _d[1], s * _d[0] + c * _d[1], _d[2]]) * _s

        states = _integrate(p0, v0, command, n, cfg.truth_dt_s, k)
        if not must_clear or _closest_horizontal_distance(states, centre) > clearance:
            return _entity(
                entity_id, cls, "transit_cv_gentle_turn", {"speed_mps": speed}, t_s, states
            )
    raise RuntimeError(f"could not place a clearing {cls} transit after {_MAX_REDRAWS} draws")


def _intrusion_entity(
    rng: np.random.Generator, cfg: ScenarioSetConfig, n: int, t_s: np.ndarray, entity_id: str
) -> EntityTruth:
    """A drone that flies into the volume; the approach bearing and speed vary."""
    k = _CLASS_KINEMATICS["drone"]
    centre = cfg.volume_center_en_m
    target = np.array(
        [
            centre[0] + float(rng.uniform(-0.4, 0.4)) * cfg.volume_radius_m,
            centre[1] + float(rng.uniform(-0.4, 0.4)) * cfg.volume_radius_m,
            float(rng.uniform(cfg.volume_z_min_m + 20.0, cfg.volume_z_max_m - 20.0)),
        ]
    )
    # [A] The start follows from the approach, not the other way round: pick how long the run-in
    # should take and how fast the drone flies, and the start distance is their product. Drawing
    # a start range first and solving for speed cannot work - a 430 m start reached in 10 s needs
    # 43 m/s, and clamping that to a drone's 16 m/s silently produces a drone that never arrives
    # (it did, for every S4 scenario of a 12 s run, until this was fixed on 2026-12-05).
    earliest_s = min(25.0, 0.4 * cfg.duration_s)
    latest_s = max(earliest_s + 1e-3, min(50.0, 0.8 * cfg.duration_s))
    approach_s = float(rng.uniform(earliest_s, latest_s))
    speed = float(rng.uniform(4.0, 12.0))
    bearing = float(rng.uniform(-math.pi, math.pi))
    z0 = float(rng.uniform(*k.altitude_m))
    horizontal_m = speed * approach_s
    p0 = np.array(
        [
            target[0] + horizontal_m * math.sin(bearing),
            target[1] + horizontal_m * math.cos(bearing),
            z0,
        ]
    )
    # Keep the start inside the band where a drone-RCS target is detectable at all; if the
    # product overshoots it, move the start in (the drone then arrives sooner than approach_s).
    slant_m = float(np.linalg.norm(p0))
    if slant_m > k.start_range_m[1]:
        scale = max(
            (cfg.volume_radius_m + 20.0) / max(horizontal_m, 1e-6),
            k.start_range_m[1] / slant_m,
        )
        p0 = (
            np.array([target[0], target[1], 0.0])
            + (p0 - np.array([target[0], target[1], 0.0])) * scale
        )
        p0[2] = z0
    v0 = _unit(target - p0) * speed

    def command(i, t, pos, vel, _t=target, _s=speed):
        return _unit(_t - pos) * _s

    states = _integrate(p0, v0, command, n, cfg.truth_dt_s, k)
    return _entity(
        entity_id,
        "drone",
        "direct_approach",
        {"speed_mps": speed, "approach_s": approach_s},
        t_s,
        states,
    )


def _loiter_entity(
    rng: np.random.Generator, cfg: ScenarioSetConfig, n: int, t_s: np.ndarray, entity_id: str
) -> EntityTruth:
    """Hover with jitter and stop-and-go legs; may or may not end up inside the volume."""
    k = _CLASS_KINEMATICS["drone"]
    centre = cfg.volume_center_en_m
    bearing = float(rng.uniform(-math.pi, math.pi))
    p0 = _start_position(rng, k, bearing)
    anchor = np.array(
        [
            centre[0] + float(rng.uniform(-3.0, 3.0)) * cfg.volume_radius_m,
            centre[1] + float(rng.uniform(-3.0, 3.0)) * cfg.volume_radius_m,
            float(rng.uniform(*k.altitude_m)),
        ]
    )
    speed = float(rng.uniform(4.0, 10.0))
    leg_s = float(rng.uniform(6.0, 15.0))  # [A] stop-and-go period
    jitter = rng.normal(0.0, 0.6, size=(n, 3))  # [A] hover jitter, m/s, drawn once (determinism)
    jitter[:, 2] *= 0.3
    v0 = _unit(anchor - p0) * speed

    def command(i, t, pos, vel, _a=anchor, _s=speed, _leg=leg_s, _j=jitter):
        moving = (t % (2 * _leg)) < _leg
        to_anchor = _a - pos
        dist = float(np.linalg.norm(to_anchor))
        if moving and dist > 5.0:
            return _unit(to_anchor) * _s
        return _j[i]

    states = _integrate(p0, v0, command, n, cfg.truth_dt_s, k)
    return _entity(
        entity_id, "drone", "loiter_stop_and_go", {"speed_mps": speed, "leg_s": leg_s}, t_s, states
    )


def generate_scenario(index: int, cfg: ScenarioSetConfig) -> Scenario:
    """Scenario `index` of the set. Same config and index always give the same scenario."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=cfg.seed, spawn_key=(index,)))
    family = str(rng.choice(np.array(cfg.families), p=np.array(cfg.family_weights)))
    n = int(round(cfg.duration_s / cfg.truth_dt_s))
    t_s = np.arange(n) * cfg.truth_dt_s
    volume = cfg.protected_volume()
    scenario_id = f"{cfg.set_id}-{index:04d}"
    entities: list[EntityTruth] = []

    if family == "S1":
        pool = ["manned_aircraft", "helicopter", "bird", "drone"]
        classes = list(rng.choice(pool, size=int(rng.integers(2, 5))))
        for j, cls in enumerate(classes):
            entities.append(_transit_entity(rng, cfg, cls, n, t_s, f"e{j}", must_clear=True))
    elif family == "S2":
        entities.append(_transit_entity(rng, cfg, "drone", n, t_s, "e0", must_clear=True))
        if rng.random() < 0.4:
            entities.append(_transit_entity(rng, cfg, "bird", n, t_s, "e1", must_clear=True))
    elif family == "S3":
        entities.append(_loiter_entity(rng, cfg, n, t_s, "e0"))
    else:  # S4
        entities.append(_intrusion_entity(rng, cfg, n, t_s, "e0"))
        if rng.random() < 0.5:
            entities.append(_transit_entity(rng, cfg, "bird", n, t_s, "e1", must_clear=True))

    # H1 labels come from the project's oracle, for drones only (ADR-008: a bird in the volume
    # is an H4 advisory, not an H1 intrusion, and H4 is not built).
    events: list[HazardEvent] = []
    for e in entities:
        if e.entity_class != "drone":
            continue
        t_event = first_intrusion_time_s(e, volume)
        if t_event is not None:
            events.append(
                HazardEvent(
                    hazard_type="H1",
                    entity_ids=(e.entity_id,),
                    t_event_s=t_event,
                    volume_id=volume.volume_id,
                )
            )
    if family in ("S1", "S2") and events:
        raise RuntimeError(f"{scenario_id}: family {family} must not produce an H1 event")
    if family == "S4" and not events:
        raise RuntimeError(f"{scenario_id}: family S4 produced no H1 event")

    spec = ScenarioSpec(
        scenario_id=scenario_id,
        seed=cfg.seed,
        family=family,
        duration_s=cfg.duration_s,
        radar_config_ref=cfg.radar_config_ref,
        protected_volumes=(volume,),
    )
    return Scenario(spec=spec, entities=tuple(entities), hazard_events=tuple(events))


def generate_set(cfg: ScenarioSetConfig | None = None) -> tuple[Scenario, ...]:
    cfg = cfg or ScenarioSetConfig()
    return tuple(generate_scenario(i, cfg) for i in range(cfg.n_scenarios))
