"""The demo's live Track P chain, as a `stream.radar_source.RadarTargetSource`.

This is the honest version of the Radar Simulation tab: instead of reading five scripted
targets out of a JSON file, it runs the project's own chain once per scan and takes the
target list from the TRACKER's output. The call order is copied from `eval.e1.run_scenario`
(E1's measured chain), so every E1 number applies to what the tab shows:

    generate_scenario(i, set_cfg) -> render_radar_frame(scenario, t_local, rng, radar, scan)
      -> radar_frame_to_plots_with_stages(frame, chain_cfg) -> tracker.update(plots, t_s)
      -> forecast_cv(track, horizons, noise) -> engine.assess(forecast, volume, t_s)
      -> engine.prune(live_ids, t_s)

It lives in `eval/` because it owns scenario truth (CLAUDE.md rule 3). Truth never reaches
the wire: `snapshot()` reads only `Track`s, so no entity id and no truth class can leak.
`developer_view()` reports which scenario targets the chain found, and that IS a truth
channel -- it is confined to the collapsible developer section, exactly as in
`radar_scenario_source`.

Why the tab now raises alarms (ADR-010 amendment 2026-12-05): the owner asked for one, and
the operating point is **measured, not chosen** -- `configs/radar/demo_operating_point.json`
is frozen from `experiments/E1-radar-centre/` by the pre-registered selection rule, and the
loader refuses to start if the file is missing or was frozen on a different scenario
geometry. No threshold is hard-coded in this module.

Assumptions:
- [A] Scene rotation: a new `generate_scenario(i)` every `duration_s` (60 s). The scene
  index increases, so targets never ping-pong between two waypoints forever; the generator
  draws a fresh bearing, start range, family and target count per scene. Session time is
  single and monotonic (`RiskEngine` rejects time going backwards); at a scene change the
  old tracks are not matched by any plot, coast, and die on their own.
- [A] Class: NOTHING in this chain has a class opinion, so every target is reported
  `cls="unknown"`, `class_source="none"` and the alarm is class-agnostic -- a bird can
  raise it. That is the measured H3 nuisance problem (E1), not an oversight; the
  micro-Doppler classifier is Stage 2 of this work (ADR-011, not built).
- [A] Radar config is E1's (`range_max_m` 1000 m, full 360 deg, default sensitivity), NOT
  `DEMO_RADAR_CONFIG`: the demo calibration puts 20 dB at 500 m and loses a drone-RCS
  target beyond ~450 m, while the default puts 20 dB at 1000 m and holds it to 800 m
  (both measured, `docs/SCOPE-FENCE.md`).
- [A] Displayed range is the horizontal range `hypot(east, north)` of the track's state
  mean; the frame carries no elevation, so the tracker's z is weakly observed.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from airews.eval import dev_stage_view
from airews.eval.scan_rate import tracker_config
from airews.forecast.cv import CVProcessNoiseConfig, forecast_cv
from airews.frames.config import RadarRenderConfig
from airews.frames.render import render_radar_frame
from airews.imgproc import ImageProcChainConfig, radar_frame_to_plots_with_stages
from airews.risk.config import RiskConfig, TierConfig
from airews.risk.engine import RiskEngine
from airews.scenario.generate import ScenarioSetConfig, generate_scenario
from airews.stream.radar_source import (
    RadarAlarm,
    RadarGrid,
    RadarSnapshot,
    RadarTarget,
    RadarZone,
)
from airews.track.tracker import MultiTargetTracker
from contracts.truth import Scenario

REPO_ROOT = Path(__file__).resolve().parents[3]
OPERATING_POINT_PATH = REPO_ROOT / "configs" / "radar" / "demo_operating_point.json"
CLASS_MODEL_PATH = REPO_ROOT / "configs" / "radar" / "demo_class_model.json"
_REQUIRED_CLASS_KEYS = {
    "experiment_id",
    "arm",
    "min_observations",
    "scenario_set_hash",
    "measured",
}
DB_LO, DB_HI = -5.0, 35.0
# Stage images go out at the grid's own resolution (200 range x 360 azimuth cells) and the
# page scales them with `image-rendering: pixelated`. Upscaling them 2-3x server-side cost
# 700 kB per power image per scan (measured): noise does not compress, and at 2 scans/s that
# is both the websocket and the session recording. The power image is JPEG for the same
# reason; the masks are binary and stay lossless PNG.
_POWER_JPEG_QUALITY = 78
_TIER_LEVELS = ("advisory", "caution", "warning")
_REQUIRED_OP_KEYS = frozenset(
    {
        "experiment_id",
        "scenario_set_id",
        "scenario_set_hash",
        "p_raise",
        "p_clear",
        "k_raise",
        "tier_horizons_s",
        "measured",
        # Required since ADR-011 (2026-12-05), when a fourth entity class was added to the
        # generator. `scenario_set_hash` covers the config dataclass and NOT the kinematics
        # table, so a threshold measured before that change would have gone on being accepted
        # over different scenarios - the exact hole `generator_physics_hash` closes. It is
        # required rather than optional-if-present on purpose: a file without it was frozen
        # before the field existed, which means it was frozen on another generator.
        "generator_physics_hash",
    }
)


# The scan rate a frozen point was measured at. A file written before 2026-12-05 does not
# record it, and treating that as "unknown, carry on" is exactly the hole this constant closes:
# `scenario_set_hash` covers the geometry but NOT the scan rate, because
# `ScenarioSetConfig.config_hash()` hashes only scenario-set fields (scenario/generate.py).
# So a scan-rate change used to pass the guard silently - and it must not, because the
# hysteresis is counted in SCANS, not seconds (`k_raise`, `RiskConfig.m_clean`,
# `min_hold_scans`, and the tracker's `n_hits_to_confirm`). At 5 Hz the same counts mean 2.5x
# less wall-clock persistence, so the measured false-alert rate cannot transfer.
#
# 2.0 is not a guess: `experiments/E1-radar-centre/final.json` records `config.scan_hz = 2.0`,
# and that run produced the only operating point frozen without this key. [A]
_LEGACY_SCAN_HZ = 2.0


class OperatingPointError(RuntimeError):
    """The frozen operating point is missing, incomplete, or for another geometry/scan rate."""


def load_operating_point(path: Path = OPERATING_POINT_PATH) -> dict[str, Any]:
    """Read the frozen operating point. Never invents a default (SC5, CLAUDE.md rule 10)."""
    path = Path(path)
    if not path.is_file():
        raise OperatingPointError(
            f"no frozen operating point at {path}. The radar tab raises alarms only at a "
            "measured threshold: run experiments/E1-radar-centre and freeze one with "
            "experiments/E1-radar-centre/freeze_operating_point.py. Until then start the "
            "radar tab with source='scenario' (no alarms)."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if "generator_physics_hash" not in data:
        raise OperatingPointError(
            f"{path}: no `generator_physics_hash`. This file was frozen before that field "
            "existed (before ADR-011 added a fourth entity class), which means it was frozen "
            "on a different generator: the benign traffic its false-alert rate was measured on "
            "is not the traffic this source produces. Re-run E1 and re-freeze. Until then the "
            "radar tab runs with source='scenario' (no alarms) or in replay."
        )
    missing = _REQUIRED_OP_KEYS - set(data)
    if missing:
        raise OperatingPointError(f"{path}: missing keys {sorted(missing)}")
    if set(data["k_raise"]) != set(_TIER_LEVELS) or set(data["tier_horizons_s"]) != set(
        _TIER_LEVELS
    ):
        raise OperatingPointError(f"{path}: k_raise/tier_horizons_s must cover {_TIER_LEVELS}")
    return data


def generator_physics_hash() -> str:
    """A hash of the generator's per-class kinematics table.

    Why this exists next to `ScenarioSetConfig.config_hash()`: that hash covers the config
    *dataclass fields* (`asdict(self)`) and nothing else, so the table that decides how fast a
    drone flies and how high a manned aircraft cruises - `scenario.generate._CLASS_KINEMATICS`,
    a module constant - is **outside** it. Adding a class to the generator, or widening drone
    speed from 4-16 to 4-30 m/s, would change every scenario while leaving the set hash equal,
    and a frozen threshold or classifier would go on being accepted over different data.

    Scope, stated rather than implied: this covers the kinematics table only. The per-family
    class pools are written inline inside `generate_scenario`, so they are **not** hashed here,
    and `configs/radar/demo_operating_point.json` carries no such field at all (it was frozen
    before this existed). Closing both is recorded as debt, not done.
    """
    import hashlib
    import json as _json

    from airews.scenario.generate import _CLASS_KINEMATICS as CLASS_KINEMATICS

    payload = {
        k: [list(v) if isinstance(v, tuple) else v for v in vars(spec).values()]
        for k, spec in sorted(CLASS_KINEMATICS.items())
    }
    return hashlib.sha256(
        _json.dumps(payload, sort_keys=True, default=list).encode()
    ).hexdigest()


class ClassModelError(RuntimeError):
    """The frozen class model exists but cannot be used as written."""


def load_class_model(path: Path = CLASS_MODEL_PATH) -> dict[str, Any] | None:
    """The frozen class model, or None when there is none.

    Deliberately softer than `load_operating_point`, and the asymmetry is the point: a wrong
    or missing THRESHOLD silently invalidates the measured false-alert rate printed beside the
    alarm, so that file is mandatory. A missing CLASS MODEL only means fewer names on screen -
    the tab then behaves exactly as it did before 2026-12-05, every target `unknown`. What is
    never allowed is a name with no measurement behind it, which is why the file carries the
    experiment id and the scores the page prints, and why nothing here has a default model.
    """
    path = Path(path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = _REQUIRED_CLASS_KEYS - set(data)
    if missing:
        raise ClassModelError(f"{path}: missing keys {sorted(missing)}")
    if data["arm"] not in ("baseline", "logreg"):
        raise ClassModelError(f"{path}: unknown arm {data['arm']!r}")
    return data


def _build_classifier(model: dict[str, Any]) -> Any:
    """Turn the frozen file into a predictor. Only the arms the experiment actually scored."""
    from airews.classify.radar_online import OnlineRadarClassifier

    if model["arm"] == "baseline":
        from airews.classify.radar_kinematic import BaselineConfig, KinematicBaseline

        predictor: Any = KinematicBaseline(BaselineConfig(**model["baseline_config"]))
    else:
        # Covered since E-radar-class-v2 (2026-12-05), when a learned arm first won its
        # decision rule under a corrected bootstrap statistic:
        # tests/unit/test_radar_class_wiring.py::test_a_frozen_learned_arm_loads_and_names_targets
        from airews.classify.radar_online import FrozenLinearModel

        predictor = FrozenLinearModel.from_dict(model["linear_model"])
    return OnlineRadarClassifier(
        predictor,
        arm=str(model["arm"]),
        min_observations=int(model["min_observations"]),
        experiment_id=str(model["experiment_id"]),
    )


@dataclass(frozen=True)
class LiveRadarConfig:
    """Everything that decides what the live tab shows. Hashed into the session record."""

    seed: int = 20261205
    scan_hz: float = 5.0
    range_max_m: float = 1000.0
    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0)
    # [A] Same unmodelled acceleration E1 measured the curve with. The demo's old 5.0
    # m/s^2 put the 10 s forecast cloud at 250 m against a 60 m cylinder and drove every
    # Monte-Carlo p_event to 0 (measured 2026-12-05).
    sigma_a_mps2: float = 1.0
    mc_samples: int = 256
    mc_time_step_s: float = 0.5
    first_scene_index: int = 0
    scenarios: ScenarioSetConfig = field(
        default_factory=lambda: ScenarioSetConfig(
            set_id="P2-radar-centre-v1", volume_center_en_m=(0.0, 0.0)
        )
    )

    @property
    def scan_period_s(self) -> float:
        return 1.0 / self.scan_hz

    def radar(self) -> RadarRenderConfig:
        return RadarRenderConfig(
            radar_config_ref=self.scenarios.radar_config_ref, range_max_m=self.range_max_m
        )

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scenarios"] = asdict(self.scenarios)
        return d


def _risk_config(op: dict[str, Any], cfg: LiveRadarConfig) -> RiskConfig:
    """Build the engine config from the FROZEN file only; no literal lives here."""
    tiers = tuple(
        TierConfig(
            level,  # type: ignore[arg-type]
            horizon_s=float(op["tier_horizons_s"][level]),
            p_raise=float(op["p_raise"]),
            p_clear=float(op["p_clear"]),
            k_raise=int(op["k_raise"][level]),
        )
        for level in _TIER_LEVELS
    )
    # m_clean / min_hold_scans are also counted in scans. E1-radar-centre ran them at
    # RiskConfig's defaults (3, 3) and did not record them, so a file without the keys means
    # that run: 3 scans at its 2 Hz. Once re-frozen they come from the file like everything
    # else. [A]
    return RiskConfig(
        tiers=tiers,
        m_clean=int(op.get("m_clean", 3)),
        min_hold_scans=int(op.get("min_hold_scans", 3)),
        method="monte_carlo",
        n_samples=cfg.mc_samples,
        time_step_s=cfg.mc_time_step_s,
    )


class LiveRadarSource:
    """The Track P chain, one scan per `snapshot()` call, stateful and monotonic in time."""

    name = "Canlı Track P zinciri (simüle sahne -> CFAR -> izleyici -> kestirim -> risk)"
    is_simulation = True
    alarms_enabled = True
    # Replaced in __init__ when a frozen class model is present. The class-agnostic wording is
    # kept as the default because it is what is true without one.
    class_note = (
        "Sınıf algılanmıyor: bu zincir sınıf-bağımsızdır (G2'ye kadar), "
        "bu yüzden her hedef 'bilinmeyen' ve alarmı bir kuş da yükseltebilir."
    )

    def __init__(
        self,
        config: LiveRadarConfig | None = None,
        operating_point_path: Path = OPERATING_POINT_PATH,
        class_model_path: Path = CLASS_MODEL_PATH,
    ) -> None:
        self.cfg = config or LiveRadarConfig()
        self.operating_point = load_operating_point(operating_point_path)
        want = self.cfg.scenarios.config_hash()
        if self.operating_point["scenario_set_hash"] != want:
            raise OperatingPointError(
                "the frozen operating point was measured on a different scenario set: "
                f"file says {self.operating_point['scenario_set_hash'][:16]} "
                f"({self.operating_point['scenario_set_id']}), this source is "
                f"{want[:16]} ({self.cfg.scenarios.set_id}). A threshold does not "
                "transfer across geometries - re-run E1 for this set."
            )
        recorded = "scan_hz" in self.operating_point
        frozen_hz = float(self.operating_point["scan_hz"]) if recorded else _LEGACY_SCAN_HZ
        if frozen_hz != self.cfg.scan_hz:
            how = "file says" if recorded else "file records no scan_hz, so assumed"
            raise OperatingPointError(
                f"the frozen operating point was measured at a different scan rate: {how} "
                f"{frozen_hz} Hz, this source runs at {self.cfg.scan_hz} Hz. The hysteresis is "
                "counted in SCANS, not seconds (k_raise, RiskConfig.m_clean, min_hold_scans, "
                "and the tracker's n_hits_to_confirm), so the measured false-alert rate does "
                "not transfer - re-run E1 at this rate and re-freeze."
            )
        frozen_physics = self.operating_point["generator_physics_hash"]
        if frozen_physics != generator_physics_hash():
            raise OperatingPointError(
                "the frozen operating point was measured against a different generator "
                f"kinematics table: file says {frozen_physics[:16]}, this build is "
                f"{generator_physics_hash()[:16]}. An entity class was added or a "
                "speed/altitude range changed, so the benign traffic the false-alert rate was "
                "measured on is not the traffic this source generates - re-run E1 and re-freeze "
                "(experiments/E1-radar-heli/PREREGISTRATION.md is the current example). Until "
                "then the radar tab runs with source='scenario' (no alarms) or in replay."
            )
        self.operating_point_scan_hz = frozen_hz
        self.scan_period_s = self.cfg.scan_period_s
        self.grid = RadarGrid(
            range_max_m=self.cfg.range_max_m,
            azimuth_min_deg=math.degrees(self.cfg.radar().azimuth_min_rad),
            azimuth_max_deg=math.degrees(self.cfg.radar().azimuth_max_rad),
        )
        volume = self.cfg.scenarios.protected_volume()
        self.zone = RadarZone(
            center_e_m=volume.center_en_m[0],
            center_n_m=volume.center_en_m[1],
            radius_m=volume.radius_m,
        )
        self._volume = volume
        self._radar = self.cfg.radar()
        self._chain = ImageProcChainConfig()
        self._tracker = MultiTargetTracker(
            rng=np.random.default_rng([self.cfg.seed, 0xA1]),
            config=tracker_config(self.cfg.scan_hz),
        )
        self._engine = RiskEngine(
            config=_risk_config(self.operating_point, self.cfg),
            rng=np.random.default_rng([self.cfg.seed, 0xB2]),
        )
        self._noise = CVProcessNoiseConfig(sigma_a_mps2=self.cfg.sigma_a_mps2)

        # ---- naming the targets (E-radar-class-v1). Display only; see rule 7 below.
        self.class_model = load_class_model(class_model_path)
        self._classifier: Any = None
        if self.class_model is not None:
            if self.class_model["scenario_set_hash"] != want:
                raise ClassModelError(
                    "the frozen class model was measured on a different scenario set: file "
                    f"says {self.class_model['scenario_set_hash'][:16]}, this source is "
                    f"{want[:16]}. Two of its features are geometric (range_mean_m, "
                    "age_scans), so the measured macro-F1 does not transfer - re-run "
                    "experiments/E-radar-class-v1 for this set."
                )
            frozen_physics = self.class_model.get("generator_physics_hash")
            if frozen_physics is not None and frozen_physics != generator_physics_hash():
                raise ClassModelError(
                    "the frozen class model was measured against a different generator "
                    f"kinematics table: file says {frozen_physics[:16]}, this build is "
                    f"{generator_physics_hash()[:16]}. A class was added or a speed/altitude "
                    "range changed, so the scenarios are no longer the ones that were scored "
                    "- re-run experiments/E-radar-class-v1 and re-freeze. (A file frozen "
                    "before this field existed carries None and is accepted.)"
                )
            self._classifier = _build_classifier(self.class_model)
            m = self.class_model["measured"]
            classes = ", ".join(
                {"manned_aircraft": "uçak", "helicopter": "helikopter", "drone": "drone",
                 "bird": "kuş"}.get(c, c)
                for c in self.class_model.get("classes", ())
            )
            arm_tr = {
                "baseline": "kural-tabanlı",
                "logreg": "lojistik regresyon",
            }.get(self.class_model["arm"], self.class_model["arm"])
            self.class_note = (
                f"Sınıf, izleyici çıktısından beslenen ölçülmüş bir sınıflandırıcıdan geliyor "
                f"({arm_tr}, {self.class_model['experiment_id']}, "
                f"doğrulama macro-F1 {m['val_macro_f1']:.3f}). Sınıflar: {classes}. "
                "Helikopter ile uçak ayrımı yalnızca hıza ve 5 dB'lik RCS farkına dayanır — "
                "radarda rotor mikro-Doppler'i yok (ADR-011). Alarm sınıftan bağımsızdır: "
                "bir kuş da alarmı yükseltebilir."
            )
        self._last_t_s: float | None = None
        self._scene: tuple[int, Scenario] | None = None
        self._stages: Any = None
        self._axes: tuple[Any, Any] | None = None  # (range_axis_m, azimuth_axis_rad), dev view
        self._plots: tuple = ()
        self._scene_truth: list[tuple[str, float, float]] = []  # dev view only
        self._scene_id: str | None = None

    # ------------------------------------------------------------------ internals
    def _scenario_for(self, scene_index: int) -> Scenario:
        if self._scene is None or self._scene[0] != scene_index:
            scenario = generate_scenario(scene_index, self.cfg.scenarios)
            self._scene = (scene_index, scenario)
            self._scene_id = scenario.spec.scenario_id
        return self._scene[1]

    def _truth_positions(
        self, scenario: Scenario, t_local: float
    ) -> list[tuple[str, float, float]]:
        """(class, range_m, azimuth_deg) of every live entity. Developer section only."""
        out = []
        for e in scenario.entities:
            if t_local < e.t_s[0] or t_local > e.t_s[-1]:
                continue
            pos = [float(np.interp(t_local, e.t_s, e.states_enu[:, k])) for k in range(3)]
            out.append(
                (
                    e.entity_class,
                    float(math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)),
                    float(math.degrees(math.atan2(pos[0], pos[1]))),
                )
            )
        return out

    # -------------------------------------------------------------------- public
    def snapshot(self, t_s: float) -> RadarSnapshot:
        """Run ONE scan of the chain at session time `t_s` and report what it saw."""
        if self._last_t_s is not None and t_s < self._last_t_s:
            raise ValueError(
                f"session time must not go backwards ({t_s} after {self._last_t_s}): the "
                "risk engine's hysteresis and the tracker both require monotonic time"
            )
        self._last_t_s = t_s
        duration = self.cfg.scenarios.duration_s
        scene_offset = int(t_s // duration)
        scene_index = self.cfg.first_scene_index + scene_offset
        t_local = t_s - scene_offset * duration
        scenario = self._scenario_for(scene_index)
        scan_in_scene = int(round(t_local * self.cfg.scan_hz))

        rng = np.random.default_rng([self.cfg.seed, scene_index, scan_in_scene])
        frame = render_radar_frame(scenario, t_local, rng, self._radar, scan_in_scene)
        plots, stages = radar_frame_to_plots_with_stages(frame, self._chain)
        self._stages, self._plots = stages, plots
        # The frame's own axes, for the developer panel's axis labels. Display only.
        self._axes = (frame.range_axis_m, frame.azimuth_axis_rad)
        self._scene_truth = self._truth_positions(scenario, t_local)

        tracks = self._tracker.update(plots, t_s)
        # Only a plot seen on THIS scan carries SNR; a coasting scan has none. Identical to
        # `eval.radar_class_dataset.collect_scenario`, so the live features are computed the
        # same way as the ones the experiment scored.
        snr_of = {p.plot_id: float(p.snr_db) for p in plots}
        targets: list[RadarTarget] = []
        alarms: list[RadarAlarm] = []
        for tr in tracks:
            e, n = float(tr.state_mean[0]), float(tr.state_mean[1])
            ve, vn = float(tr.state_mean[3]), float(tr.state_mean[4])
            if tr.status != "tentative":
                cls, class_source, conf, n_obs = "unknown", "none", None, None
                if self._classifier is not None:
                    self._classifier.observe(
                        track_id=tr.track_id,
                        t_s=float(tr.t_s),
                        state_mean=tuple(float(v) for v in tr.state_mean),
                        hits=int(tr.hits),
                        age_scans=int(tr.age_scans),
                        snr_db=next(
                            (snr_of[pid] for pid in reversed(tr.source_plot_ids) if pid in snr_of),
                            None,
                        ),
                    )
                    n_obs = self._classifier.n_obs(tr.track_id)
                    op = self._classifier.opinion(tr.track_id)
                    if op is not None:
                        # Detection gates classification, and so does evidence: until the track
                        # is as long as a training row was, it keeps its name to itself.
                        cls, class_source = op.cls, "kinematic"
                        conf, n_obs = op.confidence, op.n_obs
                targets.append(
                    RadarTarget(
                        no=tr.track_id,
                        cls=cls,  # type: ignore[arg-type]
                        class_source=class_source,  # type: ignore[arg-type]
                        class_confidence=conf,
                        class_n_obs=n_obs,
                        range_m=math.hypot(e, n),
                        azimuth_deg=math.degrees(math.atan2(e, n)),
                        speed_mps=math.hypot(ve, vn),
                        vx_mps=ve,
                        vy_mps=vn,
                        status=tr.status,
                    )
                )
                # Detection gates the forecast and the alarm: a tentative track is never
                # forecast and never alarms (the radar-side twin of T-6-13's empty-sky rule).
                fc = forecast_cv(tr, self.cfg.horizons_s, self._noise)
                assessment, _alert = self._engine.assess(fc, self._volume, t_s)
                if assessment.alert_level != "none":
                    tier = self._engine.config.tier(assessment.alert_level)
                    idx = list(assessment.horizons_s).index(tier.horizon_s)
                    tte = None
                    if assessment.tte_quantile_levels:
                        levels = list(assessment.tte_quantile_levels)
                        j = levels.index(0.5) if 0.5 in levels else len(levels) // 2
                        tte = float(assessment.tte_quantiles_s[j])
                    alarms.append(
                        RadarAlarm(
                            level=assessment.alert_level,  # type: ignore[arg-type]
                            target_no=tr.track_id,
                            range_m=math.hypot(e, n),
                            tte_s=tte,
                            p_event=float(assessment.p_event[idx]),
                            horizon_s=tier.horizon_s,
                            # The name is carried for the record, never consulted: the tiers,
                            # p_raise and the hysteresis above are the same for every class
                            # (CLAUDE.md rule 7, and the pre-registration's own fence). The
                            # measured 0.00 false alerts/h was frozen on a class-agnostic
                            # chain, and a class that fed this decision would void it.
                            cls=cls,  # type: ignore[arg-type]
                            class_source=class_source,  # type: ignore[arg-type]
                        )
                    )
        live_ids = [tr.track_id for tr in tracks]
        self._engine.prune(live_ids, t_s)
        if self._classifier is not None:
            self._classifier.prune(live_ids)
        return RadarSnapshot(
            t_s=t_s,
            targets=tuple(targets),
            alarms=tuple(alarms),
            scene_id=self._scene_id,
        )

    # ------------------------------------------------------------- developer view
    @staticmethod
    def _png(img_bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:  # pragma: no cover
            raise ValueError("png encode failed")
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _jpg(img_bgr: np.ndarray) -> str:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), _POWER_JPEG_QUALITY]
        ok, buf = cv2.imencode(".jpg", img_bgr, params)
        if not ok:  # pragma: no cover
            raise ValueError("jpeg encode failed")
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _view(arr2d: np.ndarray) -> np.ndarray:
        """(range, azimuth) array -> far range at the top, at the grid's own resolution."""
        return np.ascontiguousarray(np.flipud(arr2d))

    def _plot_cutouts(self, stages: Any, db: np.ndarray) -> dict[str, Any]:
        """One 21x21 window per plot, through the four stages. Display only.

        `db` is the already-computed dB image, so the power cutouts use the **same** fixed
        -5..35 dB window as the full-frame picture and brightness means the same thing in both.
        Plots are ordered by SNR and capped at `MAX_CUTOUT_PLOTS`, with the total reported, so
        a crowded scan cannot turn this panel into a hundred thumbnails at 5 Hz.
        """
        labels = dev_stage_view.surviving_labels(stages, self._chain.components.min_area_cells)
        cells = dev_stage_view.plot_cells(stages, labels)
        cfar = np.asarray(stages.cfar_mask) > 0
        opened = np.asarray(stages.opened_mask) > 0
        closed = np.asarray(stages.closed_mask) > 0
        n_r, n_a = cfar.shape

        # Plots, labels and cells line up one-to-one (see dev_stage_view.plot_cells); pair them
        # before sorting so a row's T-number, its window and its SNR cannot drift apart.
        paired = list(zip(self._plots, labels, cells, strict=True))
        paired.sort(key=lambda t: -float(t[0].snr_db))
        rows: list[dict[str, Any]] = []
        for i, (plot, _label, (r_c, a_c)) in enumerate(
            paired[: dev_stage_view.MAX_CUTOUT_PLOTS]
        ):
            r0, r1, r_clip = dev_stage_view.window_bounds(r_c, n_r)
            a0, a1, a_clip = dev_stage_view.window_bounds(a_c, n_a)
            win = (slice(r0, r1), slice(a0, a1))
            w_cfar, w_open, w_close = cfar[win], opened[win], closed[win]

            def cut(img_bgr: np.ndarray) -> str:
                return self._png(self._view(img_bgr))

            rows.append(
                {
                    "label": f"T{i + 1}",
                    "plot_id": int(plot.plot_id),
                    "range_m": round(float(plot.range_m), 1),
                    "azimuth_deg": round(
                        (math.degrees(plot.azimuth_rad) + 360.0) % 360.0, 1
                    ),
                    "snr_db": round(float(plot.snr_db), 1),
                    # The chain's own area for this component, not a count inside the window:
                    # a component larger than 21 cells would otherwise be under-reported.
                    "area_cells": int(plot.blob_area_cells),
                    "cell": [int(r_c), int(a_c)],
                    "window": {
                        "r0": int(r0),
                        "a0": int(a0),
                        "h": int(r1 - r0),
                        "w": int(a1 - a0),
                        "clipped": bool(r_clip or a_clip),
                    },
                    "cutouts": {
                        # The dB cutout through the same colour map as the full frame.
                        "power": cut(
                            cv2.applyColorMap(
                                np.rint(
                                    np.clip(
                                        (db[win] - DB_LO) / (DB_HI - DB_LO) * 255.0, 0, 255
                                    )
                                ).astype(np.uint8),
                                cv2.COLORMAP_INFERNO,
                            )
                        ),
                        # CFAR is the baseline: compared with itself, so every flagged cell is
                        # white and the next two columns are read against it.
                        "cfar": cut(dev_stage_view.diff_image(w_cfar, w_cfar)),
                        "opened": cut(dev_stage_view.diff_image(w_cfar, w_open)),
                        "closed": cut(dev_stage_view.diff_image(w_open, w_close)),
                    },
                    "steps": {
                        "cfar": {
                            "kept": int(np.count_nonzero(w_cfar)),
                            "removed": 0,
                            "added": 0,
                        },
                        "opened": dev_stage_view.diff_counts(w_cfar, w_open),
                        "closed": dev_stage_view.diff_counts(w_open, w_close),
                    },
                }
            )

        axes = self._axes
        return {
            "rows": rows,
            "n_plots_total": len(self._plots),
            "eliminated_cfar_cells": dev_stage_view.eliminated_cfar_cells(stages, labels),
            "grid": (
                dev_stage_view.grid_info(axes[0], axes[1])
                if axes is not None
                else {"n_range": int(n_r), "n_azimuth": int(n_a)}
            ),
        }

    def developer_view(self, t_s: float) -> dict[str, Any] | None:
        """Stage images of the scan `snapshot()` just ran. Does NOT re-render the frame."""
        if self._stages is None:
            return None
        stages = self._stages
        power = np.asarray(stages.linear_power, dtype=np.float64)
        db = 10.0 * np.log10(np.maximum(power, 1e-6))
        gray = np.rint(np.clip((db - DB_LO) / (DB_HI - DB_LO) * 255.0, 0, 255)).astype(np.uint8)
        heat = cv2.applyColorMap(self._view(gray), cv2.COLORMAP_INFERNO)

        def mask_img(m: np.ndarray) -> str:
            g = self._view((np.asarray(m) > 0).astype(np.uint8) * 255)
            return self._png(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))

        plot_rows = self._plot_cutouts(stages, db)
        return {
            "note": (
                "Ekranda gördüğünüz karenin kendisi: aynı tarama render -> CA-CFAR -> "
                "morfoloji -> bileşen etiketleme zincirinden geçti."
            ),
            "scene_id": self._scene_id,
            "db_window": [DB_LO, DB_HI],
            "image_size": [heat.shape[1], heat.shape[0]],
            "images": {
                "power_db": self._jpg(heat),
                "cfar_mask": mask_img(stages.cfar_mask),
                "opened": mask_img(stages.opened_mask),
                "closed": mask_img(stages.closed_mask),
            },
            "plots": [
                {
                    "range_m": round(float(p.range_m), 1),
                    "azimuth_deg": round(math.degrees(p.azimuth_rad), 2),
                }
                for p in self._plots
            ],
            # The per-plot rows: a 21x21 window through the four stages, each column coloured
            # by what it changed. Display only - see `eval.dev_stage_view`.
            "plot_rows": plot_rows["rows"],
            "n_plots_total": plot_rows["n_plots_total"],
            "cutout_cells": dev_stage_view.CUTOUT_CELLS,
            "grid": plot_rows["grid"],
            # How much of what CFAR flagged never became a plot. Asked for separately because
            # it is the one number the mask pictures were being squinted at for.
            "eliminated_cfar_cells": plot_rows["eliminated_cfar_cells"],
            "num_components": int(stages.num_components),
            # Counts per stage, because the owner's complaint about the mask images was that
            # they are "random dots" - and they are: on a 200 x 360 grid a nominal 1e-4 CFAR
            # flags about 7 noise cells per scan, which is what the chain is designed to then
            # throw away. A number is readable where 7 single pixels are not.
            "cells": {
                "total": int(np.asarray(stages.cfar_mask).size),
                "cfar": int(np.count_nonzero(np.asarray(stages.cfar_mask))),
                "opened": int(np.count_nonzero(np.asarray(stages.opened_mask))),
                "closed": int(np.count_nonzero(np.asarray(stages.closed_mask))),
            },
            "truth": [
                {"cls": c, "range_m": round(r, 1), "azimuth_deg": round(a, 2)}
                for c, r, a in self._scene_truth
            ],
        }
