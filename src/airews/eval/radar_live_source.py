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
    missing = _REQUIRED_OP_KEYS - set(data)
    if missing:
        raise OperatingPointError(f"{path}: missing keys {sorted(missing)}")
    if set(data["k_raise"]) != set(_TIER_LEVELS) or set(data["tier_horizons_s"]) != set(
        _TIER_LEVELS
    ):
        raise OperatingPointError(f"{path}: k_raise/tier_horizons_s must cover {_TIER_LEVELS}")
    return data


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
    class_note = (
        "Sınıf algılanmıyor: bu zincir sınıf-bağımsızdır (G2'ye kadar), "
        "bu yüzden her hedef 'bilinmeyen' ve alarmı bir kuş da yükseltebilir."
    )

    def __init__(
        self,
        config: LiveRadarConfig | None = None,
        operating_point_path: Path = OPERATING_POINT_PATH,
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
        self._last_t_s: float | None = None
        self._scene: tuple[int, Scenario] | None = None
        self._stages: Any = None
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
        self._scene_truth = self._truth_positions(scenario, t_local)

        tracks = self._tracker.update(plots, t_s)
        targets: list[RadarTarget] = []
        alarms: list[RadarAlarm] = []
        for tr in tracks:
            e, n = float(tr.state_mean[0]), float(tr.state_mean[1])
            ve, vn = float(tr.state_mean[3]), float(tr.state_mean[4])
            if tr.status != "tentative":
                targets.append(
                    RadarTarget(
                        no=tr.track_id,
                        cls="unknown",  # [A] class-agnostic chain, see class_note
                        class_source="none",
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
                            cls="unknown",
                            class_source="none",
                        )
                    )
        self._engine.prune([tr.track_id for tr in tracks], t_s)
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
            "num_components": int(stages.num_components),
            "truth": [
                {"cls": c, "range_m": round(r, 1), "azimuth_deg": round(a, 2)}
                for c, r, a in self._scene_truth
            ],
        }
