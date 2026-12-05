"""Scenario-driven SIMULATED radar source (implements `stream.radar_source.RadarTargetSource`).

Lives in `eval/` because it owns the scenario truth (CLAUDE.md rule 3): the demo shows
simulation truth only through this channel. The class of every target comes from the
scenario file, not from any detector (`class_source="scenario"`).

`developer_view` renders the same scenario through the project's own simulated radar frame
and CFAR + morphology + connected-component chain, so the developer section shows what that
chain does with these targets (it may miss some; its measured limits are in
docs/SCOPE-FENCE.md). The class -> RCS mapping is an [A] simplification.

Assumptions:
- [A] Targets ping-pong between two waypoints at constant speed (ENU, z = 0).
- [A] airplane -> manned_aircraft RCS, helicopter -> helicopter RCS (ADR-011),
  bird -> bird, drone/unknown -> drone.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from airews.frames import render_radar_frame
from airews.imgproc import ImageProcChainConfig, radar_frame_to_plots_with_stages
from airews.stream.chain2_radar import DEMO_RADAR_CONFIG as RC
from airews.stream.radar_source import RadarGrid, RadarSnapshot, RadarTarget
from contracts.scenario import ScenarioSpec
from contracts.truth import EntityTruth, Scenario

DEFAULT_SCENARIO = (
    Path(__file__).resolve().parents[3] / "configs" / "radar" / "sim_scenario_demo.json"
)
DB_LO, DB_HI = -5.0, 35.0
_RCS_CLASS = {
    "airplane": "manned_aircraft",
    "helicopter": "helicopter",  # its own RCS since ADR-011 (+5 dBsm against fixed-wing's +10)
    "bird": "bird",
    "drone": "drone",
    "unknown": "drone",
}
_IMG_SCALE_X, _IMG_SCALE_Y = 10, 4


def _enu(range_m: float, azimuth_deg: float) -> tuple[float, float]:
    a = math.radians(azimuth_deg)
    return range_m * math.sin(a), range_m * math.cos(a)


class _Path:
    """Ping-pong motion between two ENU waypoints at constant speed."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.no = int(spec["no"])
        self.cls = spec["cls"]
        self.a = np.array(_enu(*spec["a"]))
        self.b = np.array(_enu(*spec["b"]))
        self.speed = float(spec["speed_mps"])
        self.length = float(np.linalg.norm(self.b - self.a))
        self.direction = (self.b - self.a) / self.length

    def state(self, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        s = (self.speed * t_s) % (2.0 * self.length)
        forward = s <= self.length
        d = s if forward else 2.0 * self.length - s
        pos = self.a + self.direction * d
        vel = self.direction * self.speed * (1.0 if forward else -1.0)
        return pos, vel


class ScenarioRadarSource:
    name = "Simulated scenario (class stated by scenario)"
    is_simulation = True

    def __init__(self, scenario_path: Path = DEFAULT_SCENARIO, seed: int = 0) -> None:
        spec = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
        self._paths = [_Path(t) for t in spec["targets"]]
        self._seed = seed
        self.grid = RadarGrid(
            range_max_m=RC.range_max_m,
            azimuth_min_deg=math.degrees(RC.azimuth_min_rad),
            azimuth_max_deg=math.degrees(RC.azimuth_max_rad),
        )

    def snapshot(self, t_s: float) -> RadarSnapshot:
        out = []
        for p in self._paths:
            pos, vel = p.state(t_s)
            out.append(
                RadarTarget(
                    no=p.no,
                    cls=p.cls,
                    class_source="scenario",
                    range_m=float(math.hypot(pos[0], pos[1])),
                    azimuth_deg=float(math.degrees(math.atan2(pos[0], pos[1]))),
                    speed_mps=p.speed,
                    vx_mps=float(vel[0]),
                    vy_mps=float(vel[1]),
                )
            )
        return RadarSnapshot(t_s=t_s, targets=tuple(out))

    def _scenario_at(self, t_s: float) -> Scenario:
        spec = ScenarioSpec(
            scenario_id="radar_tab",
            seed=self._seed,
            family="S1",
            duration_s=10.0,
            radar_config_ref=RC.radar_config_ref,
        )
        ents = []
        for p in self._paths:
            pos, vel = p.state(t_s)
            states = np.array(
                [
                    [pos[0], pos[1], 0.0, vel[0], vel[1], 0.0],
                    [pos[0] + vel[0], pos[1] + vel[1], 0.0, vel[0], vel[1], 0.0],
                ]
            )
            ents.append(
                EntityTruth(
                    entity_id=f"t{p.no}",
                    entity_class=_RCS_CLASS[p.cls],
                    motion_model="cv",
                    t_s=np.array([0.0, 1.0]),
                    states_enu=states,
                )
            )
        return Scenario(spec=spec, entities=tuple(ents))

    @staticmethod
    def _png(img_bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:  # pragma: no cover
            raise ValueError("png encode failed")
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _view(arr2d: np.ndarray) -> np.ndarray:
        """(range, azimuth) array -> far range at the top, enlarged with nearest neighbour."""
        up = np.flipud(arr2d)
        return cv2.resize(
            up,
            (up.shape[1] * _IMG_SCALE_X, up.shape[0] * _IMG_SCALE_Y),
            interpolation=cv2.INTER_NEAREST,
        )

    def _found_by_chain(self, t_s: float, plots) -> dict[str, bool]:
        """Target no -> has the CFAR chain a plot within one grid cell of it? (eval-side truth)"""
        cell_r, cell_a = RC.range_cell_m, math.degrees(RC.azimuth_cell_rad)
        found = {}
        for tgt in self.snapshot(t_s).targets:
            found[str(tgt.no)] = any(
                abs(p.range_m - tgt.range_m) <= cell_r
                and abs(math.degrees(p.azimuth_rad) - tgt.azimuth_deg) <= cell_a
                for p in plots
            )
        return found

    def developer_view(self, t_s: float) -> dict[str, Any] | None:
        rng = np.random.default_rng(self._seed + int(t_s * 10))
        frame = render_radar_frame(self._scenario_at(t_s), 0.0, rng, RC, 0)
        plots, stages = radar_frame_to_plots_with_stages(frame, ImageProcChainConfig())
        power = np.asarray(stages.linear_power, dtype=np.float64)
        db = 10.0 * np.log10(np.maximum(power, 1e-6))
        gray = np.rint(np.clip((db - DB_LO) / (DB_HI - DB_LO) * 255.0, 0, 255)).astype(np.uint8)
        heat = cv2.applyColorMap(self._view(gray), cv2.COLORMAP_INFERNO)

        def mask_img(m: np.ndarray) -> str:
            g = self._view((np.asarray(m) > 0).astype(np.uint8) * 255)
            return self._png(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))

        return {
            "note": "Simulated radar frame of the same scenario through the project's CFAR chain.",
            "db_window": [DB_LO, DB_HI],
            "image_size": [heat.shape[1], heat.shape[0]],
            "images": {
                "power_db": self._png(heat),
                "cfar_mask": mask_img(stages.cfar_mask),
                "opened": mask_img(stages.opened_mask),
                "closed": mask_img(stages.closed_mask),
            },
            "plots": [
                {
                    "range_m": round(float(p.range_m), 1),
                    "azimuth_deg": round(math.degrees(p.azimuth_rad), 2),
                }
                for p in plots
            ],
            "num_components": int(stages.num_components),
            "found_by_chain": self._found_by_chain(t_s, plots),
        }
