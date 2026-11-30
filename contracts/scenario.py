"""Public part of a scenario: what every module may know (no truth).

Producer: scenario-sim. Consumers: everyone. The truth part (entities, truth
states, hazard events) lives in `contracts.truth` (ADR-004).

Assumptions:
- [A] Protected volumes are vertical cylinders or polygon prisms in ENU metres.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from contracts._base import ContractModel


class ProtectedVolume(ContractModel):
    volume_id: str
    kind: Literal["cylinder", "polygon_prism"]
    z_min_m: float
    z_max_m: float
    # cylinder
    center_en_m: tuple[float, float] | None = None
    radius_m: float | None = Field(default=None, gt=0)
    # polygon prism: vertices (east, north) in order, at least 3
    polygon_en_m: tuple[tuple[float, float], ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> ProtectedVolume:
        if self.z_max_m <= self.z_min_m:
            raise ValueError("z_max_m must exceed z_min_m")
        if self.kind == "cylinder":
            if self.center_en_m is None or self.radius_m is None:
                raise ValueError("cylinder needs center_en_m and radius_m")
            if self.polygon_en_m is not None:
                raise ValueError("cylinder must not set polygon_en_m")
        else:
            if self.polygon_en_m is None or len(self.polygon_en_m) < 3:
                raise ValueError("polygon_prism needs at least 3 vertices")
            if self.center_en_m is not None or self.radius_m is not None:
                raise ValueError("polygon_prism must not set center_en_m or radius_m")
        return self


class ScenarioSpec(ContractModel):
    scenario_id: str
    seed: int = Field(ge=0)
    family: str  # S1-S8, or "video" for video-derived trajectories
    duration_s: float = Field(gt=0)
    radar_config_ref: str
    protected_volumes: tuple[ProtectedVolume, ...] = ()
