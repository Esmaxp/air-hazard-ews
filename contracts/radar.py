"""Radar-side contracts: RadarFrame, Plot, Track. None of them carries truth.

Assumptions:
- [A] RadarFrame image axes are (range, azimuth); both axes strictly increasing.
- [A] Plot ids are unique within a scenario run so tracks can reference them.
- [A] Class likelihoods and posteriors are dicts over the classifier classes
  (ADR-002); they are estimates, never truth labels.
"""

from __future__ import annotations

from typing import Literal, final

import numpy as np
from pydantic import Field, field_validator, model_validator

from contracts._base import (
    STATE_DIM,
    Array,
    ContractModel,
    ProjectClass,
    check_azimuth,
    check_covariance,
    check_elevation,
    check_probabilities,
)


@final
class RadarFrame(ContractModel):
    scan_id: int = Field(ge=0)
    t_s: float
    image: Array  # (n_range, n_azimuth), float
    scale: Literal["linear_power", "db"]
    range_axis_m: Array
    azimuth_axis_rad: Array
    range_cell_m: float = Field(gt=0)
    azimuth_cell_rad: float = Field(gt=0)
    noise_floor: float  # same scale as image
    radar_config_ref: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        # ADR-004 amendment (qa-reviewer T-0-04 F-02): a subclass could add
        # truth fields and still pass every firewall check at a boundary
        # typed `RadarFrame`. Block subclassing outright.
        raise TypeError(
            "RadarFrame is a truth-firewall boundary (ADR-004) and must not be subclassed"
        )

    @model_validator(mode="after")
    def _check(self) -> RadarFrame:
        if self.image.ndim != 2:
            raise ValueError("image must be 2-D (range, azimuth)")
        if not np.issubdtype(self.image.dtype, np.floating):
            raise ValueError("image dtype must be floating point")
        n_r, n_a = self.image.shape
        if self.range_axis_m.shape != (n_r,) or self.azimuth_axis_rad.shape != (n_a,):
            raise ValueError("axis lengths must match image shape")
        for name, axis in (("range", self.range_axis_m), ("azimuth", self.azimuth_axis_rad)):
            if axis.size > 1 and np.any(np.diff(axis) <= 0):
                raise ValueError(f"{name} axis must be strictly increasing")
        if np.any(self.range_axis_m < 0):
            raise ValueError("range axis must be non-negative")
        if np.any(np.abs(self.azimuth_axis_rad) > np.pi):
            raise ValueError("azimuth axis outside [-pi, pi]; degrees passed?")
        return self


@final
class Plot(ContractModel):
    plot_id: int = Field(ge=0)
    scan_id: int = Field(ge=0)
    t_s: float
    source: Literal["frame_chain", "plot_shortcut"]
    range_m: float = Field(ge=0)
    azimuth_rad: float
    elevation_rad: float | None = None
    range_rate_mps: float | None = None
    snr_db: float
    class_likelihood: dict[ProjectClass, float] | None = None
    blob_area_cells: int | None = Field(default=None, ge=1)
    blob_extent_cells: tuple[int, int] | None = None  # (range cells, azimuth cells)

    def __init_subclass__(cls, **kwargs: object) -> None:
        # ADR-004 amendment (qa-reviewer T-0-04 F-02): see RadarFrame.
        raise TypeError(
            "Plot is a truth-firewall boundary (ADR-004) and must not be subclassed"
        )

    @field_validator("azimuth_rad")
    @classmethod
    def _az(cls, v: float) -> float:
        return check_azimuth(v)

    @field_validator("elevation_rad")
    @classmethod
    def _el(cls, v: float | None) -> float | None:
        return None if v is None else check_elevation(v)

    @field_validator("class_likelihood")
    @classmethod
    def _cl(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return None if v is None else check_probabilities(v, "class_likelihood")


class Track(ContractModel):
    track_id: int = Field(ge=0)
    t_s: float
    state_mean: Array  # (6,) ENU [x, y, z, vx, vy, vz]
    state_cov: Array  # (6, 6)
    status: Literal["tentative", "confirmed", "coasting"]
    hits: int = Field(ge=0)
    misses: int = Field(ge=0)
    age_scans: int = Field(ge=0)
    class_posterior: dict[ProjectClass, float] | None = None
    source_plot_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Track:
        if self.state_mean.shape != (STATE_DIM,):
            raise ValueError(f"state_mean must have shape ({STATE_DIM},)")
        if not np.all(np.isfinite(self.state_mean)):
            raise ValueError("state_mean has non-finite values")
        check_covariance(self.state_cov, STATE_DIM, "state_cov")
        if self.class_posterior is not None:
            check_probabilities(self.class_posterior, "class_posterior")
        return self
