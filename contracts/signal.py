"""Signal-side contracts: RawSegment (KTH) and SpectrogramSample.

Labels in these contracts are training labels. `classify/` may read them for
train and validation recordings only; real test labels are read only by
`eval-bench` (CLAUDE.md rules 3 and 11).

Assumptions:
- [A] KTH segment layout is 5 range cells x 256 azimuth samples (complex);
  the centre range cell is index 2 (0-based).
- [A] `azimuth_index_range` is half-open [start, stop); the KTH paper range
  54-203 inclusive is (54, 204).
- [A] `mixed_species` marks the seagull + black-headed gull mixture (ADR-002).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from contracts._base import Array, ContractModel, ProjectClass

KTH_RANGE_CELLS = 5
KTH_AZIMUTH_SAMPLES = 256
KTH_N_RECORDINGS = 130


class RawSegment(ContractModel):
    data: Array  # complex (5, 256)
    range_m: float = Field(ge=0)
    t_s: float
    edge_flag: bool
    raw_label: str
    mixed_species: bool = False
    recording_id: int = Field(ge=0, lt=KTH_N_RECORDINGS)
    segment_idx: int = Field(ge=0)
    paper_split: Literal[1, 2, 3] | None = None
    dataset_version: str

    @model_validator(mode="after")
    def _check(self) -> RawSegment:
        if self.data.shape != (KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES):
            raise ValueError(
                f"data must have shape ({KTH_RANGE_CELLS}, {KTH_AZIMUTH_SAMPLES})"
            )
        if not np.iscomplexobj(self.data):
            raise ValueError("data must be complex")
        return self


class SpectrogramSample(ContractModel):
    array: Array  # (doppler bins, time bins), float
    source: Literal["real_kth", "synthetic"]
    project_class: ProjectClass | None  # None for human / corner reflector (ADR-002)
    raw_label: str
    mixed_species: bool = False
    snr_db: float | None = None
    range_cells: tuple[int, ...] = Field(min_length=1)
    azimuth_index_range: tuple[int, int]
    stft_window: str
    stft_nperseg: int = Field(gt=0)
    stft_hop: int = Field(gt=0)
    normalization: str
    radar_params: dict[str, Any]
    simulator_params: dict[str, Any] | None = None
    recording_id: int | None = Field(default=None, ge=0, lt=KTH_N_RECORDINGS)
    scenario_id: str | None = None

    @model_validator(mode="after")
    def _check(self) -> SpectrogramSample:
        if self.array.ndim != 2 or not np.issubdtype(self.array.dtype, np.floating):
            raise ValueError("array must be a 2-D float array")
        start, stop = self.azimuth_index_range
        if not 0 <= start < stop:
            raise ValueError("azimuth_index_range must satisfy 0 <= start < stop")
        if self.stft_hop > self.stft_nperseg:
            raise ValueError("stft_hop must not exceed stft_nperseg")
        if self.source == "real_kth":
            if self.recording_id is None or self.scenario_id is not None:
                raise ValueError("real_kth needs recording_id and no scenario_id")
            if stop > KTH_AZIMUTH_SAMPLES:
                raise ValueError("azimuth_index_range beyond 256 samples")
            if any(not 0 <= c < KTH_RANGE_CELLS for c in self.range_cells):
                raise ValueError("range_cells must lie in 0..4 for KTH")
            if self.simulator_params is not None:
                raise ValueError("real_kth must not carry simulator_params")
        else:
            if self.scenario_id is None or self.recording_id is not None:
                raise ValueError("synthetic needs scenario_id and no recording_id")
            if self.simulator_params is None:
                raise ValueError("synthetic needs simulator_params")
        return self
