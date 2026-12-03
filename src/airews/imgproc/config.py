"""Configuration dataclasses for the radar-frame image-processing chain.

Everything that could be a magic number lives here, per CLAUDE.md rule
"config-driven parameters" (T-1-01 constraints): CFAR window sizes and Pfa,
morphology structuring elements, connected-component filtering.

Assumptions:
- [A] CFAR guard/training window half-widths are symmetric in each axis
  direction (same number of cells north/south of the cell under test as
  east/west); asymmetric windows are not supported this sprint.
- [A] Default morphology structuring elements: opening uses 4-connectivity
  (a "+" shape, `scipy.ndimage.generate_binary_structure(2, 1)`) to
  aggressively erase single-cell speckle; closing uses full 8-connectivity
  (`generate_binary_structure(2, 2)`) to more readily bridge a target whose
  return was split across a CFAR gap. Both are configurable per call.
- [A] Connected-component labelling defaults to scipy's default structure
  (4-connectivity) when `connectivity_structure` is None, matching
  `scipy.ndimage.label`'s own default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class CFARConfig:
    """CA-CFAR parameters. `alpha = N * (pfa**(-1/N) - 1)` is derived from
    `pfa` and the resulting number of training cells `N`, never hard-coded.
    """

    train_range_cells: int = 8
    train_azimuth_cells: int = 8
    guard_range_cells: int = 2
    guard_azimuth_cells: int = 2
    pfa: float = 1e-4
    # "nearest", not "reflect": near range 0 a strong target sits inside its own
    # training window once that window is folded back over the edge, which lifts
    # its threshold (40 m target: 52.4 dB with "reflect", 42.7 dB with "nearest")
    # and leaves a mask too thin to survive the opening. Measured 2026-12-03,
    # see tests/unit/test_radar_chain_near_range.py.
    edge_mode: Literal["reflect", "nearest", "mirror", "wrap"] = "nearest"

    def __post_init__(self) -> None:
        if self.train_range_cells < 1 or self.train_azimuth_cells < 1:
            raise ValueError("CFARConfig: train_*_cells must be >= 1")
        if self.guard_range_cells < 0 or self.guard_azimuth_cells < 0:
            raise ValueError("CFARConfig: guard_*_cells must be >= 0")
        if not 0.0 < self.pfa < 1.0:
            raise ValueError("CFARConfig: pfa must lie in (0, 1)")


@dataclass(frozen=True)
class MorphologyConfig:
    """Structuring elements and iteration counts for opening then closing.

    `None` structures fall back to the defaults documented on this module.
    """

    opening_structure: np.ndarray | None = None
    closing_structure: np.ndarray | None = None
    opening_iterations: int = 1
    closing_iterations: int = 1

    def __post_init__(self) -> None:
        if self.opening_iterations < 0 or self.closing_iterations < 0:
            raise ValueError("MorphologyConfig: iterations must be >= 0")


@dataclass(frozen=True)
class ComponentConfig:
    """Connected-component labelling and post-morphology filtering."""

    connectivity_structure: np.ndarray | None = None
    min_area_cells: int = 1

    def __post_init__(self) -> None:
        if self.min_area_cells < 1:
            raise ValueError("ComponentConfig: min_area_cells must be >= 1")


@dataclass(frozen=True)
class ImageProcChainConfig:
    """Full configuration for `radar_frame_to_plots[_with_stages]`.

    `clutter_map`, if given, must have the same shape as `RadarFrame.image`
    and be expressed in linear power (same convention as the chain's
    internal working array, regardless of the frame's own `scale`); it is
    subtracted before CFAR and clipped at zero. [A] Clutter-map estimation
    itself is out of scope here -- the caller (e.g. `radar-sensor-sim` or a
    future clutter-map module) supplies it.
    """

    cfar: CFARConfig = field(default_factory=CFARConfig)
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    components: ComponentConfig = field(default_factory=ComponentConfig)
    clutter_map: np.ndarray | None = None
