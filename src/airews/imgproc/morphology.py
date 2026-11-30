"""Thin wrappers over `scipy.ndimage` binary morphology.

No hand-rolled morphology (T-1-01 constraint): both functions delegate
directly to `scipy.ndimage.binary_opening` / `binary_closing`.

Assumptions:
- [A] Default structuring elements (see `config.py`): opening uses
  4-connectivity to remove isolated single-cell speckle; closing uses
  8-connectivity to bridge a target split across a CFAR gap. Both are
  overridable via `MorphologyConfig`.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

_DEFAULT_OPENING_STRUCTURE = ndi.generate_binary_structure(2, 1)
_DEFAULT_CLOSING_STRUCTURE = ndi.generate_binary_structure(2, 2)


def apply_opening(
    mask: np.ndarray, structure: np.ndarray | None = None, iterations: int = 1
) -> np.ndarray:
    """Binary opening: erosion then dilation, removes isolated speckle."""
    struct = _DEFAULT_OPENING_STRUCTURE if structure is None else structure
    if iterations == 0:
        return np.asarray(mask, dtype=bool).copy()
    return ndi.binary_opening(mask, structure=struct, iterations=iterations)


def apply_closing(
    mask: np.ndarray, structure: np.ndarray | None = None, iterations: int = 1
) -> np.ndarray:
    """Binary closing: dilation then erosion, joins nearby split returns."""
    struct = _DEFAULT_CLOSING_STRUCTURE if structure is None else structure
    if iterations == 0:
        return np.asarray(mask, dtype=bool).copy()
    return ndi.binary_closing(mask, structure=struct, iterations=iterations)
