"""Intermediate images of the detector chain, exposed for the web demo.

ROADMAP 6.5/6.6 and the signal-processing knowledge pack both require every
stage of the image-processing chain to be inspectable, not just the final
`VideoDetection`. `DetectionStages` is a plain dataclass (not a `contracts/`
type): it never crosses the truth firewall and never leaves this process
boundary as a contract object, so it can carry raw `numpy` arrays freely.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionStages:
    """One entry per named stage of the T-5-00 detector chain.

    - `gray`: grayscale input frame, (H, W) uint8.
    - `fg_mask`: raw background-subtractor foreground mask, (H, W) uint8 (0/255).
    - `otsu_binary`: Otsu-thresholded mask, (H, W) uint8 (0/255).
    - `opened`: after morphological opening (speckle removal), (H, W) uint8.
    - `closed`: after morphological closing (join split blobs), (H, W) uint8.
    - `labels`: connected-component label map, (H, W) int32 (0 = background).
    - `scene_cut`: True if this frame was flagged as a scene cut and detection
      was skipped for it (background model reset instead).
    - `otsu_threshold`: the threshold actually applied (Otsu's value, raised
      to `DetectorConfig.otsu_min_threshold` if lower), for display.
    - `difference`: see the field comment below.
    - `aligned_gray` (ADR-005): the ego-motion-compensated grayscale frame
      actually fed to the detector, or `None` if ego-motion compensation is
      disabled or was not applied this frame (e.g. the very first frame).
      `gray` above is always the raw, un-warped frame for comparison.
    - `ego_motion_ok` / `ego_motion_reason` (ADR-005): whether ego-motion
      compensation succeeded this frame, and a plain-English reason when it
      did not (e.g. "camera motion too fast..."); `True`/`""` when disabled.
    """

    gray: np.ndarray
    fg_mask: np.ndarray
    otsu_binary: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    labels: np.ndarray
    scene_cut: bool
    otsu_threshold: float
    aligned_gray: np.ndarray | None = None
    ego_motion_ok: bool = True
    ego_motion_reason: str = ""
    # Graded |frame - background| image Otsu actually thresholds (0-255),
    # or None when Otsu runs on the 0/255 MOG2 mask (otsu_input="mask").
    difference: np.ndarray | None = None
