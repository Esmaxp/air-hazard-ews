"""airews.imgproc: the radar-frame image-processing chain (ROADMAP 6.5).

`RadarFrame` -> CA-CFAR -> morphology -> connected components -> `Plot`.
Class-agnostic; carries no truth. See `chain.py` for the top-level entry
point `radar_frame_to_plots` / `radar_frame_to_plots_with_stages`.

See CLAUDE.md ownership table (owner: signal-processing).
"""

from airews.imgproc.cfar import ca_cfar, to_linear_power
from airews.imgproc.chain import (
    STAGE_NAMES,
    StageCallback,
    radar_frame_to_plots,
    radar_frame_to_plots_with_stages,
)
from airews.imgproc.components import extract_plots
from airews.imgproc.config import (
    CFARConfig,
    ComponentConfig,
    ImageProcChainConfig,
    MorphologyConfig,
)
from airews.imgproc.morphology import apply_closing, apply_opening
from airews.imgproc.stages import RadarFrameStages

__all__ = [
    "STAGE_NAMES",
    "CFARConfig",
    "ComponentConfig",
    "ImageProcChainConfig",
    "MorphologyConfig",
    "RadarFrameStages",
    "StageCallback",
    "apply_closing",
    "apply_opening",
    "ca_cfar",
    "extract_plots",
    "radar_frame_to_plots",
    "radar_frame_to_plots_with_stages",
    "to_linear_power",
]
