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
from airews.imgproc.features import (
    FEATURE_NAMES,
    SegmentAnalysis,
    analyze_block,
    analyze_segment,
    extract_features,
    feature_vector,
)
from airews.imgproc.morphology import apply_closing, apply_opening
from airews.imgproc.stages import RadarFrameStages
from airews.imgproc.tdoppler import (
    TDOPPLER_STAGE_NAMES,
    TDopplerConfig,
    TDopplerStages,
    process_spectrogram,
    stage_images,
)

__all__ = [
    "FEATURE_NAMES",
    "TDOPPLER_STAGE_NAMES",
    "SegmentAnalysis",
    "TDopplerConfig",
    "TDopplerStages",
    "analyze_block",
    "analyze_segment",
    "extract_features",
    "feature_vector",
    "process_spectrogram",
    "stage_images",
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
