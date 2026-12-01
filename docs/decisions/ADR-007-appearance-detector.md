# ADR-007: Appearance-based second detector and processing downscale for the video front end

| | |
|---|---|
| Status | Proposed (approved by owner, 2026-12-01) |
| Date | 2026-12-01 |
| Scope | `src/airews/video/` (`appearance.py`, `pipeline.py`, `loader.py`, `config.py`), `src/airews/stream/session.py`, `apps/web/` |
| Depends on | ADR-003 (video front end), ADR-005 (visual classifier, radar conversion; unchanged) |
| Amends | ADR-003 / ADR-005 detection design: motion-only detection becomes motion + appearance |

All decisions below are [A] unless marked otherwise. They change only through a new ADR.

## 0. Why

The owner tested the demo on video #4 (Pixabay 178999, licensed set) and **no boxes appeared**. Measured
cause [V]:

- **Chase camera.** The camera follows the airliner, so the airplane is static in the image. The classical
  detector looks for change: MOG2 background subtraction, then Otsu, morphology and CCL. It absorbed the
  airplane into the background; what moved were cloud edges (frame 60: 1,070 components, none on the
  airplane).
- **4K source.** At 3840×2160 one frame took about 0.9 s on CPU. The whole airplane (~1,300×260 px) would
  also have exceeded `max_area_px` = 50,000.

Detection based on motion alone cannot see a target the camera tracks, and instructor videos may well be
shot this way.

## 1. Decision

1. **Second, appearance-based detector** (`src/airews/video/appearance.py`): torchvision
   `fasterrcnn_mobilenet_v3_large_320_fpn` with COCO-pretrained weights.
   - **Never Ultralytics.**
   - COCO categories kept: airplane, bird, kite. COCO has no drone class, and small drones are often scored
     "kite". Score threshold 0.5.
   - It runs on every 2nd processed frame; the pixel tracker coasts in between.
   - Measured on the 178999 clip: airplane found at score 0.94, 0.135 s per 1280-px frame. The larger
     `_large_fpn` variant took 0.70 s and is a config option.
2. **The classical chain stays primary and visible.** Its output and intermediate images in the UI are
   unchanged. A motion blob whose centroid lies inside an appearance box is replaced by that box. All other
   motion blobs are kept, because small, distant, moving targets are where the classical chain is strongest.
   Every box in the UI says which detector found it ("hareket" = motion, "görünüm" = appearance).
3. **Final class.** Our visual classifier (ADR-005) still decides, with one exception. If the COCO score is
   ≥ 0.8 and the classifier contradicts the COCO label, COCO wins. The agreeing pairs are: airplane →
   airplane/helicopter, bird → bird, kite → drone/bird. When the classifier says background or is
   unavailable, the COCO label is used (kite stays unclassified, never guessed as drone). An appearance box
   is never dropped as background.
4. **Processing downscale:** frames wider than 1280 px are downscaled before any processing
   (`VideoFrontEndConfig.processing_max_width_px`). All front-end outputs are in processing coordinates.
5. **Frame stride:** when the source fps exceeds the display fps, the session skips source frames (they are
   grabbed but not decoded), **at most every 2nd frame**. Measured on 178999: stride 4 produced 22 false
   "drone" boxes on drifting cloud edges; stride 2 produced none.

Result on 178999 with stride 2, 60 emitted frames [V]: the airplane is boxed and labelled "airplane ·
appearance" from frame 5 on, with no false boxes, at about 0.54 s per emitted frame. Before this change
there were no boxes at about 0.9 s per frame.

## 2. Consequences

- The course's image-processing identity is kept: the classical chain is still the documented and visible
  primary path. The appearance detector is labelled in the UI and in the report as a learned fallback for
  camera-tracked targets.
- New dependency: pretrained weights (~74 MB) are downloaded into the local torch cache on first use. They
  are not committed. The licence is recorded in `docs/LICENSES.md`. If the weights are unavailable (for
  example, no network), the detector reports why and the front end runs on the motion chain alone; it
  never crashes.
- Not yet evaluated quantitatively. SC8 hand labels are still open (gate report, Section 8).

## 3. Reverse if

If the appearance detector causes more false boxes than it removes misses on the dev-split videos, disable
it by default (`AppearanceConfig.enabled=False`). That change needs a new ADR.
