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

## 4. Amendment (2026-12-01, same day): Otsu on the difference image, motion tracks must move

**Why.** Measured on the 178999 clip [V]: Otsu ran on MOG2's own 0/255 mask. On a two-valued image Otsu
can only return threshold 0, so the course's Otsu step did nothing. Its output was identical to the MOG2
mask on every frame.

**Decision.**

1. Otsu now thresholds the graded difference image `|frame - MOG2 learned background|` (0-255), using
   `DetectorConfig.otsu_input = "difference"`, and selects a real threshold from its histogram. Median
   thresholds measured: 38 on 854359, 65 on 4078248, 58 on 4562019.
   - A floor of 25 gray levels (`otsu_min_threshold`) keeps a target-free frame from being split as well.
   - The MOG2 mask stays a visible stage. The difference image is a new UI stage ("Fark"), and the threshold
     actually applied is shown in the status line.
   - The old behaviour is still available as `otsu_input = "mask"`.
2. Side effect: more cloud-edge candidates on cloudy footage. On 178999, 90 frames: 15 false motion
   detections versus 6 before; in the demo, 27 false "drone" boxes in 60 frames. These were cloud tops
   changing shape in place. New rule (`TrackerConfig.min_displacement_to_confirm_px` = 20 px): a track built
   only from motion-chain detections is confirmed only after it has moved 20 px from where it was born.
   Tracks with an appearance-detector match are exempt. Result: 3 false boxes in 60 frames. Real targets on
   854359 and 4078248 still form tracks.
3. Tried and rejected: AND-ing the Otsu binary with the MOG2 mask. It gave the lowest recall (3 and 4
   detections on 854359 and 4078248) and still 14 false detections on 178999.
4. Speed:
   - The classifier now runs once per frame on a batch of all crops (`VisualClassifier.predict_batch`).
   - Stage images are encoded at display width; full-resolution encoding had cost about 35% of session
     time.
   - Measured on 178999, stride 2: about 0.9 s per emitted frame, against about 0.54 s with Otsu on the
     mask. The difference mode yields more candidates.

Comparison (first 60 frames, appearance detector off, motion chain only):

| Clip | Otsu on mask: detections / tracks | Otsu on difference: detections / tracks |
|---|---|---|
| 854359 small airplane | 7 / 0 | 11 / 1 |
| 4078248 drone | 21 / 3 | 36 / 2 |
| 4562019 clouds only | 0 / 0 | 1 / 0 |

Not a quantitative accuracy claim: SC8 hand labels are still open.

## 5. Amendment (2026-12-01): speed changes, measured one at a time

Method: `FusedSession` with `max_fps=30` (stride 2), 60 emitted frames after the first, so model loading is
excluded. Note: the earlier "~0.9 s per frame" figure in Section 4 included one-off model loading; the
comparable steady-state baseline is the first row below.

| Step | 178999 (s/frame) | 854359 | 4078248 |
|---|---|---|---|
| Baseline (Section 4 state) | 0.411 | 0.371 | 0.252 |
| A. ORB on a 640-px copy, features reused as the next reference (they were computed twice per frame) | 0.416 | 0.320 | 0.203 |
| B. Appearance detector every 3rd processed frame instead of every 2nd | 0.328 | 0.283 | 0.168 |
| C. Reuse a track's class instead of a CNN pass (tried, **reverted**) | 0.307 | 0.293 | 0.170 |
| Kept: A + B, final run | **0.304** | **0.278** | **0.166** |

Decisions:

- **A and B are kept** (`EgoMotionConfig.feature_max_width_px` = 640, `AppearanceConfig.every_n_frames` = 3).
  A test checks that the homography found on the downscaled copy and scaled back still aligns a 1280-px
  frame shifted by a known amount.
- **C is reverted.** It gave no clear gain, because the classifier was already batched. It also bypassed
  the classifier's background rejection for detections near a classified track: 49 cloud-edge blobs near
  the airliner were labelled "airplane", and 12 "helicopter" boxes appeared on 854359.

Box counts in the final run (tracked boxes over 60 frames):

| Clip | Before (baseline) | After (A + B) |
|---|---|---|
| 178999 | 57 appearance + 4 false motion "drone" | 55 appearance, 0 false |
| 854359 | 113 appearance + 11 motion "helicopter" | 88 appearance + 5 motion "airplane" |
| 4078248 | 71 motion | 50 motion |

The drop on 4078248 is a possible recall loss from A. It is not measured against labels; SC8 is still open.
