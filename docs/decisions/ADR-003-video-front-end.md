# ADR-003: Video front end

| | |
|---|---|
| Status | Proposed (approved at G0) |
| Date | 2026-11-30 |
| Scope | Step 5, `src/airews/video/`, video mode of the web demo, E13 / SC8 |
| Depends on | ADR-001 Section 4 (live-input exception), which this ADR does not restate |

All decisions below are [A]. They change only through a new ADR.

## 1. Purpose and chain
**Decision.** A video file can drive the early-warning pipeline as an optical demo input. The chain is the one in ROADMAP 6.6:
1. `VideoFrame`
2. ego-motion compensation (ORB or optical flow, RANSAC homography)
3. MOG2 or frame difference
4. Otsu threshold
5. morphology
6. connected components
7. `VideoDetection`
8. pixel tracker (Kalman + Hungarian/GNN, reusing Track P logic)
9. trajectory

An optional torchvision CNN detector may replace step 3. Ultralytics is never used.
**Rationale.** Classical methods work well on sky backgrounds and are the course core (ADR-001 Section 1).
**Reverse if.** See Section 6 (kill criterion).

## 2. Live input
Governed by ADR-001 Section 4.

## 3. Data-use boundary (SC8)
**Decision.**
- Video is never used to train, calibrate or evaluate the classifier, the forecasters or the risk and alert thresholds.
- Videos are used only to measure the front end's own detection and tracking accuracy (SC8, E13), as a separate hand-labelled set.
- The split is per video file, into dev and test.
- Front-end parameters are chosen on dev videos only, then frozen, then measured once on test videos. These include MOG2 parameters, Otsu settings, morphology kernels, ego-motion thresholds and tracker gates.
- Hand labels of test videos are read only by `eval-bench`.
- E13 is pre-registered before it runs.

**Rationale.** Video has no radar truth and no micro-Doppler, so it cannot validate radar models. It can still validate the optical front end if dev/test discipline holds.
**Reverse if.** No reversal for the model boundary. The split proposal in `docs/data_cards/video_set.md` may be revised before E13 parameters are tuned, never after.

## 4. Limits of video mode
- **Class:** Video-sourced tracks are class-less. Their class is "unknown" or the class the user selects. The KTH micro-Doppler classifier is never applied to video.
- **Pixel to ENU:** Any pixel-to-ENU conversion (radar-conversion mode) uses [A] assumptions: field of view, target type and size (e.g. airliner wingspan about 35 m), pinhole model. These assumptions are shown in the UI. Image-plane mode (user-drawn zone) is the default.
- **UI label:** "trajectory from video, radar simulated".
- **Supported conditions:** sky background, visible target, fixed or slowly moving camera, reasonable resolution. Unsupported input produces a clear failure message ("no target found", "camera motion too fast") instead of a crash.

## 5. Video files and licences
- **Licence records:** The licensed set of 20 videos is recorded per file in `docs/data_cards/video_set.md` (source, creator, licence, date, SHA256, split) and `docs/LICENSES.md`.
- **Storage:** `data/video/` is git-ignored (`data/` and `*.mp4` in `.gitignore`). Video files are not committed.
- **Instructor's video:** It is handled per ADR-001 Section 4 and never recorded in the data card.
- **Current state (2026-11-30):** 14 of 20 files are present and 4 unlisted files exist. These must be resolved by `data-curator` before E13 is pre-registered.

## 6. Priority and scope cut
- **Never-drop list:** Video mode is not on it.
- **Scope cut:** The last rung of the scope-cut ladder is "video mode: fixed camera only".
- **Kill criterion:** If the front end fails on most test videos (E13), it is kept as a documented limitation (or restricted to fixed camera), and the demo runs on synthetic + KTH.
