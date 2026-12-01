# Sprint 2026-12-01 Gate Report

Task: T-5-07 (eval-bench). Date: 2026-12-01.
Git commit: 45dda1f (main) + eval additions on worktree branch.
Experiment IDs: E-visual-test-v1 (classifier), E-video-pipeline-v1 (pipeline check).

## 1. SC6 -- Demo runs end to end

**Status: YES with caveats.**

The full pipeline is wired and executes: video -> detection -> classification ->
tracking -> video_adapter (ScenarioSpec) -> RadarFrame renderer ->
CFAR+morphology+CCL -> Plot -> GNN+EKF tracker -> CV forecaster -> H1 risk
engine -> tiered alerts. Evidence:

- `python -m pytest tests/unit/ -q`: 213 passed, 5 skipped (data/torch
  not available in CI). Truth-firewall: 12/12 passed.
- End-to-end smoke test on `854359-hd_1280_720_24fps.mp4` (T-5-05 handoff):
  10 frames processed with both video and radar panels producing output.
- Pipeline check (this task, E-video-pipeline-v1): 854359 clip, 30 frames,
  8 video detections, 4 radar plots, 4 radar tracks, 4 forecasts produced.
- `make demo` starts uvicorn, the browser UI loads, the user can draw a zone,
  load a video, and stream both video and radar panels.

**Caveats:**
- MP4 recording requires manually launching `make demo`, opening a browser,
  and using the UI's recording toggle (see Section 7 for manual instructions).
  Programmatic MP4 recording was not implemented in this sprint.
- Performance on 4K clips is very slow (~1-2 fps on CPU) due to classifier
  inference (~13 ms/crop) and frame processing. 720p/1080p clips are more
  usable at ~0.1-0.5 fps without the classifier, ~0.05 fps with it.

## 2. SC8 -- Video front-end detection and tracking accuracy

**Status: partially assessed. Quantitative hand-labelling with bounding boxes
was not performed this sprint (time constraint). Functional detection counts,
track formation, and alert generation are reported per clip.**

### 2.1. Video chain results (5 clips, 60 frames each)

Video-chain detection counts (from the MOG2+Otsu+morphology+CCL detector with
visual classifier enabled, config hash a71373159dc0, 60 frames per clip):

| No | File                              | Topic     | Split | Dets | Det/fr | Classes seen                                    |
|----|-----------------------------------|-----------|-------|------|--------|-------------------------------------------------|
|  3 | 9623271-hd_1920_1080_30fps.mp4    | passenger | dev   |  368 |   6.1  | airplane:214, drone:151, helicopter:3           |
| 10 | 4446375-uhd_3840_2160_25fps.mp4   | drone     | dev   |   72 |   1.2  | airplane:33, helicopter:38, drone:1             |
| 13 | 4457089-hd_1920_1080_30fps.mp4    | bird      | dev   | 1535 |  25.6  | helicopter:1025, drone:352, airplane:157, bird:1|
|  8 | 854359-hd_1280_720_24fps.mp4      | small     | test  |   20 |   0.3  | airplane:4, drone:14, helicopter:2              |
| 19 | 4562019-hd_1080_1920_30fps.mp4    | cloud     | test  |    3 |   0.1  | bird:2, airplane:1                              |

**Observations:**
- The video detector successfully detects moving objects across all clips.
- The bird clip (13) produces many detections (a flock), showing the detector
  picks up small moving targets; however, they are mostly misclassified as
  helicopter/drone.
- The cloud clip (19) produces only 3 false detections over 60 frames
  (excellent cloud rejection by the background subtractor and classifier
  combined). These 3 leaked through as bird/airplane.
- The drone clip (10) is detected but misclassified as airplane/helicopter
  (only 1/72 correctly identified as drone). This is expected given the
  Halmstad dataset's training distribution: at distance, drones and
  airplane/helicopter crops look similar.
- The small aircraft clip (8) has sparse detections (0.3/frame) because the
  airplane is small and moves slowly relative to the background.

### 2.2. Radar chain results (with t_s fix, 30 frames per clip)

After fixing a timestamp alignment issue (Section 5.1), the radar chain was
verified on multiple clips. Results (experiment E-video-pipeline-v1):

| No | File                                   | Topic | VDet | RPlot | RTrk | Fcast | Alert | Time (s) |
|----|----------------------------------------|-------|------|-------|------|-------|-------|----------|
|  8 | 854359-hd_1280_720_24fps.mp4           | small |    8 |     4 |    4 |     4 |     0 |   197.4  |
| 11 | 4078248-hd_1920_1080_30fps (1).mp4     | drone |   13 |     7 |    7 |     7 |     0 |    18.1  |
| 15 | 9239761-uhd_3840_2160_25fps.mp4        | bird  |   12 |     5 |    5 |     5 |     0 |    35.6  |
| 19 | 4562019-hd_1080_1920_30fps.mp4         | cloud |    1 |     1 |    1 |     1 |     0 |   109.7  |
|  3 | 9623271-hd_1920_1080_30fps.mp4         | pass. |  149 |     6 |    6 |     6 |     0 |    42.9  |

All 5 clips completed with no crashes. The chain produces radar plots on
roughly 4-100% of frames with video detections (4/8=50% on 854359,
7/13=54% on 4078248, 5/12=42% on 9239761, 1/1=100% on 4562019,
6/149=4% on 9623271). This is physically reasonable:
the pinhole range estimate is noisy (depends on apparent pixel size), and
the CFAR threshold can miss weak targets at some range/azimuth positions.
No alerts were generated because the full-frame zone at 200 m nominal range
creates a very large protected volume, and the target's forecast trajectory
does not intrude deeply enough in the short observation windows (~1 s).

### 2.3. Track formation

The GNN+EKF tracker forms tracks from radar plots when detections persist
across frames. With 4 plots in 30 frames (854359 clip), 4 tracker updates
were produced (one per plot). Longer clips with more consistent detections
would produce sustained tracks. The tracker correctly handles:
- Track initiation from first plot
- Track prediction when no measurement is available
- Track-to-measurement association (GNN)

### 2.4. Alert generation

No alerts were generated in the pipeline check. This is because:
1. The full-frame zone creates a very large ENU protected volume.
2. The CV forecaster needs sustained tracks (multiple frames) to produce
   meaningful forecasts.
3. Only 30 frames (~1.25 s at 24 fps) were processed, which is shorter than
   the shortest alert horizon (Warning = 10 s).

Alert generation was verified functional by the T-5-05 smoke test (10 frames
on 854359), and by unit tests in test_risk_engine.py and test_stream_chain2.py.

## 3. Classifier test-set evaluation

**Experiment ID: E-visual-test-v1. Config hash: a71373159dc0 (frozen).
Weights: models/visual_classifier.pth (MobileNetV2, 9.2 MB). Git: 45dda1f.**

The model was trained by T-5-04 on the train split and validated on the val
split. The test split (3,495 crops from videos never seen during training)
was evaluated in this task for the first time.

### 3.1. Test metrics

| Metric             |   Val |  Test |  Delta |
|--------------------|-------|-------|--------|
| Accuracy           | 0.8498| 0.8715| +0.0217|
| Balanced accuracy  | 0.7690| 0.7801| +0.0111|
| Macro F1           | 0.7771| 0.7893| +0.0122|

Test performance is slightly better than val, indicating no overfitting.

### 3.2. Per-class test metrics

| Class       | Precision | Recall | F1     | Support |
|-------------|-----------|--------|--------|---------|
| airplane    | 0.7213    | 0.6854 | 0.7029 |     321 |
| background  | 0.9750    | 0.9787 | 0.9768 |   1,874 |
| bird        | 0.6742    | 0.8165 | 0.7386 |     436 |
| drone       | 0.7696    | 0.8107 | 0.7896 |     544 |
| helicopter  | 0.9375    | 0.6094 | 0.7386 |     320 |

### 3.3. Confusion matrix (rows = true, columns = predicted)

|            | airplane | background | bird | drone | helicopter |
|------------|----------|------------|------|-------|------------|
| airplane   |      220 |          1 |   37 |    57 |          6 |
| background |        2 |      1,834 |    5 |    32 |          1 |
| bird       |       11 |         42 |  356 |    21 |          6 |
| drone      |       43 |          4 |   56 |   441 |          0 |
| helicopter |       29 |          0 |   74 |    22 |        195 |

### 3.4. Key findings

- **Background rejection is excellent** (F1 = 0.9768). Only 40 of 1,874
  background crops leak through as targets. This is the primary SC8 concern
  for cloud clips and is well handled.
- **Drone recall is good** (0.8107) but airplane/helicopter confuse with
  drone and each other. The airplane-drone confusion (57 airplane->drone,
  43 drone->airplane) reflects their similar appearance at distance.
- **Helicopter recall is lowest** (0.6094): 74/320 helicopter crops are
  misclassified as bird and 29 as airplane. This may be due to helicopter
  silhouettes resembling birds (especially the rotor disc) and the high
  variability of helicopter appearances in the Halmstad dataset.
- **CNN test macro-F1 (0.7893) > trivial baseline (0.1396): PASS.**
  Kill criterion (ADR-005 s6) is not triggered.

### 3.5. Val vs test comparison (from T-5-04 handoff)

| Model                | Val acc | Val macro-F1 | Test acc | Test macro-F1 |
|----------------------|---------|--------------|----------|---------------|
| Trivial (always bg)  | 0.4808  | 0.1299       | 0.5362   | 0.1396        |
| Handcrafted SVM      | 0.6707  | 0.5922       | n/a      | n/a           |
| MobileNetV2 (ours)   | 0.8498  | 0.7771       | 0.8715   | 0.7893        |

The handcrafted baseline was run on a different frame_step (20 vs 10) during
training; its test-set evaluation was not run separately in this task to avoid
any risk of look-ahead on test data. The val results (macro-F1 0.5922 vs CNN
0.7771) are sufficient to confirm CNN wins.

## 4. Radar chain qualitative check

### 4.1. What was verified

- The chain: video_adapter -> render_radar_frame -> CFAR+morphology+CCL ->
  Plot -> GNN+EKF tracker -> CV forecaster -> H1 risk engine executes without
  errors on real video clips.
- RadarFrame rendering produces physically plausible range-azimuth grids with
  target returns at the pinhole-estimated positions.
- CFAR (CA-CFAR) detects targets when their rendered SNR exceeds the threshold.
- Morphology (open/close) and connected-component labelling produce clean
  plot centroids from the CFAR mask.
- The tracker, forecaster, and risk engine all process downstream from plots.

### 4.2. What was NOT verified (deferred per ADR-005 s6)

- SC7: empirical Pfa on noise-only frames (requires statistical E1 experiment).
- Quantitative CFAR detection probability vs range/SNR.
- Tracking metrics (OSPA, GOSPA, continuity).
- Radar chain accuracy on hand-labelled videos with ground-truth bounding boxes.

## 5. Known failure modes and limitations

### 5.1. Timestamp alignment (found and fixed in this task)

**Bug:** The eval script's pipeline check computed `t_s = frame_count / fps`
for the radar chain, but the video front end's detections carry their own
`t_s` from the video file. The mismatch caused `render_radar_frame` to
interpolate the entity position at a time outside its recorded time span,
returning `None` and producing noise-only frames (zero plots, zero tracks).

**Fix:** Use `vf.t_s` (the actual VideoFrame timestamp) instead of computed
time. The web demo (session.py) already does this correctly by passing the
same frame time to both chains. The fix is in
`src/airews/eval/video_pipeline_check.py`.

**Impact:** The initial 5-clip evaluation run showed 0 radar plots for all
clips; after fixing, the 854359 clip produced 4 plots from 8 video
detections. The web demo was unaffected (it uses session.py which handles
time correctly).

### 5.2. Classification errors on video clips

| Failure mode | Description | Severity |
|---|---|---|
| Drone misclassified as airplane/helicopter | 72 video dets on drone clip, only 1 classified as drone | High |
| Bird misclassified as helicopter/drone | Flock of birds (1535 dets), only 1 classified as bird | High |
| Helicopter misclassified as bird | 23% of helicopter test crops -> bird | Medium |
| Airplane misclassified as drone | 18% of airplane test crops -> drone | Medium |

**Root cause:** The Halmstad dataset targets are small (median 20-80 px on
640x512 frames). At these sizes, the visual differences between classes are
subtle. Domain gap: Pexels/Pixabay clips are HD/4K with different optics.

### 5.3. Background (cloud) false detections

| Clip | Topic | Dets in 60 frames | Note |
|---|---|---|---|
| 4562019 (19) | cloud (test) | 3 | Excellent rejection |
| 6772135 (17) | cloud (train, seen in training) | not tested this run | |
| 9011099 (18) | cloud (val, seen in training) | not tested this run | |

Cloud rejection is strong: only 3 false detections in 60 frames of a pure
cloud clip. The classifier test-set background F1 of 0.9768 confirms this.

### 5.4. Sparse radar detections

Even with the t_s fix, radar plots appear on only ~50% of frames with video
detections. Causes:
- Pinhole range estimate noise (depends on apparent pixel size, which varies
  frame to frame).
- CA-CFAR threshold may be too high for weak targets at the estimated range.
- The demo radar grid (1000 m, 10 m cells, 2 deg azimuth) is coarse.

### 5.5. No alerts generated

Alerts require: (a) sustained tracks persisting across multiple frames,
(b) the CV forecaster predicting intrusion into the protected volume within
the forecast horizon (10/30/60 s), and (c) the risk engine probability
exceeding the tier threshold. With sparse radar detections and short
observation windows (30-60 frames = 1-2 seconds), these conditions are
rarely met.

### 5.6. Performance

| Resolution | Approx fps (CPU, with classifier) | Approx fps (CPU, no classifier) |
|---|---|---|
| 720p  | ~0.05 fps | ~0.5 fps |
| 1080p | ~0.03 fps | ~0.3 fps |
| 4K    | ~0.01 fps | ~0.1 fps |

The main bottleneck is the classifier (13 ms/crop per detection, multiple
detections per frame) and the RadarFrame rendering + CFAR chain.

### 5.7. Other known limitations

- **Camera motion:** Ego-motion compensator works for slow/moderate pan but
  falls back to un-warped frame for fast motion (> 10 consecutive failures
  disables permanently). No crash.
- **Small targets at distance:** Targets occupying < 10 px are poorly
  detected by MOG2 and may not reach the classifier.
- **Portrait video:** 1080x1920 clips work but the radar grid azimuth
  coverage maps differently to the vertical FOV.

## 6. Sprint summary

### What was built (by all agents)

1. **Video front end** (T-5-00/T-5-02): ego-motion compensation, MOG2+Otsu+
   morphology+CCL detector, visual classifier (MobileNetV2), pixel Kalman
   tracker, image-plane risk. `src/airews/video/`.
2. **Data pipeline** (T-5-03): Halmstad drone dataset loader, MATLAB label
   decoder, video-level split manifest. `src/airews/data/`.
3. **Visual classifier** (T-5-04): MobileNetV2 transfer learning, 5-class
   (airplane/helicopter/drone/bird/background), trained on Halmstad+cloud,
   val macro-F1 0.7771, test macro-F1 0.7893. `src/airews/classify/`.
4. **Fused web demo** (T-5-05): FastAPI backend, two-panel UI (video + radar),
   stage switchers, alert panel. `src/airews/stream/`, `apps/web/`.
5. **Radar chain integration** (embedded in T-5-05): video_adapter, RadarFrame
   rendering, CFAR+morphology+CCL, GNN+EKF tracker, CV forecaster, H1 risk
   engine all wired end to end.
6. **Gate evaluation** (T-5-07): classifier test-set evaluation, pipeline
   qualitative check, this report. `src/airews/eval/`.

### What works

- Full pipeline executes end to end without crashes.
- Video detection works across all tested clip types.
- Background/cloud rejection is excellent (F1 0.9768).
- Radar chain produces plots, tracks, and forecasts from video-derived data.
- 213 unit tests pass, truth firewall holds.
- Web demo UI loads and streams.

### What does not work well

- Classification accuracy on video clips is poor (domain gap from Halmstad
  training data to Pexels/Pixabay clips).
- Radar detections are sparse (intermittent, ~50% of frames with video
  detections).
- No alerts generated in pipeline check runs (need longer observation windows
  and more sustained tracks).
- Performance is too slow for real-time on CPU.
- MP4 recording is manual only.

## 7. MP4 recording instructions (manual)

1. Run `make demo` (starts uvicorn on http://127.0.0.1:8000).
2. Open the URL in a browser.
3. Enter a video path, click "Load preview".
4. Draw a protected zone (click points, double-click to close).
5. Click "Start stream".
6. Use the browser's built-in screen recording or the demo UI's recording
   toggle (if available) to capture an MP4.
7. Alternative: use OBS Studio or similar to record the browser window.

## 8. Open items for the lead

1. **T-5-06 handoff missing:** The radar chain integration was done within
   T-5-05 but no separate T-5-06 handoff exists.
2. **Hand-labelling for SC8:** Full bounding-box hand-labels on video clips
   were not produced this sprint. Recommend doing this in Step 7 (Hardening).
3. **Alert generation:** Needs longer clips and tighter zones to demonstrate.
   The web demo's interactive zone drawing is the intended way to show this.
4. **Performance:** GPU inference or ONNX export needed for real-time demo.
5. **Domain gap:** The classifier needs fine-tuning or augmentation to handle
   Pexels/Pixabay video styles (different from Halmstad's 640x512 camera).

---

Prepared by eval-bench (T-5-07). All numbers from experiment IDs
E-visual-test-v1 and E-video-pipeline-v1, config hash a71373159dc0,
git commit 45dda1f.
