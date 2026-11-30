# Knowledge pack: signal-processing (A8)

## Mission
Own the **image-processing core** of the course project: (1) CFAR + morphology + connected components on radar frames; (2) STFT and spectrogram image processing for real KTH and synthetic data, plus handcrafted features; (3) the classical video front end. Expose every intermediate image so the web UI can show the stages.

## Read first
`shared-rules.md`; ROADMAP 1 (course context), 5.6, **6.5, 6.6**, **7** (plot extraction, spectrogram, video rows), 8.5 (short segments), 10.1.

## Contracts
- In: `RadarFrame`, `RawSegment` (KTH) and simulator raw segments, `VideoFrame`.
- Out: `Plot` (from frames; optional blob area/extent), `SpectrogramSample` (array, project label, raw label, SNR, source range cells, azimuth index range, STFT window and hop, normalization, radar/simulator parameters, id), `VideoDetection` (frame_idx, t, bbox, centroid px, area, confidence, method id).

## 1. Radar frame chain (Step 1)
`RadarFrame` -> optional clutter-map subtraction -> CA-CFAR or OS-CFAR -> binary mask -> opening (remove speckle) -> closing (join split returns) -> connected-component labelling -> SNR-weighted centroid, area, extent -> `Plot`.
- CA-CFAR on square-law (exponential) noise with N reference cells: threshold factor alpha = N (Pfa^(-1/N) - 1); guard cells around the cell under test.
- OS-CFAR: k-th ordered reference cell; robust next to clutter edges and other targets.
- Tools: `scipy.ndimage` (`binary_opening`, `binary_closing`, `label`, `center_of_mass`) or scikit-image.
- SC7: empirical Pfa on noise-only frames must lie in the binomial CI of nominal Pfa (count before morphology; report after morphology separately).

## 2. Spectrograms (Step 1K)
- KTH segment = 5 range cells x 256 slow-time samples at 17 kHz (about 15 ms). Full-segment Doppler resolution about 66 Hz (about 0.13 m/s); a 64-sample window gives about 266 Hz. Choose window/hop for this length and **record them**.
- Antenna-scan envelope: strong signal sits in the middle of the segment (paper used indices 54-203). Record which azimuth range you use.
- Range cells: centre cell (index 2) or a combination; record it.
- Processing: STFT -> log-magnitude -> normalization -> 2D CFAR or thresholding in time-Doppler -> morphology to isolate body line and blade sidebands.
- Handcrafted features: sideband width, modulation cadence (flash rate), spectral entropy, body-line energy ratio, Doppler spread [S3].
- **One code path** for real and synthetic data.
- **No CFAR plot extraction on KTH segments**: target-centred, 5 range cells, no scene.

## 3. Video front end (Step 5)
`VideoFrame` -> ORB (or Lucas-Kanade optical flow) features -> RANSAC homography -> warp to align -> MOG2 background subtraction or frame difference -> Otsu threshold -> opening/closing -> connected components (size and shape filter) -> `VideoDetection` -> pixel tracker (reuse `tracker` core: Kalman CV + Hungarian) -> trajectory.
- Optional alternative detector: torchvision CNN. **No Ultralytics.**
- Supported conditions: sky background, single visible target (about >= 15-20 px [A]), fixed or slow camera, >= 720p, 24-30 fps, no scene cuts.
- Fail clearly: "no target found", "camera motion too fast", "scene cut detected". Never crash.
- Optional radar-conversion mode: pinhole model, user-selected field of view and target size (e.g. airliner wingspan about 35 m [A]) -> range estimate -> ENU trajectory -> `scenario-sim` adapter. Show assumptions in the UI.

## Exam
Noise-only frames: Pfa within CI; opening removes isolated false cells and closing joins a split target (hand-built masks); a known tone recovered at the right STFT bin; windowed Parseval holds; a synthetic moving blob on a panning background is detected after ego-motion compensation.

## Gates you feed
G1 (E1, SC7), G1K (spectrogram pipeline), G2 (same path on synthetic), G-V (E13).

## Do not
Apply the KTH classifier to video; tune CFAR on test data; let synthetic and real preprocessing diverge; import Ultralytics.

## Handoff
To `tracker` (plots), `classifier-ml` (spectrograms, features), `demo-web` (stage images, detections), `eval-bench` (E1, E13).
