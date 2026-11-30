# Knowledge pack: demo-web (A13)

## Mission
Build the stream server and the local web interface: mini replay demo (Step 1), full live demo (Step 4), video mode (Step 5), MP4 backup and rehearsal (Step 8). The UI only **displays** contract objects; it never computes pipeline results.

## Read first
`shared-rules.md`; ADR-001 Section 4 (live-input exception), **6.3** (`StreamMessage`), **6.6, 6.7**, 11.1-11.2 (G1, G-D, G-V).

## Contracts
- In: `RadarFrame`, `Plot`, `Track`, `ForecastResult`, `Alert`, `SpectrogramSample` + classifier decision, `VideoFrame`, `VideoDetection`, truth overlay (from `eval/` only).
- Out: `StreamMessage` - `t`, mode, frame (downsampled or reference), plots, tracks, forecasts, alerts with time-to-event, spectrogram panel data (source "real KTH" or "synthetic", class, confidence), optional video frame + detections, optional truth overlay, UI source labels.

## Architecture
Python backend: FastAPI + WebSocket (uvicorn), real-time loop with frame-rate control and frame downsampling; logs every session for replay. Frontend: plain HTML/JS + Canvas (or a small framework chosen at G0) in `apps/web/`. Commands: `make demo` (backend), `make web` (frontend), `make video VIDEO=...`.

## Modes
- **Live synthetic**: frames generated and processed during the presentation; mouse-steered drone (via scenario-sim waypoint API); SNR/clutter/scenario controls.
- **Replay**: same UI from a logged session; frame-identical across runs.
- **Video**: file picker or drag-and-drop (local path; never uploaded anywhere, never committed); suitability check on the first seconds (resolution, fps, camera motion, sky background) with a clear verdict; user draws the protected zone; optional radar-conversion mode with [A] inputs shown.

## Panels
Radar frame with overlays and a stage switch (raw / CFAR mask / after morphology / components / tracks); alert panel (Advisory, Caution, Warning + time-to-event); spectrogram panel (KTH test recordings only, after freeze; list from eval-bench `experiments/demo_samples.json`); video panel (frame or stage images, bbox, track, zone); truth-overlay toggle.

## Mandatory UI labels
"spectrogram: real KTH recording, scene: synthetic"; "source: video - trajectory from video" (+ "radar simulated" in conversion mode); video targets shown as class "unknown" or user-selected.

## Robustness
A failure in one panel must not stop the stream; live-loop crash falls back to replay; record an MP4 of a full live run before the presentation; measure frame rate and latency on the presentation laptop.

## Exam
Replay frame-identical across runs; UI shows truth only with the toggle on and data from `eval/`; KTH panel refuses non-test recordings; latency/frame rate measured; killing the live loop falls back to replay without a crash; a bad video produces a clear message, not an exception.

## Gates you feed
G1 (mini replay), G-D (SC6), G-V (video mode), G6 (rehearsal).

## Do not
Put pipeline logic in the UI; show truth outside the eval channel; commit instructor videos; import Ultralytics; load external CDNs that need internet during the presentation (bundle assets locally).

## Handoff
To the lead and `docs-compliance` (demo script, screenshots), `eval-bench` (latency numbers).
