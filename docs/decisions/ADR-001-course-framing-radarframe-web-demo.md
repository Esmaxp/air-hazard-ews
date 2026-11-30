# ADR-001: Course framing, RadarFrame, web demo, live-input exception, ownership

| | |
|---|---|
| Status | Proposed (approved at G0) |
| Date | 2026-11-30 |
| Scope | Whole project; ROADMAP v1.1 decisions D9, D10, D12 and Sections 6, 12 |

All decisions below are [A]. They change only through a new ADR.
**Section 4 is the only definition of the live-input exception.** Other documents refer to it and do not restate it.

## 1. Course framing
**Decision.** This is the Image Processing course project. The image-processing contribution must stay visible in code, report and demo:
1. Radar frames: CA/OS-CFAR, morphological opening/closing, connected-component labelling, centroid plot extraction.
2. KTH spectrograms: STFT, normalization, 2D CFAR or thresholding in the time-Doppler plane, morphology, handcrafted features, CNN.
3. Video front end: ego-motion compensation, background subtraction, Otsu thresholding, morphology, connected components (ADR-003).

The scope is not cut for the deadline; work is planned as ordered steps.
**Rationale.** The course grade depends on a visible image-processing core.
**Reverse if.** The instructor defines the course requirement differently.

## 2. RadarFrame
**Decision.** The default sensor path renders range-azimuth `RadarFrame` images. Plots are extracted by CFAR, morphology and connected-component labelling. A plot-level shortcut is kept for large benchmarks and must match the frame chain on Pd and false-plot rate (E1). `RadarFrame` carries no truth fields and no entity ids. Scene CFAR never runs on KTH (no scene, 5 range cells).
**Rationale.** Course requirement; it also makes CFAR Pfa measurable on images (SC7).
**Reverse if.** E1 shows the frame chain cannot meet nominal Pfa within its CI after tuning. Then the shortcut becomes the benchmark path and the frame chain stays as the demo and image-processing path, with the failure reported.

## 3. Web demo
**Decision.** A local web demo replaces `apps/demo/`:
- **Server:** A Python backend (FastAPI + WebSocket) streams `StreamMessage`s to a browser frontend in `apps/web/`.
- **Modes:** live synthetic, replay, video.
- **Backup:** A recorded MP4 is the fallback (SC6).
- **Labels:** The UI shows source labels ("spectrogram: real KTH recording, scene: synthetic"; "trajectory from video, radar simulated").
- **Truth:** Truth appears only through the truth-overlay channel served by `eval/`.

**Rationale.** The presentation needs "live data" that is organized and watchable.
**Reverse if.** The live mode fails on the presentation laptop at G-D. Then replay mode plus MP4 is shown (replay is on the never-drop list).

## 4. Live-input exception (canonical definition)
**Decision.**
1. No live sensor feed enters training, calibration or evaluation of any model, threshold or experiment. Webcam capture is not a data source.
2. Two demo inputs are allowed:
   - the synthetic real-time radar stream;
   - a video file processed by the video front end (ADR-003).
3. A demo input feeds only the demo and the alert pipeline at run time.
4. A video chosen by the instructor is used live only. It is never committed and never enters any data set.
5. The only permitted evaluation use of video files is the front end's own detection and tracking accuracy on a separate, licensed, hand-labelled set (SC8). The boundary is defined in ADR-003 Section 3.

**Rationale.** Live inputs have no truth and no controlled distribution. Letting them into training or evaluation would break the truth firewall and the frozen test discipline.
**Reverse if.** Never by convenience. Only a new ADR may change it, for example if the instructor requires a different definition of "live data".

## 5. Ownership and workflow
**Decision.**
- **Owners:** Every directory has one owner agent, as in the CLAUDE.md table.
- **New and earlier agents:** `demo-web` is a new agent (owns `src/airews/stream/`, `apps/web/`). `signal-processing` starts at Step 1, and `classifier-ml` starts at Step 1K.
- **Dispatch:** The lead (owner plus main session) is the sole dispatcher; subagents do not spawn subagents.
- **Sign-off:** The builder never signs off its own work; `qa-reviewer` does.
- **Changes elsewhere:** Requests to change another agent's directory go through handoff notes.

**Rationale.** Parallel agents need clear boundaries to avoid conflicting edits.
**Reverse if.** Coordination overhead blocks progress at a gate; the owner may then merge roles, recorded in a new ADR.
