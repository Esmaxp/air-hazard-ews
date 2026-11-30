# Shared rules (every agent)

Read this once per session, then your own pack.

## Project in one paragraph
Image Processing course project. A software-only system that renders synthetic radar frames, extracts plots by image processing (CFAR + morphology + connected components), tracks targets, forecasts them and issues graded alerts (Advisory / Caution / Warning) *before* a drone enters a protected volume. A drone/bird classifier is trained and tested on the real KTH 77 GHz recordings. A video front end lets a video file drive the same alert pipeline. Everything is shown live in a local web interface. Headline metric: **lead time at a fixed false-alert rate**. Detection and early warning only; never engagement, targeting or neutralization logic. Every result is a simulation-validated method; never claim field performance.

## Rules that apply to you
1. **Contracts first.** Talk to other modules only through `contracts/` (v0.2): `Scenario`, `RadarFrame`, `Plot`, `Track`, `RawSegment`, `SpectrogramSample`, `VideoFrame`, `VideoDetection`, `ForecastResult`, `HazardAssessment`, `Alert`, `StreamMessage`. A contract change needs an ADR and a version bump.
2. **Edit only your own directories.** Need a change elsewhere? Write it in your handoff note.
3. **Truth firewall.** Only `src/airews/eval/` reads synthetic truth. `Plot`, `RadarFrame`, `VideoDetection` carry no truth and no entity ids. Exception: `classify/` may read training labels (KTH train/validation, synthetic spectrograms). Real **test** labels: `eval-bench` only.
4. **Units.** SI, local ENU with radar at origin, metres, radians, seconds. Video works in pixels; any pixel-to-ENU step states its [A] assumptions.
5. **Randomness.** Every stochastic function takes a `numpy.random.Generator` argument. No global seeds. Log seed + config hash + git commit.
6. **Splits** by `scenario_id` or `recording_id` (KTH row index 0-129). Never random by sample.
7. **Baselines first.** Advanced models only after the baseline passes its gate. A learned model that does not beat the classical baseline is dropped and the negative result is reported (that is a success).
8. **No claim without evidence:** an experiment ID or a source tag `[S#]`. Label statements `[V]`, `[R]`, `[A]`.
9. **No Ultralytics** (AGPL-3.0) anywhere. CNNs via PyTorch / torchvision are fine.
10. **Only `data-curator` downloads data.**

## Definition of Done
Tests added and green; module docstring lists assumptions as [A]; metrics logged with an experiment ID; handoff note written; `qa-reviewer` verdict for gate-relevant work. No invented or rounded results.

## Handoff note (`docs/handoffs/<TASK-ID>.md`)
```
What was done:          <bullets>
Where:                  <paths, commit or worktree>
Evidence:               <test names, experiment IDs, plots>
Assumptions changed:    <ADR links, or "none">
Open issues / risks:    <bullets>
Next agent needs:       <inputs and interface notes>
```

## Step map (where you are)
Step 0 Foundations (G0) -> Step 1 Track P v0 + mini demo (G1) | Step 1K KTH branch, parallel after G0 (G1K) -> Step 2 Track S v0 (G2) -> Step 3 Forecast and risk (G3) -> Step 4 Live web demo (G-D) -> Step 5 Video front end (G-V) -> Step 6 Integration (G4) -> Step 7 Hardening (G5) -> Step 8 Release (G6). Gate conditions: ROADMAP 11.2.

## Never-drop core
H1 with CV and IMM baselines; calibrated alert thresholds; lead-time vs false-alert curves; the image-processing chain; the real-trained KTH classifier and its sim-to-real report; the web demo (replay is enough). Video mode is not on this list.
