# airews - Air-Domain Radar Hazard Early-Warning (synthetic-first)

Read this file at the start of every session. It is deliberately short; depth lives in `docs/ROADMAP.md`.

**Source of truth: `docs/ROADMAP.md` (v1.1, 2026-11-26).** If this file and the roadmap disagree, the roadmap wins; then fix this file.

## Course context
- This is the project for the **Image Processing (Görüntü İşleme)** course. Deadline: **2026-12-08** [A, owner to confirm].
- The scope is **not** cut because of the deadline. Work is planned as ordered **steps**, not weeks.
- **Image-processing contribution** (must stay visible in code, report and demo):
  1. Radar frames (`RadarFrame`): CA/OS-CFAR, morphological opening/closing, connected-component labelling, centroid plot extraction.
  2. KTH spectrograms: STFT, normalization, 2D CFAR or thresholding in the time-Doppler plane, morphology, handcrafted features, CNN.
  3. Video front end: ego-motion compensation (ORB or optical flow + homography), background subtraction (MOG2 or frame difference), Otsu thresholding, morphology, connected components.

## Language
- Talk to the project owner in **Turkish**.
- Code, identifiers, comments, docstrings, commit messages and ADRs are in **English**. Exception: the root `README.md` is in **Turkish** (owner decision).
- Final course report and presentation language: **pending owner answer** (ask the instructor). Internal docs and reports stay in English until decided.

## Mission
Forecast airspace hazards *before* they happen from synthetic radar data (with a classifier trained and tested on the real KTH radar recordings) and issue graded alerts with a measured lead time at a controlled false-alert rate. Show it live in a local web interface.

- **H1** protected-volume intrusion by a drone (core)
- **H2** loss of well-clear between a drone and a manned aircraft (core; DAIDALUS / DO-365 style as labeling oracle only)
- **H3** drone-vs-bird ambiguity = nuisance-alert control (core, as a metric)
- **H4** bird-strike corridor (stretch) | **H5** weather hazards (future work, out of scope now)

**Scope**: air domain only (small drones, birds, manned aircraft). No hardware, no sea/land/SAR/GPR, no Jetson/TensorRT.
**Live-input exception**: defined only in `docs/decisions/ADR-001` Section 4; the video data-use boundary (SC8) is in `ADR-003` Section 3. Do not restate them here.
**Detection and early warning for civil airspace protection only. Never add engagement, targeting or neutralization logic.**
Every result is a *simulation-validated method*. Never claim field performance.

## Headline metric and success criteria
**Lead time at a fixed false-alert rate** (early-warning recall vs false alerts per hour of benign traffic, per lead-time bucket). Not mAP.
- SC1 deterministic rerun from seed.
- SC2 H1 recall at lead >= 20 s at <= 1 false alert/h [A], with CIs, vs CV and IMM baselines.
- SC3 drone/bird classifier on real KTH with a recording-level split: **real-trained, synthetic-only and mixed** models reported side by side (gap reported, no minimum promised).
- SC4 ECE <= 0.05 [A]; conformal coverage within 2 pp of nominal in-distribution.
- SC5 every number traces to an experiment ID + config hash.
- SC6 the local web demo runs end to end (live mode and replay mode), with a recorded MP4 backup.
- SC7 CFAR empirical Pfa on noise-only frames lies within the CI of the nominal Pfa.
- SC8 video front-end detection and tracking accuracy reported on hand-labelled videos.

## Hard rules
1. **Contracts first.** `contracts/` is the only shared interface. Changes need an ADR (`docs/decisions/`) and a version bump.
2. **Single ownership.** Edit only your own directories (table below). Ask others via a handoff note.
3. **Truth firewall.** Only `src/airews/eval/` may read synthetic truth fields (simulators `scenario/`, `sensor/`, `frames/` may import `contracts.truth` to simulate; see ADR-004). `Plot`, `RadarFrame` and `VideoDetection` carry no truth and no entity ids. CI fails otherwise.
   **Exception:** class labels of real recordings (KTH) and of synthetic spectrograms may be read by `classify/` for offline training (consistent with ROADMAP 9.1). The web demo shows truth only through a channel served by `eval/` (truth-overlay toggle).
4. **Units/frames.** SI everywhere. Local ENU, radar at origin, metres. Angles in radians, time in seconds. Video front end works in pixels; any pixel-to-ENU conversion states its assumptions as [A] and shows them in the UI.
5. **Reproducibility.** Pass a `numpy.random.Generator` explicitly; no global seeds. Log seed + config hash + git commit.
6. **Splits** by `scenario_id` (synthetic) or `recording_id` (real). **Never random by sample.** Assert no overlap.
   KTH: `recording_id` = row index (0-129) of the data cell matrix. The paper split in column 5 is **not** used until recording overlap is tested; if used, only for comparison with the paper. Splits are class-balanced at recording level; classes with too few recordings are merged or reported as absent from test.
7. **Forecasters and risk modules consume tracker output (`Track`), never truth.**
8. **Only `data-curator` downloads data.** Record URL, date, version, licence, checksum in `docs/data_cards/`. Never say a dataset is accessible unless access was tested (status: verified | request-required | unavailable | deferred). Videos used in the repo need a recorded licence; instructor-chosen videos are used only live and are not committed.
9. **Baselines first.** Advanced models start only after the baseline passes its gate. A learned model must beat the strong classical baseline (IMM, handcrafted features) on held-out and OOD data, or it is dropped and the negative result is reported.
10. **No claim without evidence:** an experiment ID or a source tag `[S#]`. Label statements `[V]` verified, `[R]` from Research.md unchecked, `[A]` assumption (changeable only via ADR).
11. **Test data discipline.** Real-data test sets are touched only by `eval-bench`, after configs are frozen. Thresholds are chosen on validation data, then frozen. Never tune on the real test set. KTH samples shown in the demo come only from test recordings and only after configs are frozen.
12. **Circularity guard.** Generator and learned models must not share the same simplifying assumptions: several motion families, at least two held out for OOD, wider parameter ranges at test time, mandatory cross-family experiment (E12).

## Do NOT (corrections to `Research.md`, see ROADMAP section 3)
- Do not trust `Research.md` for dataset or tool claims. It is a broad multi-domain survey; the roadmap overrides it. Only its air-domain parts are relevant.
- **DIAT-uSAT** is access-by-request (not open). Optional only; never plan on it early.
- **Open Radar Initiative** is ground surveillance. Excluded from the air plan.
- **RadarSimPy**: pre-built module, free tier is very limited. Optional cross-check only, after licence review. Micro-Doppler simulator is in-house NumPy/SciPy.
- **YOLO + ByteTrack is not the tracking backbone.** Radar gives sparse plots; tracking backbone = **Stone Soup** (GNN, IMM, JPDA, GM-PHD). ByteTrack's two-stage association is an experiment only.
- **CNNs on images are allowed**: spectrograms, range-Doppler maps, radar frames and video frames. Use PyTorch / torchvision.
- **No Ultralytics** (AGPL-3.0) anywhere, including on radar images and video, unless the whole repo is released under AGPL-3.0.
- **No CFAR plot extraction on KTH segments.** They are target-centred with only 5 range cells; there is no scene. Scene CFAR runs on synthetic `RadarFrame`s; KTH image processing runs on spectrograms.
- **The KTH micro-Doppler classifier is not applied to video.** Video has no micro-Doppler; video-sourced tracks get class "unknown" or a user-selected class.
- No TensorRT/Jetson (use ONNX export + CPU latency benchmark). No SSDD/HRSID/RadarScenes/CARRADA/GPR.
- The Kaggle / Hugging Face "micro-Doppler aerial" sets are self-described synthetic: smoke tests only, never validation.

## Real data: KTH 77 GHz FMCW
- Verified 2026-11-26 [V] on the record page: Zenodo record 10.5281/zenodo.5511912, version v1.0 (`.mat`), file `data_SAAB_SIRS_77GHz_FMCW.mat`, 1.5 GB, md5 `5d4f212f27811a0b86049701894e1d46`, licence **CC BY 4.0** (cite Karlsson, Jansson, Hämäläinen, RadarConf 2022). A newer version (`.npy`, same data per the description) exists. `data-curator` pins one version, tests the download and checksum, and writes `docs/data_cards/kth_77ghz.md`.
- Structure: 130 x 6 cell matrix; each row is one measurement (= one recording); 75,868 segments in total. Each segment is 5 range cells x 256 azimuth samples (complex), about 15 ms. Columns: 1 label, 2 data, 3 range to centre cell, 4 time, 5 paper split, 6 field-of-view edge flag (edge segments are noise-filled).
- Labels: D1-D6 (drones), human_walk, human_run, seagull, pigeon, raven, black-headed gull, mixed gulls, heron, CR (corner reflector). Pigeon and raven have very few samples. The label map (raw label -> drone | bird | human | reflector) is fixed in ADR-002 before training.
- Radar: 77 GHz, 160 MHz bandwidth (about 1 m range resolution), 17 kHz PRF, mechanically scanning, 18 deg in 70 ms, 10 Hz scan rate, about 1 deg beamwidth. Rotor tip Doppler can alias at this PRF; the simulator must sample at PRF and model the antenna-scan amplitude modulation.

## Architecture (ROADMAP section 6, extended by ADR-001 and ADR-003)
- **Track P** (kinematic core): `Scenario` -> radar frame sim -> `RadarFrame` -> image processing (CFAR + morphology + CCL) -> `Plot` -> tracker -> `Track` -> forecaster -> `ForecastResult` -> risk-engine -> `HazardAssessment` / `Alert`. A plot-level sensor path (`Scenario` -> `Plot`) is kept for large benchmarks.
- **Track S** (signal): KTH `RawSegment` and micro-Doppler sim -> STFT / spectrogram processing -> classifier + calibration -> **confusion surrogate** (confusion vs SNR, dwell, aspect). Until Gate G2 Track P runs **class-agnostic**.
- **Video front end**: `VideoFrame` -> ego-motion compensation -> detection -> `VideoDetection` -> pixel tracker -> trajectory -> (optional, with [A] camera/size assumptions) radar frame sim -> Track P. UI label: "trajectory from video, radar simulated".
- **Web demo**: Python backend (FastAPI + WebSocket) streams `StreamMessage` (frame + plots + tracks + forecasts + alerts + spectrogram) to a local browser frontend. Modes: live synthetic, replay, video. Panels: radar frame with overlays, alert tiers with time-to-event, KTH spectrogram with class decision, controls (scenario, SNR, clutter, mouse-steered drone, truth overlay). UI label: "spectrogram: real KTH recording, scene: synthetic".
- Contracts: `Scenario`, `RadarFrame`, `Plot`, `Track`, `RawSegment`, `SpectrogramSample`, `VideoFrame`, `VideoDetection`, `ForecastResult`, `HazardAssessment`, `Alert`, `StreamMessage`.
- `SpectrogramSample` must record: source range cell(s), azimuth index range used (the KTH paper used 54-203), STFT window and hop, normalization.
- Forecast horizons T_h in {10, 30, 60} s [A]. Alert tiers: Advisory (60 s) / Caution (30 s) / Warning (10 s), with hysteresis.

## Agents and ownership (ADR-001)
Lead = the human owner + main session; the lead is the **sole dispatcher** (design so subagents need not spawn subagents). Subagent files live in `.claude/agents/<name>.md`.

| Agent | Starts at | Owns |
|---|---|---|
| `data-curator` | Step 0 | `data/`, `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md` |
| `scenario-sim` | Step 1 | `src/airews/scenario/`, `configs/scenarios/` |
| `radar-sensor-sim` | Step 1 | `src/airews/sensor/`, `src/airews/frames/` |
| `signal-processing` | Step 1 (moved earlier) | `src/airews/imgproc/`, `src/airews/dsp/`, `src/airews/video/` |
| `tracker` | Step 1 | `src/airews/track/` |
| `eval-bench` | Step 0 | `src/airews/eval/`, `experiments/`, `docs/reports/` |
| `demo-web` | Step 1 (new) | `src/airews/stream/`, `apps/web/` |
| `qa-reviewer` | all | read-only everywhere; writes `tests/planted_bugs/`, `docs/reviews/` |
| `classifier-ml` | Step 1K (KTH branch) | `src/airews/classify/` |
| `microdoppler-sim` | Step 2 | `src/airews/microdoppler/` |
| `forecaster` | Step 3 | `src/airews/forecast/` |
| `risk-engine` | Step 3 | `src/airews/risk/` |
| `docs-compliance` | Step 4 | `docs/` (except paths owned above), `README.md` |

`apps/demo/` is replaced by `apps/web/` (owner `demo-web`). The builder never signs off its own work; `qa-reviewer` does (verdict: approve | approve-with-conditions | block).

## Workflow
1. Lead writes a **task card** per dispatch (TASK-ID, Agent, Objective, Inputs, Outputs, Constraints, Acceptance, Do not). Template: ROADMAP 12.4.
2. Agent reads its knowledge pack `docs/knowledge/<agent>.md` and `docs/LESSONS.md` first.
3. Agent works in its own worktree (`isolation: worktree`), one branch per task.
4. Agent ends with a **handoff note** in `docs/handoffs/` (What was done / Where / Evidence / Assumptions changed / Open issues / Next agent needs).
5. Merge only when: tests green + `qa-reviewer` verdict posted + no contract change without an ADR.
6. After every step gate append to `docs/LESSONS.md` (what failed, why, which rule prevents it).

## Steps and gates (the owner decides go/no-go at each, from a one-page report by eval-bench + qa-reviewer)
Every step ends with something that can be shown in the web interface.
- **Step 0 Foundations (G0):** contracts v0.2 (incl. `RadarFrame`, `RawSegment`, `VideoFrame`, `VideoDetection`, `StreamMessage`), ADR-001..003, data cards (KTH download + checksum verified), CI, truth-firewall test, owner accepts scope and kill criteria.
- **Step 1 Track P v0 + mini demo (G1):** 200 deterministic scenarios; `RadarFrame` sim; CFAR + morphology + CCL chain; GNN+EKF tracker; E1 (incl. SC7); minimal web replay viewer showing frames, detections and tracks.
- **Step 1K KTH branch (parallel after G0, ADR-002):** loader, label map, recording-level split frozen, spectrogram pipeline, handcrafted-feature baseline then CNN, both real-trained; label-shuffle control at chance.
- **Step 2 Track S v0 (G2):** micro-Doppler simulator (PRF sampling, aliasing, antenna-scan modulation); E3; E4 with real-trained, synthetic-only and mixed arms; surrogate v0.
- **Step 3 Forecast and risk v0 (G3):** CV and IMM forecasters; hazard labels; E5, E7.
- **Step 4 Live web demo (G-D):** live mode, mouse-steered drone, alert panel, KTH test-recording spectrogram panel, replay mode, MP4 backup (SC6).
- **Step 5 Video front end (G-V):** ego-motion compensation, detection, pixel tracking, video mode in the UI, tested on a licensed set of varied videos with hand labels (SC8), clear failure messages.
- **Step 6 Integration (G4):** surrogate in the sensor sim, class-aware tracking and risk; E8, E9.
- **Step 7 Hardening (G5):** E6, E10, E11, E12; red-team closed; configs frozen.
- **Step 8 Release (G6):** report, demo, repository, data and model cards, licence table, presentation rehearsal.
Experiments E1-E12 (+ the video experiment) are **pre-registered before running** (ROADMAP 10.2). At least 5 seeds per learned config, bootstrap CIs, one frozen test set per experiment, every figure from a script taking an experiment ID.

## Kill criteria (dropping a model is a successful, documented outcome)
- Learned forecaster does not beat IMM on OOD ADE at horizons >= 10 s by >= 10%: drop it, keep IMM.
- Deep classifier does not beat handcrafted features under the SNR sweep (real-trained, on KTH test recordings): use handcrafted features in the surrogate.
- Class-aware risk does not reduce nuisance alerts: fall back to class-agnostic.
- Very large signal-level sim-to-real gap: increase randomization + real-background injection once; if still large, narrow claims to "method demonstration". (KTH has no target-free segments; the background-injection method is defined in ADR-002.)
- Video front end fails on most test videos: keep it as a documented limitation; the demo runs on synthetic + KTH.

## Scope-cut ladder (only if the owner decides; apply in this order)
1 drop H4 + S7 flocks -> 2 drop GM-PHD/MHT (keep GNN, IMM; JPDA only if needed) -> 3 drop Transformer/diffusion forecasters (keep GRU + IMM) -> 4 drop secondary validation sets (keep KTH) -> 5 drop E10 semi-real OpenSky (keep kinematic stats comparison) -> 6 reduce video mode to "fixed camera only".
**Never drop:** H1 with CV and IMM baselines, calibrated alert thresholds, lead-time vs false-alert curves, the image-processing chain (radar frame + KTH spectrogram), the real-trained KTH classifier and its sim-to-real report, the local web demo (replay mode is enough as a fallback). The video mode is **not** on this list.

## Definition of Done (all agents)
Tests added and green; docstring with assumptions marked `[A]`; metrics logged with experiment ID; handoff note written; `qa-reviewer` verdict for gate-relevant work. No invented or rounded results.

## Compliance
Radar detection/tracking is dual-use (Wassenaar, EU 2021/821); keep to published civilian concepts and public data; owner checks institutional rules before publishing code. Respect data terms: KTH CC BY 4.0 (attribution required), OpenSky research/non-commercial, Movebank per study, DAIDALUS NASA Open Source Agreement, video licences per file. Track every licence in `docs/LICENSES.md`.

## Commands (defined at G0)
`make test` | `make lint` | `make sim CONFIG=...` | `make exp ID=E1` | `make setup-demo` (once: torch extra) | `make demo` (backend, live mode) | `make web` (frontend) | `make video VIDEO=...`

## Where to look
- `docs/ROADMAP.md` (v1.1): sections 1-3 decisions and corrections; 5 data (5.6 KTH); 6-10 design (6.5 image processing, 6.6 video, 6.7 web demo); 11 steps and gates; 12-13 agents; 15 risks.
- `docs/decisions/ADR-001` (course framing, `RadarFrame`, web demo, live-input exception, ownership), `ADR-002` (KTH early start, label map, split, background method), `ADR-003` (video front end).
- `docs/knowledge/<agent>.md`, `docs/LESSONS.md`, `docs/data_cards/`.
- Claude Code mechanics change fast: check `/help` and the current docs before relying on a subagent frontmatter field.

## Current status (lead updates after every step)
- **Now (2026-12-02, late evening, ADR-006 as amended): Phase B, the KTH branch. T-6-21, T-6-10, T-6-11, T-6-12 and T-6-13 are merged; T-6-14 and T-6-15 have cards and are not dispatched.** Test baseline on `main` is now **630 passed, 3 xfailed** (was 372 this morning); `make lint` is red with **6** errors (was 17), none of them in Phase B code. **The owner switched accounts mid-evening: the entry point for the next session is `docs/handoffs/lead-2026-12-02-resume-2.md`.**
  - **T-6-21 (visual classifier v2) merged** (`aa118cb`): combined-validation macro-F1 0.5413 -> 0.9126 over two seeds (0.911 +- 0.003), bird recall 0.2593 -> 0.9232. The rule-9 kill criterion is recorded as **fired for v1** (0.5413 against the handcrafted baseline's 0.5406) and cleared by v2. v2 ships as `models/visual_classifier.pth`; v1 is the rollback. Carried-forward defect: the `background` class has no real-video clutter, so v2 calls thin dark structures on bright sky `bird` (the passenger dev clip regressed). Report `docs/reports/visual-classifier-v2.md`, evidence `experiments/E-visual-v2/`, handoff `docs/handoffs/T-6-21.md`.
  - **T-6-10 (KTH loader) merged** (`8d17d04`): per-recording cache (`data/kth/cache/v1/`, 1.5 GB, git-ignored), ADR-002 label map, `RawSegment` streaming. The data card is **verified** and every count is ours and matches the paper's Table I. Two facts that bind later tasks: the `.mat`'s single variable is **one compressed element**, so no reader can seek to a recording and the cache is the only lazy path; and the paper's column-5 split **mixes all 130 recordings** across its three splits, so it is never our split.
  - **Correction to the memory warning below:** a full `scipy.io.loadmat` was measured at **13.3 s / 1,564 MB peak working set**, not the several GB this file previously implied. The cache is still right, for cost per pass rather than infeasibility.
  - **T-6-11 (frozen split) merged**: `src/airews/data/manifests/kth_split_v1.json`, seed 20261202, **71 train / 15 val / 14 test** recordings of the 100 drone+bird recordings; 11 human + 19 CR recordings excluded with their ADR-002 role. `airews.eval.kth_split.load_kth_split(split)` is the **only** way to get membership. Verified by the lead from the cache: the split reproduces exactly, all 130 ids appear once, no recording spans two splits. Test ids: 3, 5, 13, 30, 39, 40, 74, 75, 79, 82, 83, 86, 92, 107. Limitations recorded, not hidden: pigeon and raven have one recording each and are forced to train (absent from val/test); **D3, D4, D5 and black-headed gull are absent from test**, so no per-type test claim is possible for them and leave-one-drone-type-out must be a separate partition; test is 5,617 drone vs **395 bird segments from 8 passes**, so metrics bootstrap over recordings, never segments.
  - **T-6-12 (spectrogram + time-Doppler image chain) merged**: `dsp/spectrogram.py`, `dsp/cadence.py`, `imgproc/tdoppler.py` (11 named stage images, Otsu **and** Doppler-axis CA-CFAR branches both always computed), `imgproc/features.py` (15 handcrafted features incl. the cadence group). Measured, not nominal: the CFAR's **empirical Pfa is 9.1e-4 at a nominal 1e-4** (Hann window + 87.5% overlap correlate neighbouring cells) — this is *not* SC7, which is radar-frame CFAR; after morphology 4/2000 noise-only segments keep a CFAR component vs 100/2000 for Otsu. **Rotor-tip Doppler aliases** at 17 kHz PRF: unambiguous ±16.55 m/s, an illustrative 0.12 m rotor at 6,000 rpm folds 4.6× over. Both verified independently by the lead. It also found a real bug: `scipy.ndimage.binary_closing` deletes the first and last time frame of a full-width line, so `tdoppler` pads and crops — **`imgproc/morphology.py` is unchanged, so the radar-frame chain still erodes at image borders (T-1-01's owner should know)**.
  - **Rule-11 incident, handled:** T-6-12 and T-6-11 ran in parallel, so the dev set was chosen before the split existed and **recording 3 (a test recording) was read** — aggregate statistics only, no parameter fitted on it. Its row in `experiments/E-tdoppler-v1/dev_summary.json` is quarantined (`use_as_evidence: false`) rather than deleted, and **T-6-14 must report the test metric twice: over all 14 test recordings and over the 13 without recording 3.** Re-freezing as `kth_split_v2` stays an owner decision. The dispatch order was the lead's error, not the agent's.
  - **T-6-13 (the real-trained KTH classifier) merged** (`34f7901`): **SC3's real-trained arm now exists.** The handcrafted baseline is the deliverable per ADR-006 §4a — validation segment macro-F1 **0.9343** [0.862, 0.964] bootstrapped over recordings, recording macro-F1 **1.000 (15/15)**, ECE 0.0206, 15 features, `hist_gb`, frozen config hash `95bcefef9918c8ca154cdedb3df847fb75071baab6f704d293ae29d5c582c79c`. Shuffle control: 20 permutations, 0 of 20 reach the true-label score (p <= 0.048). Report `docs/reports/kth-step1k-classifier.md`, evidence `experiments/E4-kth-baseline-v1/` and `E4-kth-cnn-v1/`, handoff `docs/handoffs/T-6-13.md`. **The handoff carries the frozen sentence, so T-6-14 is unblocked.**
  - **The gated CNN ran two arms and is dropped; the kill criterion fired.** The first head averaged the image over both axes and could not see Doppler position (0.9326); a unit test exposed that, and the fixed head scores **0.9771 ± 0.0012 over 5 seeds against the baseline's 0.9343 on clean validation** — but loses at **every** injected-noise level of the SNR sweep (−0.006 at +0 dB to −0.405 at +20 dB) with ECE collapsing to **0.72 at +15 dB against the baseline's 0.07**. The criterion is worded "under the SNR sweep", so the handcrafted model is what ships to the surrogate and **no CNN weights are exported or committed**. The report states that the winning head was chosen on validation and that its +0.043 is an upper bound, not an estimate.
  - **Two content-level duplicates in the published KTH data, both verified independently by the lead:** recordings **88 and 98 are the same 33 segments bit for bit under two different species labels** (`seagull` vs `black-headed gull`), so the dataset holds at most 129 independent measurements and any species-level KTH claim contains a contradictory pair; and recording **105's segments 114-119 are bit-identical to recording 104's 300-305**, which straddles train and validation (worth 0.0006 of macro-F1, measured in a dropped-segments arm). **`data-curator` owes `docs/data_cards/kth_77ghz.md` the 88/98 entry** (T-6-13 open issue 2; it did not edit the card, correctly, because it does not own it).
  - **The baseline is confidently wrong on empty sky:** 91% of 300 target-free noise segments are called `drone` at mean confidence 0.83. It is two-class with no reject option. **Detection must gate classification** everywhere — the demo and the surrogate must never ask for a class on an input detection did not confirm.
  - **Lead ruling on T-6-14's card:** the once-only rule now reads "**score** the test data exactly once", and the segment-overlap audit is **required** before the scoring run. Hashing produces no score, threshold or decision, so it cannot leak a result into a choice; and with two collisions already found among 86 train+val recordings, a test-side collision is likely, so finding it after the single scoring run is spent would be the expensive order.
- **(previous status line, kept for the plan dates) 2026-12-02, ADR-006 as amended:** Revised day plan (owner decision 2026-12-02, ADR-006 §4): **Phase B 12-02..12-03 (T-6-10..T-6-15)** -> Phase C video demo quality 12-04 -> **Phase D synthetic radar + E1/SC7 + H1 lead-time curve + replay, 12-05..12-06 (two days)** -> Phase E release 12-07..12-08. No buffer: the schedule uses the deadline day, so the next slip is an owner scope decision, not something to absorb silently.
  - **T-6-13's CNN is a gated stretch, not a deliverable** (ADR-006 §4a): the handcrafted-feature baseline is the deliverable; the CNN starts only after the baseline is trained, reported, shuffle-controlled and green, within the same day. Rule 9 and ADR-005 §6 already make the classical baseline the bar, so the CNN was never load-bearing for SC3's real-trained arm.
  - **IMM is not implemented and is reported as "not run"** (ADR-006 §4c). Phase D instead completes the CV-baseline lead-time vs false-alerts/h curve with bootstrap CIs. **SC2 will therefore be partially met** and the report must say which half is missing.
  - Why the day moved: a 2026-12-02 audit found `configs/scenarios/` empty and no trajectory generator in `scenario/` — Step 1's 200 deterministic scenarios were never built, so Phase D had four items (three of them never-drop) in one day.
  - Task cards written and committed: `docs/tasks/T-6-10-kth-loader.md`, `T-6-11-kth-split.md`, `T-6-12-kth-spectrogram.md`, `T-6-13-kth-classifier.md`. T-6-14/15 are written after T-6-12's handoff.
  - **KTH data verified 2026-12-02 [V]:** `data/kth/data_SAAB_SIRS_77GHz_FMCW.mat`, 1,500,217,675 bytes, md5 `5d4f212f27811a0b86049701894e1d46` measured locally and matching the record page. Header reads `MATLAB 5.0 MAT-file`, so it is **not** v7.3: `scipy.io.loadmat` reads it, `h5py` is not needed. Risk this created: a v5 cell array has no lazy read path. **Resolved by T-6-10 and measured:** one `loadmat` costs 13.3 s and 1,564 MB peak working set (it fits), and `data/kth/cache/v1/` now holds one `.npy` per recording so nothing downstream opens the `.mat`.
  - Phase A done (12-01): T-6-01 real classifier status + `make setup-demo`, T-6-02 file-dialog video picker with upload to `data/uploads/`. Sprint gate report: `docs/reports/sprint-2026-12-01-gate.md`. Plan file: `C:\Users\esma nur\.claude\plans\imdi-ba-tan-sona-bir-zippy-sundae-of-924f977b-8aa2-4ed5-8b04-d13a4bfb5455.md`.
- Demo setup: `make setup-demo` once (installs the `video-classifier` extra = torch CPU into `.venv`), then `make demo`. Without torch every box stays unclassified and the UI now says why.
- Merged on main: G0 contracts/ADR work, T-1-00/01 (RadarFrame render, CFAR chain), T-3-00/01/02 (GNN+EKF, CV, H1 risk), T-5-00..T-5-05, T-5-07, T-6-20 (AOD-4 data). qa-reviewer review of the sprint code and of T-6-01/02 is still pending. Open: T-5-06 handoff was never written; SC8 hand labels not done.
- **Merge audit, 2026-12-02 (commit `4ae2f6c`):** two agents' output had never reached main although their handoff notes, sitting in main, described it as done — **T-0-03** (`eval/splits.py`, `eval/metrics.py`, `experiments/runner.py`, 45 tests) and **T-0-04** (`tests/planted_bugs/`, 19 bug cases, and all four review documents; `docs/reviews/` was empty). Both are now on main. Consequences: T-6-11 shrank to freezing a manifest because `split_kth_recordings` already exists; the planted-bug drill is in the default suite and caught a live rule-5 violation (`classify/visual_trainer.py:273` seeds `np.random` globally — allowlisted **with its reason** plus a test that fails if the allowlist outlives the line); the three open qa findings F-03/F-04/N-01 are now visible as `xfail`. Before any step gate or dependent dispatch, run `git branch --no-merged main` and check for added-but-absent files — a handoff note is not evidence that its code is on main (see `docs/LESSONS.md`, 2026-12-02).
- Cleanup, 2026-12-02 (commit `ec1adac`; note `src/airews/dsp/` is no longer empty since T-6-12): 1.6 GB of untracked duplicates removed (caches, three byte-identical clips in `data/uploads/`, and 19 of 20 agent worktree **directories** — their branches are kept, so all history stays reachable). `make lint` was already red before this; 17 errors remain on purpose, 10 of them in `classify/visual_trainer.py` while T-6-21 edits it. `src/airews/dsp/` and `src/airews/microdoppler/` stay empty but now document why in their `__init__`.
- **Owner decision 2026-12-01 (supersedes the 2026-11-30 decision below; see ADR-005, ROADMAP §11.1/§15.2 2026-12-01 amendments): 5-day sprint (2026-12-01→2026-12-06, ~2 days buffer before 2026-12-08).** Video mode's scope is reinstated and extended, not just kept at fixed-camera/image-plane: the demo must detect/classify (airplane/helicopter/drone/bird, rejecting clouds)/track/tier-alert objects in an instructor video, tolerate camera motion (ego-motion compensation reinstated), and — the course-identity requirement — re-render the video-derived scene as a simulated `RadarFrame`, re-detect it through this project's own CFAR+morphology+CCL chain (new, under `imgproc/`), and issue alerts from that radar chain; both panels (video, simulated radar) shown live with every intermediate image visible. A new, separate visual (RGB) classifier is added in `signal-processing`'s `src/airews/video/` (never the KTH micro-Doppler classifier, which still never sees video — ADR-003 §4 unchanged). Contracts bumped to **0.3.0** (`VisualClass`, `VideoDetection.visual_class`/`visual_class_confidence`) — done, tests green. Dataset: Halmstad drone dataset (Zenodo 10.5281/zenodo.5500576, CC0) + existing `video_set.md` (cloud distractor class) — `data-curator` to verify+pull. Cut for this sprint: Step 2, Step 6, Step 7, forecaster variety beyond CV, full E1/SC7 statistical validation of the new radar chain (qualitative verification only this sprint); KTH stays in the project but is not on the 5-day critical path. See ADR-005 for full detail and kill criteria.
- Owner decision 2026-11-30 (superseded by the above, kept for history): deadline 2026-12-08 fixed, owner full-time. Video mode, image-plane/fixed-camera only (no ego-motion, no radar-conversion), was the never-drop item then. T-5-00 (signal-processing) and T-5-01 (demo-web) were dispatched this day to build that (now-superseded) scope; their code is being reused/extended under the 2026-12-01 decision, not discarded — see `docs/handoffs/T-5-00.md`/`T-5-01.md` once written.
- History (Step 0, kept for reference; G0 work is merged, formal G0 report not written):
- T-0-00 skeleton and tooling: done, awaiting owner review (`docs/handoffs/T-0-00.md`). Run tools as `python -m <tool>` (Windows Application Control blocks venv .exe shims). ADR-001..004 drafted in `docs/decisions/` (status Proposed, approved at G0). T-0-02b contracts v0.2.0 + truth-firewall test done (`docs/handoffs/T-0-02b.md`).
- T-0-01 (data-curator), T-0-03 (eval-bench), T-0-04 (qa-reviewer) all done, each in its own worktree, none merged yet. T-0-04 verdict: approve-with-conditions on contracts v0.2.0, 14 findings (`docs/reviews/contracts-v0.2.md` in worktree `agent-a3cbb951249a6a434`); F-01/F-02/F-07 were flagged "before G0 closes". **Owner decision 2026-11-30:** T-0-04 acceptance is the ROADMAP exam (12.5 item 3, 13 A6): "qa-reviewer finds >= 80% of planted bugs" — met, 9/9. The task card's "existing scanner alone >= 80%" wording is withdrawn (an import scanner cannot see behavioural bugs).
- T-0-02c (lead, in main worktree, uncommitted): closed F-01 (firewall scanner alias/dynamic-import/bypass-constructor blindness), F-02 (RadarFrame/Plot/VideoDetection now `typing.final`, block subclassing), F-07 (ADR-002 range-cell indexing corrected to 0-based). Contracts bumped to 0.2.1. ADR-002 and ADR-004 amended. `docs/handoffs/T-0-02c.md`. qa-reviewer re-review (`docs/reviews/T-0-02c.md`, commit c12303e): approve-with-conditions; F-07 closed, F-01/F-02 closed for the reported cases. G0 conditions N-02 and N-05 then fixed by the lead (not yet re-reviewed). Open before the first Step 1 producer merges: N-01, N-03, N-04 plus F-03..F-06, F-08.
- Next (plan `C:\Users\esma nur\.claude\plans\s-rada-ne-yap-lmal-soft-scone.md`): qa-reviewer reviews T-0-01 and T-0-03 (and checks N-02/N-05); merge T-0-02c -> T-0-04 -> T-0-03 -> T-0-01; G0 report.
- Done: ROADMAP v1.1 merged; knowledge packs in `docs/knowledge/` (one per agent + `shared-rules.md`).
- Pending before Step 0 closes: owner approval of ADR-001..004 and contracts v0.2, KTH md5 + per-class counts (file is downloaded), T-0-03, T-0-04, G0 report.
- Answered owner questions: course = Image Processing; scope not cut; plan by steps; demo = local web site, live synthetic stream + KTH + video file; real-data training on KTH.
- Open owner questions: report/presentation language; exact deadline (2026-12-08 assumed); GPU availability; institution rules; protected-site type; radar assumption (X-band surveillance vs 77 GHz) for the scene sim; review hours per week; agent teams or plain subagents.
