# Air-Domain Radar Hazard Early-Warning (Synthetic-First)
## Research-Backed Roadmap and Agent Operating Plan

| | |
|---|---|
| Version | 1.1 (supersedes 1.0 of 2026-11-21) |
| Prepared | 2026-11-26 |
| Context | Project for the **Image Processing (Görüntü İşleme)** course. Deadline 2026-12-08 [A, owner to confirm]. Scope is **not** cut because of the deadline; work is planned as ordered **steps**, not weeks. |
| Scope | Air domain only (small drones, birds, manned aircraft) |
| Data policy | Synthetic-first for scenes and hazards; the drone/bird classifier is **trained and tested on real KTH radar recordings** |
| Demo | Local web interface: live synthetic radar stream, real KTH spectrograms, and a video-file input (e.g. chosen by the instructor) |
| Execution model | Claude Code (CLI) with specialist subagents; the lead session is the human owner |
| Source report | `Research.md` (multi-domain radar report supplied by the project owner) |
| Companion files | `CLAUDE.md` (repository root), `docs/decisions/ADR-001` (course framing, `RadarFrame`, web demo, live-input exception, ownership), `ADR-002` (KTH early start, label map, split, background method), `ADR-003` (video front end) |

**Evidence labels used throughout this document**

- **[V]** Verified against the live source on the date given (2026-11-21 unless marked 2026-11-26). Re-verify before depending on it; `data-curator` owns this at Step 0.
- **[R]** Taken from `Research.md` and not independently re-checked.
- **[A]** Assumption or design choice of this plan. It must be validated by experiment and may be changed only through a decision record.
- Tags such as [S2] point to the source list in Section 16.

---

## Table of contents

0. How to use this document
1. Executive summary
2. Problem definition, scope and hazard taxonomy
3. Audit of `Research.md`: findings that change the plan
4. Literature review for the air domain (2018-2026)
5. Datasets, tools and data sources
6. System architecture and data contracts
7. Algorithm selection
8. Synthetic data design
9. Hazard labeling and alert logic
10. Evaluation protocol
11. Roadmap: ordered steps and gates
12. Agent operating model
13. Agent cards and ready-to-paste subagent files
14. Repository skeleton, `CLAUDE.md`, kickoff prompt
15. Risks, compliance, open questions
16. Sources

---

## 0. How to use this document

1. Read Sections 1-3 first (about ten minutes). They contain the decisions and the corrections to the original report.
2. Part I (Sections 4-5) is the evidence base. Each agent reads only the slice listed in its knowledge pack (Section 12.5), not the whole file.
3. Part II (Sections 6-11) is the design contract. Anything marked [A] can change, but only through `docs/decisions/ADR-xxx.md`.
4. Part III (Sections 12-15) is the operating manual for the agents: roster, cards, ready-to-paste subagent definitions, `CLAUDE.md`, and the kickoff prompt.
5. Copy this file to `docs/ROADMAP.md` in the repository. The lead session treats it as the source of truth.
6. **What changed in v1.1** (ADR-001..003): course framing and image-processing contribution (Section 1, D9); radar frame images (`RadarFrame`) with CFAR + morphology + connected-component labelling (Sections 6-8); KTH promoted from validation-only to the real training and test set of the classifier, with verified record details, label map and recording-level split (Sections 5.1, 5.6); a video front end (Section 6.6); a local web demo (Section 6.7); new success criteria SC6-SC8 and experiment E13; the 12-week plan replaced by ordered steps (Section 11); a new agent `demo-web` and earlier start for `signal-processing` and `classifier-ml` (Sections 12-13). Nothing from the v1.0 scope was removed.

---

# PART I - EVIDENCE

## 1. Executive summary

**Goal.** Build a software-only system that ingests synthetic radar data (with a drone/bird classifier trained and tested on public real recordings) and warns about airspace hazards *before* they happen: a drone entering a protected volume, or a drone and a manned aircraft losing safe separation. The system must report how early it warns (lead time) at a controlled false-alert rate, and it is shown running live in a local web interface.

**Course context.** This is the project for the Image Processing course. The image-processing contribution is explicit and must stay visible in code, report and demo:
1. **Radar frames** (`RadarFrame`, range-azimuth images): CA/OS-CFAR, morphological opening/closing, connected-component labelling, centroid plot extraction.
2. **KTH spectrograms**: STFT, normalization, 2D CFAR or thresholding in the time-Doppler plane, morphology, handcrafted features, CNN.
3. **Video front end**: ego-motion compensation (ORB or optical flow + homography), background subtraction (MOG2 or frame difference), Otsu thresholding, morphology, connected components, pixel tracking.

**Why this is possible without any device.** Hazard events in a simulator are known by construction, so the "ground truth future" needed to train and score early warning is free. Real recordings are scarce and rarely contain labeled near-misses. The literature supports synthetic-first work for the signal-level part: a CNN trained only on synthetic drone micro-Doppler gave reasonable results on real L-band radar data when the synthetic signals were driven by real motor-speed distributions and injected into real radar background [S16]. Physics-based simulators of drone micro-Doppler have been validated against measurements at S-band and 94 GHz [S17].

**Core decisions**

| ID | Decision | Rationale | Evidence |
|---|---|---|---|
| D1 | Hazard focus: protected-volume intrusion (H1) and loss of well-clear with manned traffic (H2). Drone-vs-bird discrimination is treated as false-alarm control (H3). | "Early" hazards need forecasting plus a risk definition. Birds and drones have overlapping RCS, so nuisance alerts are the main operational problem. | [S15], [S18], [S14] |
| D2 | Two parallel tracks. **Track P**: plots, tracking, forecasting, risk. **Track S**: micro-Doppler signal simulation and classification. They are coupled by a calibrated confusion surrogate. | Keeps the early-warning core fast to simulate while still using physics where it matters. | Section 6 |
| D3 | Tracking backbone is **Stone Soup** (GNN, IMM, JPDA, GM-PHD), not YOLO plus ByteTrack on images. ByteTrack's two-stage association idea is kept as an experiment. | Radar produces sparse measurement lists, not video frames. Stone Soup ships radar sensor models, clutter models, trackers and standard metrics. | [S11], [S12] |
| D4 | In-house NumPy/SciPy simulators for measurements and micro-Doppler. RadarSimPy only as an optional cross-check. | RadarSimPy is a pre-built module with a limited free tier (see Section 3). | [S23] |
| D5 | Real data: **KTH 77 GHz FMCW drone/bird dataset (open, CC BY 4.0) is the primary real training and test set of the classifier**; OpenSky ADS-B trajectories (free on request). Optional: LSS-FMCWR, multi-sensor Scientific Data set, RDRD. DIAT-uSAT is optional (access by request). | Public, citable, scriptable; a real-trained classifier is a stronger result than validation only. | [S2], [S13], [S4]-[S8] |
| D6 | Primary success metric: **lead time at a fixed false-alert rate**, not mAP. | That is what "early warning" means operationally. | Section 10 |
| D7 | Every learned component must beat a strong classical baseline (IMM, handcrafted features) on held-out and out-of-distribution data, otherwise it is dropped and the negative result is reported. | Deep models can lose to well-tuned classical filters on radar tracks. | [S19b], [S3] |
| D8 | Thirteen specialist subagents (A1-A13) started by step, plus the lead. Minimum viable team is six (lead, scenario-sim, radar-sensor-sim, tracker, eval-bench, qa-reviewer). | Controls coordination overhead. | Section 12 |
| D9 | **Image-processing core**: the sensor path renders `RadarFrame` images and extracts plots by CFAR + morphology + connected-component labelling; KTH spectrograms are processed as images; video frames go through a classical optical front end. A plot-level shortcut is kept for large benchmarks. | Course requirement; also makes CFAR Pfa measurable on images (SC7). | ADR-001, Sections 6-8 |
| D10 | **Local web demo**: Python backend (FastAPI + WebSocket) streams frames, plots, tracks, forecasts, alerts and spectrograms to a browser frontend. Modes: live synthetic, replay, video. Recorded MP4 backup. | "Live data" during the presentation; organized and watchable. | ADR-001, Section 6.7 |
| D11 | **KTH early start**: the real-data classifier branch starts right after G0, in parallel with Track P. Recording-level split, frozen label map. | Gives a real-trained model early; independent of Track P. | ADR-002, Section 5.6 |
| D12 | **Video input**: a video file (e.g. chosen by the instructor) feeds the alert pipeline through the optical front end. Trajectory comes from video; radar is simulated from it. Video never enters training or evaluation sets. Not on the never-drop list. | Lets the instructor choose the demo input; classical image processing at the centre. | ADR-003, Section 6.6 |

**What the evidence does not support.** With no hardware, every result is a *simulation-validated method*. The final report must not claim field performance. Sim-to-real is measured on public recordings and reported as a gap, not hidden. The video mode is an optical demonstration input, not radar data, and is labelled as such in the interface.

**Plan at a glance.** Ordered steps 0-8 with gates (Section 11), a KTH branch (Step 1K) that runs in parallel after G0, a mini web demo already at Step 1, and a scope-cut ladder (Section 15) that keeps a publishable core (H1 + IMM + calibrated alerts + image-processing chain + real-trained KTH classifier + web demo) even if time runs out.

---

## 2. Problem definition, scope and hazard taxonomy

### 2.1 Problem statement

Given synthetic radar-like observations of airspace (plus public real recordings for validation), forecast hazardous events before they occur and issue graded alerts with sufficient lead time, while keeping false alerts on benign traffic (birds, passing aircraft, drones that approach and turn away) below a stated rate.

### 2.2 Scope

| In scope | Out of scope |
|---|---|
| Synthetic scenarios of drones, birds, manned aircraft | Any physical hardware; live sensor feeds into training, calibration or evaluation (see exception below) |
| Radar frame (`RadarFrame`) simulation and image processing (CFAR, morphology, connected components); plot-level shortcut for large benchmarks | Sea and land domains, SAR, InSAR, GPR |
| Physics-based micro-Doppler simulation; classification trained and tested on real KTH recordings | Weather hazard nowcasting (kept as future work, uses real NEXRAD data) [R] |
| Multi-target tracking | Jetson/TensorRT deployment (replaced by ONNX export plus CPU latency benchmark) |
| Trajectory forecasting with calibrated uncertainty | Engagement, targeting or neutralization functionality of any kind |
| Hazard probability, time-to-event, graded alerts | Real-time certified safety use |
| Benchmarks, ablations, sim-to-real validation | Ultralytics YOLO (AGPL-3.0) anywhere, including on video |
| Video front end: optical detection and tracking from a video file, feeding the alert pipeline | Micro-Doppler classification of video-sourced targets (video has no micro-Doppler) |
| Local web interface: live synthetic stream, replay, video mode, MP4 backup | Webcam capture as a data source |

**Live-input exception.** Defined only in `docs/decisions/ADR-001` Section 4; the video data-use boundary (SC8) is in `ADR-003` Section 3.

The project is **detection and early warning for civil airspace protection only**.

### 2.3 Hazard taxonomy

| ID | Hazard | Ground-truth rule (from simulator truth) | Status |
|---|---|---|---|
| H1 | Protected-volume intrusion (e.g., airport approach cone, critical site) | First time a drone's true position is inside the volume V | Core |
| H2 | Loss of well-clear between a drone and a manned aircraft | First time separation criteria are violated; reference logic is DAIDALUS / RTCA DO-365 style well-clear [S14]; simplified cylinder as fallback | Core |
| H3 | Drone-bird ambiguity (nuisance, not a hazard) | Bird tracks that would trigger alerts if mis-classified | Core as a metric |
| H4 | Bird-strike corridor risk | Bird or flock track crosses a defined approach corridor | Stretch |
| H5 | Weather hazards (wind shear, microburst) | Needs real NEXRAD data | Future work |

### 2.4 What "early warning" means here

- **Forecast horizons** T_h in {10, 30, 60} seconds [A].
- **Lead time** L = t_event - t_first_valid_alert. A valid alert is one that stays active until the event (hysteresis rules in Section 9).
- **Alert tiers**: Advisory, Caution, Warning, each with its own probability threshold and persistence rule.
- The headline plot is **early-warning recall versus false-alert rate per hour of benign traffic**, per lead-time bucket.

### 2.5 Success criteria (testable)

| ID | Criterion |
|---|---|
| SC1 | The whole pipeline reruns deterministically from a seed to a report on a laptop or Colab. |
| SC2 | On held-out scenarios, report early-warning recall at lead >= 20 s for H1 at a false-alert rate of <= 1 per hour of benign traffic [A], with confidence intervals, against CV and IMM baselines. |
| SC3 | The drone/bird classifier is evaluated on held-out real KTH recordings with a recording-level split. **Real-trained, synthetic-only and mixed** models are reported side by side, and the sim-to-real gap is reported. No minimum is promised. |
| SC4 | Alert probabilities are calibrated on held-out data (ECE <= 0.05 [A]); conformal region coverage is within 2 percentage points of nominal on in-distribution tests. |
| SC5 | Every number in the final report traces to an experiment ID and a config hash. |
| SC6 | The local web demo runs end to end in live mode and replay mode on the presentation laptop, with a recorded MP4 backup. |
| SC7 | On noise-only radar frames, the empirical CFAR Pfa lies within the confidence interval of the nominal Pfa. |
| SC8 | Video front-end detection and tracking accuracy is reported on a licensed, hand-labelled set of varied videos (E13). |

---

## 3. Audit of `Research.md`: findings that change the plan

`Research.md` is a good broad survey and its overall layering (data, preprocessing, detection, tracking, alerting), baselines-first mindset and metric list are kept (its 12-week format is replaced by ordered steps in v1.1). For the air-domain, early-warning focus, several statements need correction or replacement. Items 1, 2 and 3 matter most.

| # | Statement in `Research.md` | Finding | Consequence for this plan |
|---|---|---|---|
| 1 | DIAT-uSAT listed as "Public / IEEE Dataport" and "excellent for ViT/CNNs" [R] | The dataset is real and has 4,849 micro-Doppler spectrogram images from an X-band (10 GHz) **CW** radar [V]. The Dataport page says the `.mat` files are obtained by emailing the authors from an institutional address for educational access, and many visitors are asking for access in the comments [V] [S8]. | Not a day-one dataset. Demoted to optional. Use the open KTH dataset first. |
| 2 | Open Radar Initiative described as a drone-vs-bird micro-Doppler resource [R] | The initiative's dataset is a **ground-surveillance** setting (stationary radar, moving targets) built on automotive FMCW transceivers [V] [S9]. | Excluded from the air plan. |
| 3 | RadarSimPy recommended for drone micro-Doppler simulation, implied to be a normal Python package [R] | It is distributed as a **pre-built module placed in the project folder**, and without a license file it runs in a limited free tier [V] [S23]. A secondary documentation source lists the free limits as 2 targets, 1 transmit channel, 1 receive channel and 8 mesh faces per model [S23]. | Cannot model a realistic multi-rotor mesh in the free tier. Use an in-house simulator; RadarSimPy is optional for cross-checks after license review. |
| 4 | Unified YOLOv11n detector plus ByteTrack for tracking [R] | ByteTrack is designed for video boxes. Radar yields sparse plots with range, angle and Doppler. Classical multi-target tracking (CFAR to plots to GNN/IMM/JPDA/PHD) is the standard and Stone Soup provides it with OSPA/GOSPA/SIAP/CLEAR-MOT metrics [V] [S11]. Ultralytics YOLO is AGPL-3.0 and trained or fine-tuned models are covered too [V] [S22]. | Tracker backbone is Stone Soup. ByteTrack's idea (use low-score detections in a second association pass) is tested as an experiment. **CNNs on images are allowed** (spectrograms, range-Doppler maps, radar frames, video frames) with PyTorch / torchvision. What is excluded is YOLO + ByteTrack as the tracking backbone, and the Ultralytics package anywhere unless the whole repo is released under AGPL-3.0. |
| 5 | Jetson Orin Nano and TensorRT INT8 benchmark [R] | No device is available. | Replace with ONNX export and CPU latency benchmark; TensorRT is a stretch item. |
| 6 | Sea and land domains | Out of scope by owner decision. | Dropped. SSDD/HRSID, RadarScenes, CARRADA, GPR are not used. |
| 7 | "All listed datasets have been fully verified" [R] | Items 1 and 2 are not accurate as stated. | A data-verification gate (G0) runs before anything depends on a dataset. |
| 8 | SVMD plus ViT reaches >97% drone-vs-bird accuracy [R] | Plausible on its source dataset, but a 2026 study on the KTH data argues that deep models can be unreliable in low-SNR, data-constrained regimes and benchmarks ten handcrafted physics-motivated features instead [V] [S3]. | Keep a strong handcrafted-feature baseline. Deep models must beat it under SNR sweeps. |
| 9 | Gap analysis: false-alarm guarantees are underexplored [R] | Agreed, and conformal prediction for trajectory forecasting is an active area [V] [S20]. | Adopted as design element: calibrated alerts (Sections 7, 9). |
| 10 | Export-control and dual-use note [R] | Still relevant for any publication of radar tracking software. | Kept in Section 15; confirm with your institution. |
| 11 | OpenCV visualization GUI and demo video (Research.md plan, Weeks 9-12) [R] | v1.0 had reduced this to a replay dashboard at the end. | Brought back as the local web demo (D10), with a mini demo already at Step 1 and an MP4 backup. OpenCV is used in the video front end (Apache 2.0). |
| 12 | KTH dataset not mentioned in `Research.md` | The open KTH 77 GHz set is the best-fitting real air-domain data found [V 2026-11-26] [S2]. | Primary real training and test data for the classifier (D5, D11). The ">97% with ViT" figure in `Research.md` refers to other data and is not an expectation for KTH. |

---

## 4. Literature review for the air domain (2018-2026)

### 4.1 Radar sensing of small UAVs

- Reported RCS values for consumer drones are small: typically about -15 to -20 dBsm in X-band and below -20 dBsm at 30-37 GHz, with strong dependence on aspect and frequency [V] [S15a].
- A compact-range study at 15 and 25 GHz found that a generalized extreme value distribution fits small-drone RCS well [V] [S15b]. A 24 GHz thesis compared Swerling I/III, gamma, Weibull and log-normal models for commercial drones and found Weibull or Swerling III competitive [V] [S15c].
- Small drones and birds have **similar RCS**, so RCS alone cannot separate them and birds raise false-alarm rates [V] [S15b], [S18].

**Design consequence.** The generator must randomize RCS with heavy-tailed fluctuation and let drone and bird distributions overlap. Discrimination has to come from micro-Doppler, kinematics and track persistence.

### 4.2 Micro-Doppler physics and classification

- Rotor blades and flapping wings modulate the return around the body Doppler, producing sidebands whose structure differs by target type.
- Typical pipeline: STFT spectrogram, then a CNN or Transformer classifier. Lightweight CNN designs exist for small aerial targets [S8]; multi-sensor datasets now combine CW, FMCW and RF channels [V] [S5].
- The KTH 77 GHz record page [V 2026-11-26] [S2] lists six drone types (D1-D6); seagull, black-headed gull, a mixed-gull class, pigeon, raven and heron; humans walking and running; and a corner reflector. Pigeon and raven have very few samples. (v1.0 said "six bird species"; that is not accurate.)
- A 2026 analysis on the KTH dataset compares ten handcrafted features under controlled signal degradation, arguing that learned models are fragile when SNR is low and data are scarce [V] [S3].

**Design consequence.** Keep handcrafted features (sideband width, modulation cadence, spectral entropy and similar) as a baseline and run SNR sweeps for every classifier.

### 4.3 Synthetic micro-Doppler and sim-to-real

- A simple radar-signal model driven by genuine drone motor-speed recordings reproduces blade-sideband structure; synthetic drone signals injected into real radar background were compared with real L-band spectrograms, and a CNN trained only on synthetic data gave reasonable rotor flash-rate estimates on real measurements [V] [S16].
- A University of Birmingham study reports training a bird-drone classifier with synthetic spectrograms and testing on real radar data [V] [S16].
- Thin-wire electromagnetic models developed at TU Delft show good agreement with measured multi-propeller drone micro-Doppler [V] [S17]. A CAD-based millimetre-wave simulation framework was validated with a purpose-built 94 GHz radar over a wide range of elevation angles [V] [S17].
- For micro-Doppler specifically, physics-based simulation is preferred over image-style GAN augmentation, because GAN variations can be physically meaningless [V] [S26].

**Design consequences.**
1. A synthetic-first micro-Doppler study is legitimate, provided real validation is included.
2. Three tricks carry most of the transfer: realistic parameter distributions (rotor speeds, blade counts), injection into real background or noise, and domain randomization.
3. The simulator must model sampling at the radar's pulse repetition frequency, because rotor tip Doppler can alias (Section 8.5).

### 4.4 Detection and multi-target tracking

- Classical chain: CFAR detection, plot extraction, data association, filtering (EKF/UKF/IMM), track management.
- Stone Soup (Dstl, Python) provides radar sensor models (bearing-range, elevation-bearing-range, range-rate), clutter models, associators (nearest neighbour, GNN, JPDA), PHD-family filters and metrics (OSPA, GOSPA, SIAP, CLEAR-MOT) [V] [S11]. Published studies use it for airborne targets in clutter with JPDA and SIAP/GOSPA metrics, and for ADS-B-based tracking [V] [S12].
- A neural state estimator (KalmanNet) was compared with an IMM filter on automotive radar data and was less accurate and less stable [V] [S19b].

**Design consequence.** IMM is the baseline to beat. Learned tracking is out of scope; learned *association gating* using class likelihoods is in scope as an experiment.

### 4.5 Trajectory forecasting for UAVs

- Kalman-family prediction is the standard baseline. Deep models (GRU, LSTM, LSTM with attention, Transformers) are reported for UAV and urban-air-mobility trajectories [V] [S19d], [S19e].
- A Temporal Fusion Transformer outperformed a Kalman filter by a factor of up to 1.3 for horizons up to 10 s in an optical UAV tracking study [V] [S19a].
- Generating synthetic training data for UAV trajectory prediction has been studied [V] [S19c]. Diffusion-based multimodal UAV trajectory prediction is emerging [V] [S27].
- Most of these studies use GPS or optical tracks, not radar tracks with measurement noise, so transfer to noisy radar tracks is an open question.

**Design consequence.** Forecasters are trained and tested on **tracker output**, never on ground truth. Learned models must beat IMM on held-out maneuver families, or they are dropped.

### 4.6 Conflict and intrusion risk

- RTCA DO-365 defines "well-clear" for unmanned aircraft detect-and-avoid. NASA's DAIDALUS is the open-source reference implementation (C++ and Java, NASA Open Source Agreement) with detection, alerting and maneuver-guidance logic; its violation prediction assumes non-maneuvering trajectories within a lookahead time [V] [S14].
- DAIDALUS is ownship-centric (the avoiding aircraft carries the logic). This project uses its definitions as a **labeling oracle and vocabulary**, not as a compliance claim.

### 4.7 Uncertainty, calibration and false-alarm control

- Conformal prediction can wrap black-box trajectory forecasters with finite-sample coverage guarantees under exchangeability; quantile-regression-based conformal sets have been used for safe planning [V] [S20].
- Exchangeability holds only inside the training scenario distribution, so out-of-distribution scenarios must be reported separately. Adaptive conformal methods are a stretch goal.

### 4.8 Synthesis: gaps this project targets

1. Integrated early-warning evaluated by **lead time versus false-alert rate**, rather than component metrics only.
2. **Class-aware risk**: using calibrated drone-vs-bird likelihoods to suppress nuisance alerts.
3. **Calibrated alerts** with statistical coverage checks.
4. **Honest sim-to-real accounting** using public recordings and real manned-aircraft tracks.

---

## 5. Datasets, tools and data sources

All "Access" entries marked [V] were checked on 2026-11-21 (KTH re-checked on 2026-11-26). **Re-verify before depending on them**; the `data-curator` agent owns this (Section 13, A1).

### 5.1 Real radar recordings (training, test and validation)

| Dataset | Signal | Size, format | Targets | Access | Role | Notes |
|---|---|---|---|---|---|---|
| **KTH 77 GHz FMCW drone/bird/human dataset** (Zenodo 10.5281/zenodo.5511912, v1.0) [V 2026-11-26] [S2] | 77 GHz FMCW, mechanically scanning antenna (18 deg in 70 ms, 10 Hz scan rate); SAAB SIRS 1600, 160 MHz bandwidth, about 1 m range resolution, 1 degree azimuth beamwidth, 17 kHz PRF [V] [S2], [S3] | v1.0: one file `data_SAAB_SIRS_77GHz_FMCW.mat`, 1.5 GB, md5 `5d4f212f27811a0b86049701894e1d46` [V 2026-11-26]. A newer version (`.npy`, same data per the description) exists; size not yet verified | D1-D6 drones, human walk/run, seagull, black-headed gull, mixed gulls, pigeon, raven, heron, corner reflector (see 5.6) | Open, **CC BY 4.0** (cite Karlsson, Jansson, Hämäläinen, RadarConf 2022) [V 2026-11-26]. Pin one version; download and checksum not yet tested | **Primary real training and test set** for the classifier (Track S); also the reference for sim-to-real | 130 rows = 130 recordings, 75,868 segments: **split by recording, never by sample**. The related paper used azimuth indices 54-203 (150 of 256 sweeps) [V] [S2]. Details in 5.6. |
| **LSS-FMCWR-1.0** (Science Data Bank, DOI 10.57760/sciencedb.radars.00017, V4, April 2026) [V] [S4] | Multi-band FMCW | See record page | Six rotary-wing drones hovering at certain range cells | Public | Secondary validation, multi-band robustness | Hovering only; a 2.0 multi-band multi-angle version exists. |
| **Time-synchronised multi-sensor drone dataset** (Scientific Data, 2026) [V] [S5] | CW radar, FMCW radar, RF receiver; raw and range-Doppler processed | See paper | Drone models at several distances | Public per article | Secondary, multi-modality | Check licence and file layout first. |
| **RDRD / Real Doppler RAD-DAR** (Kaggle) [V] [S6] | 8.75 GHz FMCW, 500 MHz bandwidth, 8x8 array | See Kaggle page | Drones | Kaggle terms | Optional | Used in a 2025 MDPI lightweight-CNN study. |
| **DIAT-uSAT** (IEEE DataPort, DOI 10.21227/1x2q-8v62) [V] [S8] | 10 GHz CW, 4,849 spectrogram images | `.mat` | RC plane, rotors, bionic bird, mini-helicopter | **By request** (educational access email) | Optional | Do not plan on it before Step 2. |
| **RRN-ATR-Net** (IEEE DataPort) [V] [S7] | TI AWR1642 with DCA1000EVM | 1,200 samples | Quadrotor, fixed-wing, helicopter, bionic bird | Check access | Optional (non-drone classes) | |
| Kaggle "Micro-Doppler Aerial Classification" and a Hugging Face helicopter set | **Self-described synthetic** toy data | Small | Bird, drone, aircraft, stealth UAV | Open or login | **Do not use for validation** | Three features per time step; only useful as a smoke test [V] [S10]. |

### 5.2 Trajectory and context data (kinematic realism)

| Source | What | Access | Role | Notes |
|---|---|---|---|---|
| **OpenSky Network** historical ADS-B / Mode S [V] [S13] | Manned-aircraft state vectors and tracks | Free access through Trino after applying under "My OpenSky"; Python via `pyopensky` and `traffic` | Realistic approach corridors, speeds, turn rates for H2; "semi-real" tests by rendering real tracks through the sensor simulator | Research and non-commercial terms; request narrow queries, not whole days. |
| **Movebank** open studies [V] [S24] | Bird GPS tracks | Per-study terms; API and download | Bird speed, turn and altitude statistics; H4 stretch | Read terms per study. |
| **PX4 / ArduPilot software-in-the-loop** [A] | Simulated multirotor flight with wind and gusts | Open-source tools | Drone trajectories beyond kinematic models (stretch) | Setup effort must be timeboxed. A public Hugging Face dataset of PX4 simulation flights exists [V] [S25]. |
| Small real UAV logs: KIOS telemetry (18 flights, 10 Hz), DronePropA (130 flights) [V] [S25] | GPS and IMU logs | Open | Sanity checks of drone kinematic statistics | Small; not for training. |
| NOAA NEXRAD Level II on AWS [R] | Weather radar volumes | Open | Future work H5 only | Out of scope now. |

### 5.3 Simulation and algorithm tooling

| Tool | Use | Notes |
|---|---|---|
| **Stone Soup** (Dstl, Python) [V] [S11] | Radar sensors, clutter, trackers, metrics | Track P backbone. Check licence in the repository. |
| **NumPy / SciPy / PyTorch** [A] | In-house measurement and micro-Doppler simulators, DSP, models | |
| **DAIDALUS** (NASA, C++/Java) [V] [S14] | Well-clear labeling oracle for H2 | NASA Open Source Agreement. Read the thresholds from its configuration files rather than hard-coding them. |
| **RadarSimPy** [V] [S23] | Optional cross-check of micro-Doppler | Pre-built module; free-tier limits; review the licence first. |
| `pyopensky`, `traffic` [V] [S13] | OpenSky access | |
| MLflow or Weights and Biases, DVC, Hydra [A] | Experiment tracking, data versioning, configs | Pick one of each at G0. |
| Conformal prediction [A] | Split conformal implemented in-house (about 50 lines); a library is optional | |
| **OpenCV** [A] | Video I/O, ORB / optical flow, homography, MOG2, Otsu, morphology, connected components, MP4 recording | Apache 2.0; record the version in `docs/LICENSES.md`. |
| **SciPy `ndimage` / scikit-image** [A] | Morphology and connected-component labelling on radar frames and spectrograms | Check licences at G0. |
| **PyTorch / torchvision** [A] | CNN classifier on spectrograms; optional CNN detector on video frames | No Ultralytics. |
| **FastAPI + WebSocket (uvicorn)** [A] | Web demo backend streaming `StreamMessage` | Check licences at G0. |
| Frontend (plain HTML/JS with Canvas, or a small framework chosen at G0) [A] | Web demo UI | Keep dependencies few; record licences. |

### 5.4 Deliberately excluded or deferred

SSDD, HRSID, OpenSARShip, AIR-SARShip, Sentinel-1 spill sets (sea); RadarScenes, CARRADA, RADIATE, GPRBase (land); Open Radar Initiative (ground surveillance); Ultralytics YOLO (AGPL-3.0); TensorRT INT8 (no device).

### 5.5 Data governance rules

1. Only `data-curator` downloads data. Every download is logged with URL, date, version, licence, checksum, and a data card in `docs/data_cards/`.
2. Splits are by `scenario_id` (synthetic) or `recording_id` (real), never random by sample.
3. Real-data test sets are touched only by `eval-bench` after configs are frozen. KTH samples shown in the demo come only from test recordings and only after configs are frozen.
4. Licences are tracked in `docs/LICENSES.md` for every dataset, dependency and committed video.
5. Videos committed to the repository need a recorded licence. Instructor-chosen videos are used live only and are never committed or used for training or evaluation.

### 5.6 KTH dataset: structure, labels and split rules (ADR-002)

**Structure** [V 2026-11-26] [S2]. A 130 x 6 cell matrix. Each row is one measurement (one recording) holding several scan segments; 75,868 segments in total.

| Column | Content |
|---|---|
| 1 | Label string |
| 2 | Complex data, 1280 rows x one column per segment = 5 range cells x 256 azimuth samples (first 256 = first range cell). 256 azimuth samples = about 15 ms and about 3.9 deg |
| 3 | Range in metres to the centre range cell (third index) |
| 4 | Time in seconds to segment centre (azimuth index 128). About 100 ms between segments; gaps exist when the target was outside the field of view or indistinguishable from noise |
| 5 | Split used in the paper (1 train, 2 validation, 3 test) |
| 6 | Field-of-view edge flag; edge segments are truncated in azimuth and filled with noise (67 of 75,868 segments) |

**Segment counts** (paper Table I [S2]; `data-curator` reproduces them from the file): D1 6,921, D2 9,555, D3 10,212, D4 8,735, D5 12,093, D6 11,252 (drones 58,768); birds 7,792; humans 6,028; corner reflector 3,280; total 75,868. Drones are about 77% of all segments, so splits are class-balanced and metrics are per class or balanced. The paper also states a total dwell of 9 ms with about 4 ms inside the 3 dB beam, a ±9 deg field of view and 150 azimuth samples (about 2.3 deg). Details and DOIs: `docs/data_cards/kth_77ghz.md`.

**Loading.** `scipy.io.loadmat` for v1.0 (`.mat`), `numpy` for the newer `.npy` version. 1.5 GB: check memory; use memory mapping or per-row loading if needed.

**Label map** (fixed in ADR-002 before any training):

| Raw label | Project class |
|---|---|
| D1-D6 | drone |
| seagull, black-headed gull, pigeon, raven, heron | bird |
| seagull and black-headed gull (mixed) | bird (flock); decision in ADR-002 whether to keep or exclude |
| human_walk, human_run | human (kept as a third class for a confusion test, or excluded; decision in ADR-002) |
| CR (corner reflector) | reflector (calibration and sanity checks; not a training class) |

**Split rules.**
1. `recording_id` = row index (0-129).
2. Our main split is recording-level and class-balanced, frozen before any model selection. Assert no recording appears in two splits.
3. Classes with too few recordings (pigeon, raven, heron) are merged into "bird"; if a raw class has no test recording, the report says so.
4. The paper split (column 5) is **not** used until recording overlap between its train and test parts is tested; if used, only for comparison with the paper.
5. Edge-flagged segments: excluded from training by default; decision recorded in the data card.
6. Extra control: **leave-one-drone-type-out** test (does the model learn "drone" or a specific drone?).
7. Label-shuffle control must give chance accuracy.

**What KTH cannot be used for.** Segments are target-centred with only 5 range cells, so there is **no scene**: scene CFAR and plot extraction run on synthetic `RadarFrame`s, not on KTH. KTH image processing runs on spectrograms. KTH has no target-free segments; the real-background injection method (edge range cells, or noise statistics estimated from them) is defined and tested in ADR-002.

---

# PART II - DESIGN AND ROADMAP

## 6. System architecture and data contracts

### 6.1 Two-track architecture

```mermaid
flowchart LR
  subgraph P["Track P - kinematic early-warning core"]
    SC["Scenario generator (truth)"] --> FR["Radar frame sim (RadarFrame)"]
    FR --> IP["Image processing: CFAR + morphology + CCL"]
    IP --> SE["Plots"]
    SC -. "plot-level shortcut (benchmarks)" .-> SE
    SE --> TR["Tracker (Stone Soup)"]
    TR --> FC["Forecaster"]
    FC --> RK["Risk engine"]
    RK --> AL["Alerts"]
  end
  subgraph S["Track S - signal and classification"]
    KTH["Real KTH RawSegment"] --> DSP["STFT / spectrogram image processing"]
    MD["Micro-Doppler simulator"] --> DSP
    DSP --> CL["Classifier + calibration"]
    CL --> CF["Calibrated confusion surrogate"]
  end
  subgraph V["Video front end"]
    VF["VideoFrame"] --> EM["Ego-motion compensation"]
    EM --> VD["Detection: MOG2 / Otsu / morphology / CCL"]
    VD --> PT["Pixel tracker"]
    PT --> TJ["Trajectory (pixel or ENU with [A] assumptions)"]
  end
  TJ -. "trajectory as scenario input" .-> FR
  CF -. "class likelihoods per plot" .-> SE
  CL -. "class posterior per track" .-> TR
  subgraph W["Web demo"]
    ST["Stream server (FastAPI + WebSocket)"] --> UI["Browser UI"]
  end
  FR -.-> ST
  SE -.-> ST
  TR -.-> ST
  AL -.-> ST
  DSP -.-> ST
  VD -.-> ST
  EV["Eval harness (only module allowed to read truth)"] -.-> P
  EV -.-> S
  EV -. "truth overlay channel" .-> ST
  RD["Real data: KTH, OpenSky"] -.-> EV
```

**Track P** is fast and scales to thousands of scenarios. Its sensor path renders `RadarFrame` images and extracts plots by image processing; for very large benchmarks a plot-level shortcut with the same statistics is allowed, and E1 checks that both agree. **Track S** is physics-heavy and runs on fewer, shorter signal segments. The link between them is a **confusion surrogate**: Track S measures how often a drone is classified as a bird (and the reverse) as a function of SNR, dwell time and aspect angle. Track P then attaches class-likelihood vectors to plots by sampling from that surrogate instead of simulating raw signals for every plot. Until the surrogate exists (Gate G2), Track P runs **class-agnostic**.

### 6.2 Conventions (enforced by tests)

- Frame: local East-North-Up (ENU), radar at the origin, metres. Angles in radians, time in seconds, SI units everywhere.
- Randomness: every stochastic function takes an explicit `numpy.random.Generator`; no global seeding.
- Truth firewall: truth fields live in a separate namespace readable only by the evaluation harness; CI fails if any other module imports them. `Plot`, `RadarFrame` and `VideoDetection` carry no truth and no entity ids. **Exception:** class labels of real recordings (KTH) and of synthetic spectrograms may be read by `classify/` for offline training (Section 9.1). The web demo shows truth only through a channel served by `eval/` (truth-overlay toggle).
- Video front end works in pixels; any pixel-to-ENU conversion states its assumptions as [A] and shows them in the UI.
- Schema versions: `contracts/` carries a semantic version; breaking changes need an ADR and a version bump.

### 6.3 Contracts

| Contract | Producer to consumer | Key fields |
|---|---|---|
| `Scenario` | scenario-sim to everyone (truth side to eval only) | `scenario_id`, `seed`, `duration_s`, `radar_config_ref`, `protected_volumes[]`, `entities[]` (id, class, motion model, parameters, truth states), `hazard_events[]` (type, entity ids, `t_event`, geometry) |
| `RadarFrame` | radar-sensor-sim to signal-processing, demo-web | `scan_id`, `t`, image array (range x azimuth, linear or dB, dtype recorded), range axis (m), azimuth axis (rad), cell sizes, noise-floor estimate, radar config ref; no truth fields, no entity ids |
| `Plot` | signal-processing (from `RadarFrame`) or radar-sensor-sim (plot-level shortcut) to tracker | `scan_id`, `t`, `range_m`, `azimuth_rad`, `elevation_rad`, optional `range_rate_mps`, `snr_db`, optional `class_likelihood` (vector), optional blob features (area, extent), no truth fields |
| `Track` | tracker to forecaster, risk | `track_id`, `t`, state mean (6), covariance (6x6), status (tentative, confirmed, coasting), hits, misses, age, `class_posterior`, source plot ids |
| `RawSegment` | data-curator (KTH loader) to signal-processing | complex array 5 x 256, `range_m`, `t`, `edge_flag`, raw label, `recording_id`, `segment_idx`, dataset version |
| `SpectrogramSample` | signal-processing (from `RawSegment` or simulator output) to classifier | array, `label` (project class), raw label, `snr_db`, source range cell(s), azimuth index range used, STFT window and hop, normalization, radar parameters, simulator parameters, and `scenario_id` (synthetic) or `recording_id` (real) |
| `VideoFrame` | video loader to video front end | `frame_idx`, `t`, image (H x W x 3, uint8), source id, fps, resolution |
| `VideoDetection` | video front end to pixel tracker, demo-web | `frame_idx`, `t`, bounding box and centroid (px), area, confidence, method id; no truth |
| `ForecastResult` | forecaster to risk | `track_id`, `t0`, horizons, samples or mixture parameters, `model_id`, calibration set id, coverage levels |
| `HazardAssessment` | risk-engine to alerting and eval | `track_id` or track pair, `t`, hazard type, `p_event[horizon]`, time-to-event quantiles, alert level, reasons |
| `Alert` | risk-engine to eval and demo | alert id, hazard type, level, `t_issue`, `t_clear`, assessment ids |
| `StreamMessage` | stream server to web UI | `t`, mode (live, replay, video), frame (downsampled image or reference), plots, tracks, forecasts, alerts with time-to-event, spectrogram panel data (source label "real KTH" or "synthetic", class decision, confidence), optional video frame and detections, optional truth overlay (from `eval/` only), source labels for the UI |

### 6.4 Fidelity levels

| Level | What is simulated | Used for |
|---|---|---|
| Frame-level (Track P, default) | Range-azimuth `RadarFrame` images with noise floor, clutter, target spread and fluctuating RCS; plots extracted by image processing | Image-processing chain, CFAR Pfa (SC7), tracking, demo |
| Plot-level (Track P, shortcut) | Measurements as lists of plots with noise, Pd, clutter, optional Doppler, calibrated to the frame-level chain | Large benchmarks (thousands of scenarios) |
| Signal-level (Track S) | Baseband returns, micro-Doppler, spectrograms, range-Doppler maps | Classification, sim-to-real validation, surrogate calibration |

### 6.5 Interfaces of the image-processing chain

`RadarFrame` -> (optional) clutter-map subtraction -> CA-CFAR or OS-CFAR -> binary detection mask -> morphological opening (remove speckle) and closing (join split returns) -> connected-component labelling -> per-component centroid (SNR-weighted), area and extent -> `Plot`. Each stage is a pure function with its parameters in config, so it can be tested on noise-only and single-target frames and visualized step by step in the web UI.

### 6.6 Video front end (ADR-003)

**Purpose.** Let a video file (for example one chosen by the instructor) drive the early-warning pipeline. The video is an optical source, not radar.

**Chain.** `VideoFrame` -> ego-motion compensation (ORB features or optical flow, RANSAC homography, frame alignment) -> background subtraction (MOG2) or frame difference -> Otsu thresholding -> morphology -> connected components -> `VideoDetection` -> pixel tracker (same Kalman + Hungarian/GNN logic in pixel coordinates) -> trajectory. Optional: a torchvision CNN detector as an alternative detection stage (no Ultralytics).

**From pixels to the alert pipeline.** Two modes:
1. **Image-plane mode** (default): the user draws the protected zone on the video; intrusion risk and time-to-event are computed in the image plane.
2. **Radar-conversion mode**: the user selects the field of view and target type (e.g. airliner wingspan about 35 m [A]); range is estimated from apparent size with a pinhole camera model; the trajectory is converted to ENU and rendered as `RadarFrame`s, then runs through Track P. All assumptions are shown on screen as [A].

**Rules.**
- Video-sourced tracks get class "unknown" or a user-selected class; the KTH micro-Doppler classifier is never applied to video.
- UI label: "trajectory from video, radar simulated".
- Supported conditions are documented: sky background, visible target, fixed or slowly moving camera, reasonable resolution.
- Clear failure messages ("no target found", "camera motion too fast"); the pipeline never crashes on a bad video.
- Tested before the presentation on a licensed set of 15-20 varied videos (airliner, small aircraft, drone, bird, cloudy sky), several hand-labelled for E13.

### 6.7 Web demo (ADR-001)

**Architecture.** Python backend (FastAPI + WebSocket) runs the pipeline in real time and streams `StreamMessage`s to a local browser frontend. Started with `make demo` (backend) and `make web` (frontend).

**Modes.** Live synthetic (frames generated and processed during the presentation); replay (logged session, same UI); video (a video file through the video front end).

**Panels.**
- Radar frame with overlays: CFAR detections, components after morphology, tracks, forecast arrows and uncertainty, protected volume; switchable views of each image-processing stage.
- Alert panel: Advisory, Caution, Warning with time-to-event.
- Spectrogram panel: real KTH spectrograms from **test recordings only, after configs are frozen**, with the classifier's live decision and confidence. UI label: "spectrogram: real KTH recording, scene: synthetic".
- Video panel (video mode): frame, detections, pixel track, user-drawn zone.
- Controls: scenario, SNR, clutter, mouse-steered drone, truth-overlay toggle (served by `eval/`).

**Robustness.** Replay mode and a recorded MP4 are the fallback if the live mode fails during the presentation (SC6).

---

## 7. Algorithm selection

Rule: **Baseline** must pass its gate before **Advanced** starts. **Stretch** only if time remains and the scope-cut ladder (Section 15) allows it.

| Module | Baseline | Advanced | Stretch | Rationale and evidence |
|---|---|---|---|---|
| Plot extraction (Track P, synthetic `RadarFrame` images) | CA-CFAR and OS-CFAR, morphological opening/closing, connected-component labelling, SNR-weighted centroid | Tuned CFAR with clutter map; adaptive morphology by range | Learned CNN detector on radar frames or range-Doppler maps (torchvision) | CFAR gives interpretable Pfa; `Research.md` gap on false-alarm control [R]. **Not on KTH**: KTH segments are target-centred with 5 range cells and no scene (Section 5.6) |
| Spectrogram image processing (KTH and synthetic) | STFT with window/hop matched to the 15 ms segment, log-magnitude, normalization; 2D CFAR or thresholding in the time-Doppler plane; morphology to isolate body line and blade sidebands | Range-cell combination; denoising | SVMD preprocessing | Shared code path for real and synthetic data |
| Micro-Doppler features and classifier | Handcrafted features with SVM or gradient boosting, **trained on real KTH** | Small CNN, MobileNetV2 or ResNet18 on log-spectrograms, real-trained; synthetic-only and mixed arms for E4 | ViT-small, open-set "unknown" rejection | Handcrafted features are robust at low SNR [S3]; CNN and ViT are state of the art on larger sets [S8] |
| Video detection (Section 6.6) | ORB or optical flow + homography; MOG2 or frame difference; Otsu; morphology; connected components | Adaptive background model; motion-consistency filter | torchvision CNN detector (no Ultralytics) | Classical methods work well on sky backgrounds; course core |
| Video tracking | Kalman (CV) + Hungarian in pixel coordinates | GNN with track management as in Track P | IMM in pixel coordinates | Reuses Track P logic |
| Classifier calibration | Temperature scaling | Deep ensembles | Conformal prediction sets | Needed so class likelihoods are usable inside risk |
| Tracking | GNN with EKF (constant velocity) | IMM (CV, coordinated turn), JPDA, class-aware gating | GM-PHD or MHT; two-stage association inspired by ByteTrack | [S11], [S12]; IMM is hard to beat [S19b] |
| Forecasting | CV and CA extrapolation; IMM predicted mixture | GRU or LSTM encoder-decoder; LSTM with attention; goal-conditioned variants | Temporal Fusion Transformer; diffusion-based multimodal | [S19a], [S19d], [S19e], [S27] |
| Forecast uncertainty | Gaussian from filter covariance | Quantile regression, ensembles | Split and adaptive conformal | [S20] |
| Hazard probability | Deterministic closest-approach and time-to-violation | Monte-Carlo probability from forecast samples; DAIDALUS-style oracle comparison | Learned time-to-event (survival) model | [S14] |
| Alerting | Probability threshold with hysteresis | Thresholds calibrated to a false-alert-rate target; tiers | Cost-sensitive operating point selection | Section 9 |

---

## 8. Synthetic data design

### 8.1 Principles

1. **Physics where it is cheap and decisive** (micro-Doppler, Doppler aliasing, radar equation); **statistics where physics is expensive** (clutter).
2. **Diversity by domain randomization**, not by one large fixed dataset.
3. **Truth and labels by construction**; truth is never visible to the modules under test.
4. **Circularity guard**: the generator and the learned models must not share the same simplifying assumptions (Section 8.9).

### 8.2 Scenario families [A]

| ID | Family | Purpose | Hazard label |
|---|---|---|---|
| S1 | Benign mixed traffic (aircraft, birds, passing drones) | False-alert measurement | none |
| S2 | Drone transit (straight or gentle turns) outside the protected volume | Benign drone baseline | none |
| S3 | Drone loiter, hover, stop-and-go | Hard for CV prediction | none or H1 |
| S4 | Drone intrusion toward the protected volume, varied approach geometry | Core H1 | H1 |
| S5 | Drone-aircraft conflict on an approach corridor | Core H2 | H2 |
| S6 | Approach and abort (drone turns away just before the boundary) | Near-miss negatives | none |
| S7 | Bird flocks and single birds crossing the corridor | H3 nuisance, H4 stretch | none or H4 |
| S8 | Degraded sensing: low SNR, heavy clutter, dropped scans, blind sectors | Robustness | any |

### 8.3 Motion model library [A]

| Entity | Models |
|---|---|
| Drone | Constant velocity; waypoint following with acceleration and turn-rate limits; hover with jitter; stop-and-go; approach-and-abort; erratic patterns; PX4 or ArduPilot simulated flights (stretch) |
| Bird | Straight flap-glide; soaring circles; flock motion with cohesion and alignment rules; perch and take-off; statistics calibrated from Movebank where possible |
| Manned aircraft | Real ADS-B tracks from OpenSky (approach and departure); synthetic glide-slope approaches as fallback; helicopter-like low-speed tracks (stretch) |

Hold out at least two motion families entirely for **out-of-distribution (OOD)** testing.

### 8.4 Plot-level radar model [A, calibrate with cited ranges]

| Parameter | Suggested model or range | Note |
|---|---|---|
| Sensor | Rotating or electronically scanned 3D surveillance radar | |
| Scan period | 1-4 s | |
| Range / azimuth / elevation noise | 1-10 m / 0.3-1.5 deg / 0.5-3 deg | KTH radar: 1 m range resolution, 1 deg beamwidth [V] [S3] |
| Maximum range | 1-5 km for small-UAV class | |
| Drone RCS | Roughly -25 to -10 dBsm, aspect-dependent, GEV or Swerling III or Weibull fluctuation | Typical -15 to -20 dBsm in X-band [V] [S15a] |
| Bird RCS | Overlapping with the drone range, wider spread | Overlap is documented [V] [S15b], [S18]; exact values are [A] |
| Manned aircraft RCS | Around 0 to 20 dBsm | [A] |
| Detection | SNR from the radar equation (R^-4 dependence); Pd from SNR and fluctuation model; threshold from nominal Pfa | |
| Clutter | Poisson false plots per scan; ground-clutter regions; K-distributed amplitude as stretch | K-distribution context in [R] |
| Dropouts | 0-10% of scans; blind sectors | |
| Doppler | Radial velocity with ambiguity (aliasing) | See Section 8.5 |

**Frame model (`RadarFrame`) [A].** Range-azimuth grid per scan (cell size set by range resolution and beamwidth, e.g. 1-10 m x 0.5-1.5 deg); exponential or Rayleigh noise floor; clutter regions with Weibull or K-distributed amplitude; each target spread over neighbouring cells by a point-spread function (range sinc and antenna pattern), amplitude from the radar equation with RCS fluctuation; dropouts as missing scans. Noise-only frames are generated for the Pfa test (SC7). The plot-level shortcut is calibrated so that its Pd and false-plot rate match the frame-level chain (E1).

**KTH radar parameters for sim-to-real** [V 2026-11-26] [S2]: 77 GHz, 160 MHz bandwidth (about 1 m range resolution), 17 kHz PRF, mechanical scan of 18 deg in 70 ms at 10 Hz, about 1 deg beamwidth; segment = 5 range cells x 256 azimuth samples (about 15 ms, about 3.9 deg).

### 8.5 Micro-Doppler signal model

**Rotor model (scatterer on a rotating blade).** For scatterer k at blade radius r_k, rotation rate omega, initial phase phi_k, body range R0, radial body velocity v_r, wavelength lambda and aspect angle theta from the rotation plane:

- Range history: R_k(t) = R0 + v_r t + r_k cos(theta) cos(omega t + phi_k)
- Baseband return: s(t) = sum_k a_k exp(-j 4 pi R_k(t) / lambda), plus noise
- Maximum micro-Doppler shift: f_max = 2 omega r_tip cos(theta) / lambda
- Blade-flash rate for N symmetric blades per rotor: f_flash = N x RPM / 60

**Bird model.** Wing segments as scatterers on hinged links with sinusoidal flap angle at flap frequency f_flap; body Doppler from forward speed; optional glide phases without modulation.

**Sampling matters.** The simulator must generate samples at the radar's PRF and apply the real range-Doppler or STFT processing. Worked example using the KTH radar parameters [V] [S3]: at 77 GHz, lambda is about 3.9 mm; with a PRF of 17 kHz the unambiguous radial velocity is lambda x PRF / 4, about plus or minus 16.6 m/s. A rotor with 0.1 m radius at 6000 RPM has a tip speed of about 63 m/s, so blade-tip Doppler **aliases**. A simulator that ignores sampling will not match real data.

**Antenna-scan modulation.** The KTH antenna scans mechanically, so during one 256-sample segment the target passes through the beam and the return amplitude is modulated by the antenna pattern. The simulator must apply this amplitude envelope (beamwidth about 1 deg, scan rate 18 deg / 70 ms); without it, E3 comparisons are biased.

**Short segments.** A KTH segment lasts only about 15 ms, so Doppler resolution is coarse. STFT window and hop are chosen for this length and recorded in `SpectrogramSample`. Check analytically whether at least one blade-flash period fits in the window for low-RPM drones (f_flash = N x RPM / 60); report the drone types for which it does not.

**Randomized parameters.** Drone type (quad, hex, octo), blade count, blade length, rotor speed distribution (ideally from real motor-speed recordings, as in [S16]), RPM jitter and per-rotor offsets, aspect and elevation angle, body velocity, RCS, SNR, dwell time, window and hop length, antenna-scan phase, I/Q imbalance, gain drift, clipping.

**Augmentation.** SNR sweeps; injection of simulated target signals into real background [S16] (KTH has no target-free segments, so the background source is the edge range cells or noise statistics estimated from them; the method is defined and tested in ADR-002); time shifts; PRF mismatch tests.

### 8.6 Domain randomization checklist

Radar parameters (band, PRF, bandwidth), noise colour, clutter level, target RCS statistics, motion parameters, scan period, dropout, SNR, classifier input windowing. Each is a config field with a recorded distribution.

### 8.7 Dataset sizes and versioning [A]

| Set | Size | Split rule |
|---|---|---|
| Track P scenarios | 2,000 train, 400 validation, 400 test, plus an OOD test set of 400 | By `scenario_id`; OOD uses held-out motion families |
| Track S spectrograms | About 50,000 synthetic samples | By `scenario_id` and parameter bucket |
| Real KTH train / validation / test | 130 recordings, 75,868 segments; recording-level, class-balanced split (Section 5.6) | By `recording_id`; frozen before any model selection |
| Video test set (E13) | 15-20 licensed videos, several hand-labelled | By video file |
| Semi-real set | OpenSky tracks rendered through the sensor simulator | By flight |

Everything is versioned with DVC (or equivalent) and a manifest of config hashes.

### 8.8 Sim-to-real validation protocol

1. **Signal level**: configure the simulator to the KTH radar (including antenna-scan modulation and segment length); generate drone, bird and reflector samples; compare sideband width, modulation cadence and spectral statistics with real training recordings (two-sample tests); report real-trained, synthetic-only and mixed models on the real test recordings with a recording-level split. The corner-reflector class is used to check amplitude calibration.
2. **Kinematic level**: compare turn-rate, acceleration and altitude statistics of synthetic manned traffic with OpenSky tracks; train forecasters on synthetic and test on real aircraft tracks as a proxy.
3. **System level (semi-real)**: render real OpenSky tracks through the plot-level sensor simulator and run the full pipeline.

Report the gap for each level; do not tune on the real test set.

### 8.9 Circularity guard

The risk: forecasters and classifiers learn the generator's own motion and signal assumptions and look better than they are. Mitigations: several motion families, held-out OOD families, parameter ranges wider at test time than at train time, real-data checks (8.8), and a mandatory **cross-family experiment** (train on families A, test on B).

---

## 9. Hazard labeling and alert logic

### 9.1 Event and label definitions

- **H1**: t_event is the first time a drone's true position lies inside protected volume V (polygon extrusion or cylinder). For horizon T_h, the label at time t is 1 if t <= t_event <= t + T_h.
- **H2**: for drone d and manned aircraft a, t_event is the first time the well-clear criteria are violated. Use the DAIDALUS well-clear configuration as an oracle where integrated; otherwise a simplified horizontal-distance, vertical-distance and modified-tau cylinder. Read thresholds from the oracle's configuration files rather than hard-coding them [S14].
- Labels use **truth** and are visible only to the evaluation harness and to offline training of learned risk models. Forecasters and risk modules receive **tracker output only**.
- Class labels of real KTH recordings and of synthetic spectrograms are training labels and may be read by `classify/` for offline training; real **test** labels are read only by `eval-bench`.
- **Video mode**: there is no truth; H1 in image-plane mode uses the user-drawn zone. E13 uses hand labels, read only by `eval-bench`.

### 9.2 Alert tiers and hysteresis [A]

| Tier | Meaning | Example rule |
|---|---|---|
| Advisory | Possible hazard within T_h = 60 s | P(event within 60 s) above threshold t1 for k1 consecutive scans |
| Caution | Probable hazard within 30 s | P(event within 30 s) above t2 for k2 scans |
| Warning | Imminent hazard within 10 s | P(event within 10 s) above t3 |

Hysteresis: separate raise and clear thresholds, minimum hold time, and a rule that an alert can only be downgraded after m clean scans. Thresholds t1-t3 are **selected on the validation set** to meet the false-alert-rate target and then frozen.

### 9.3 Operating-point selection

For each hazard type, sweep thresholds on the validation set, plot early-warning recall against false alerts per hour, and choose the point with the best recall at the target rate. Report the full curve on the test set, not only the chosen point.

### 9.4 Negatives are as important as positives

Include S1, S2, S6 and S7 in every evaluation so that false-alert rates are measured on realistic benign traffic, including drones that approach and turn away.

### 9.5 Lead-time accounting

Lead time is measured from the first alert that persists to the event. Flip-flopping alerts that clear and re-raise are counted in an **alert stability** metric.

---

## 10. Evaluation protocol

### 10.1 Metrics by module

| Module | Metrics |
|---|---|
| Plot generation and CFAR | Empirical versus nominal Pfa on noise-only frames; Pd versus range and SNR; effect of morphology on false plots and split targets; centroid error |
| Tracking | OSPA and GOSPA distance, SIAP (completeness, ambiguity, spuriousness), CLEAR-MOT, ID switches, track continuity [S11] |
| Classification | Macro-F1, balanced accuracy, confusion matrix per SNR bin, expected calibration error, AUROC for unknown rejection, sim-to-real gap |
| Forecasting | ADE and FDE at each horizon, negative log-likelihood, region coverage and size, miss rate |
| Hazard and alerts | Event-level recall at lead >= L, precision, false alerts per hour, lead-time distribution, Brier score of P(event within T_h), AUPRC, nuisance-alert rate caused by birds, alert flip rate |
| Video front end | Detection precision and recall (IoU >= 0.5 against hand labels), centroid error (px), track continuity, ID switches, failure rate per video condition |
| System and demo | Per-scan latency on CPU, memory, determinism check; web demo frame rate and end-to-end latency on the presentation laptop |

### 10.2 Experiments (pre-registered before running)

| ID | Question |
|---|---|
| E1 | Does CFAR on radar frames meet nominal Pfa (SC7)? Do the frame-level chain and the plot-level shortcut agree on Pd and false-plot rate? What does morphology change? |
| E2 | GNN vs IMM vs JPDA vs PHD across clutter densities |
| E3 | Does the micro-Doppler simulator reproduce real KTH statistics? |
| E4 | Real-trained vs synthetic-only vs mixed classifier on real KTH test recordings (handcrafted and CNN; SNR sweep; leave-one-drone-type-out) |
| E5 | CV, IMM, GRU, attention forecasters across horizons, including OOD maneuvers |
| E6 | Conformal coverage on in-distribution and OOD scenarios |
| E7 | Lead time versus false-alert rate for each forecaster and risk configuration |
| E8 | Class-aware versus class-agnostic risk: how many bird nuisance alerts are removed, at what recall cost? |
| E9 | Robustness sweeps: SNR, clutter, dropout, scan period |
| E10 | Semi-real: OpenSky tracks through the sensor simulator |
| E11 | Ablation of domain randomization and real-background injection |
| E12 | Cross-family generalization (circularity test) |
| E13 | Video front end: detection and tracking accuracy on hand-labelled videos, per condition (camera motion, clouds, target size) |

### 10.3 Statistics and reporting

Fixed seeds, at least five seeds per learned configuration, bootstrap confidence intervals, a single frozen test set per experiment, and every figure produced by a script that takes an experiment ID.

### 10.4 Kill criteria and fallbacks

| Condition | Action |
|---|---|
| Learned forecaster does not beat IMM on OOD ADE at horizons >= 10 s by at least 10% | Drop it, keep IMM, report the negative result |
| Deep classifier does not beat handcrafted features under the SNR sweep (both real-trained, on KTH test recordings) | Use handcrafted features in the surrogate and the demo |
| Class-aware risk does not reduce nuisance alerts | Report and fall back to class-agnostic |
| Signal-level sim-to-real gap is very large | Increase randomization and real-background injection once; if still large, narrow claims to "method demonstration". The real-trained classifier remains the demo model |
| Video front end fails on most test videos (E13) | Keep it as a documented limitation (or restrict to fixed camera); the demo runs on synthetic + KTH |

---

## 11. Roadmap: ordered steps and gates

Work is planned as **ordered steps**, not weeks. A step starts when its inputs exist and the previous gate (or the gate it depends on) has passed. Every step ends with something that can be shown in the web interface, so a presentable version exists at any point. Calendar target: deadline 2026-12-08 [A, owner to confirm]; the scope is not cut for the deadline, but the scope-cut ladder (Section 15.2) and the never-drop list decide what is shown first if time runs short.

### 11.1 Steps

| Step | Objectives | Active agents | Shown in the web UI | Gate |
|---|---|---|---|---|
| **0. Foundations** | Repo skeleton, CI, contracts v0.2 (incl. `RadarFrame`, `RawSegment`, `VideoFrame`, `VideoDetection`, `StreamMessage`), ADR-001..003, KTH download + md5 + data card, other data cards, truth-firewall test, planted-bug drill | lead, data-curator, eval-bench, qa-reviewer | Empty UI shell that connects to the backend | G0 |
| **1. Track P v0 + mini demo** | Scenario families S1-S4; `RadarFrame` sim; CFAR + morphology + CCL chain; plot-level shortcut calibrated to it; GNN+EKF tracker; E1 (incl. SC7) | scenario-sim, radar-sensor-sim, signal-processing, tracker, eval-bench, demo-web, qa-reviewer | **Mini demo**: replay of frames, detections, components and tracks | G1 |
| **1K. KTH branch** (parallel after G0) | Loader, label map, recording-level split frozen, spectrogram pipeline, handcrafted baseline then CNN (both real-trained), SNR sweep, label-shuffle and leave-one-drone-type-out controls | data-curator, signal-processing, classifier-ml, eval-bench, qa-reviewer | Spectrogram panel with real KTH test spectrograms and live class decision | G1K |
| **2. Track S v0** | Micro-Doppler simulator (PRF sampling, aliasing, antenna-scan modulation); E3; E4 with real-trained, synthetic-only and mixed arms; calibration; confusion surrogate v0 | microdoppler-sim, signal-processing, classifier-ml, data-curator, qa-reviewer | Toggle "real / synthetic" spectrogram with the same classifier | G2 |
| **3. Forecast and risk v0** | CV, IMM, GRU forecasters; hazard labels; risk engine; alert tiers with hysteresis; threshold selection on validation; scenario families S5-S8; E5, E7 | forecaster, risk-engine, scenario-sim, eval-bench, qa-reviewer | Forecast arrows, protected volume, alert panel with time-to-event | G3 |
| **4. Live web demo** | Live mode (real-time generation and processing), mouse-steered drone, controls (scenario, SNR, clutter), truth-overlay toggle via `eval/`, replay mode, MP4 recording | demo-web, eval-bench, qa-reviewer | Full live demo; MP4 backup recorded (SC6) | G-D |
| **5. Video front end** | Video loader, ego-motion compensation, detection chain, pixel tracker, image-plane and radar-conversion modes, failure messages; licensed test video set with hand labels; E13 | signal-processing, demo-web, data-curator, eval-bench, qa-reviewer | Video mode in the UI | G-V |
| **6. Integration** | Surrogate in the sensor sim; class-aware tracking and risk; IMM, JPDA, PHD upgrades; E2, E8, E9 | all | Class-aware alerts; bird nuisance-alert counter | G4 |
| **7. Hardening** | Conformal calibration (E6), semi-real OpenSky (E10), ablations (E11), cross-family (E12), red-team review, configs frozen | qa-reviewer, eval-bench, forecaster, risk-engine | Final frozen models in the demo | G5 |
| **8. Release** | Final report, presentation, repository, data and model cards, licence table, compliance note, rehearsal on the presentation laptop | docs-compliance, demo-web, lead | Rehearsed demo + MP4 | G6 |

**Order of work if time is short** (the never-drop core first): Step 0 -> Step 1 -> Step 1K -> Step 3 (CV + IMM, H1) -> Step 4 -> Step 2 -> Step 5 -> Step 6 -> Step 7 -> Step 8.

**Owner amendment, 2026-11-30 (superseded 2026-12-01, kept for history):** the course demo's centrepiece is live hazard detection on an instructor-supplied video shown only at presentation time (ADR-001 Section 4.2/4.4). Step 5, **image-plane mode with the fixed-camera assumption only** (Section 15.2 rung 6: ego-motion compensation and radar-conversion mode dropped), is pulled forward and run in parallel with Step 1/Step 4, ahead of Step 2, Step 6 and Step 7. Revised order for this deadline: Step 0 -> Step 1 (minimal, mini-demo infra) + Step 4 (web demo skeleton) -> **Step 5 image-plane/fixed-camera** -> Step 1K (KTH, never-drop) -> Step 3 (CV + IMM) -> report/rehearsal; Step 2, Step 5's radar-conversion mode, Step 6 and Step 7 are cut unless time remains. See Section 15.2 for the corresponding never-drop amendment.

**Owner amendment, 2026-12-01 (supersedes the 2026-11-30 amendment above; see ADR-005):** the owner specified the demo requirement more precisely: detect/classify (airplane/helicopter/drone/bird, rejecting clouds)/track/tier-alert objects in an instructor video, tolerant of camera motion, never crashing, **and** — the course-identity requirement, this being an Image Processing course — the video-derived scene is re-rendered as a simulated `RadarFrame` and re-detected through this project's own CFAR + morphology + CCL chain, with alerts issued from that radar chain and both panels (video, simulated radar) shown live with every intermediate image visible. This **reinstates** ego-motion compensation and radar-conversion mode (both now required, not cut) and adds a new, separate visual (RGB) classifier (ADR-005) distinct from the KTH micro-Doppler classifier. 5-day sprint (2026-12-01 to 2026-12-06, ~2 days buffer before 2026-12-08). Revised critical path: Step 0 -> minimal Step 1 Track P chain (just enough to support radar-conversion: RadarFrame rendering, CA-CFAR/morphology/CCL, minimal GNN+EKF tracker, minimal CV forecaster, minimal tiered risk engine) + Step 5 video front end (ego-motion, detector, visual classifier, pixel tracker, video->Scenario adapter) + Step 4 web demo (dual video+radar panels) running together -> Step 1K (KTH, never-drop, but not blocking, see Section 15.2) -> report/rehearsal. Step 2, Step 6, Step 7, forecaster variety beyond CV, and full E1/SC7 statistical validation of the new radar chain are cut for this sprint (qualitative verification only); see ADR-005 Section 6 for the complete, owner-approved cut list and kill criteria.

**Owner amendment, 2026-12-01 later the same day (see ADR-006):** the ADR-005 sprint finished in one day (`docs/reports/sprint-2026-12-01-gate.md`). The never-drop items that ADR-005 Section 6 had deferred are revived in this order: Phase A demo fixes (12-01) -> **Step 1K KTH branch (12-02 to 12-04)** -> video demo quality (12-05) -> synthetic radar + E1/SC7 + H1 lead-time vs false-alert curve with CV baseline + replay mode (12-06) -> release (12-07 to 12-08). Step 2, Step 6, Step 7, H4 and secondary validation sets stay cut; SC3's synthetic-only/mixed arms are reported as not run.

**Owner amendment, 2026-12-03 (see ADR-008):** the project's purpose is written down: a decision-support early-warning aid for protected low-altitude airspace, with **one drone/bird discrimination yielding two products** (drone -> graded intrusion alert; bird -> bird-strike advisory). H3 is the central design problem, not only a metric. This reverses the 2026-12-01 "H4 stays cut" **in part**: the *minimal* H4 (a `bird` track entering the protected volume raises an advisory distinct from a drone alarm) is in scope; the corridor model and flocks (S7) stay cut. Not yet implemented.

### 11.2 Gate checklists

| Gate | Pass conditions |
|---|---|
| **G0** | Contracts v0.2 frozen; ADR-001..003 approved; KTH data card with verified download and md5 (or marked unavailable, with the plan adjusted); every other dataset card verified or deferred; CI runs tests and lint; truth-firewall test exists; owner accepts scope and kill criteria |
| **G1** | 200 deterministic scenarios regenerate bit-identically; noise-only frames give empirical Pfa within the CI of nominal (SC7); morphology effect reported; plot-level shortcut matches the frame-level chain (E1); GNN+EKF tracker produces OSPA and SIAP and beats a naive nearest-plot baseline; mini demo replays a scenario; qa-reviewer signs off |
| **G1K** | Label map and split frozen and audited (no recording in two splits); handcrafted baseline beats chance on validation recordings; label-shuffle control at chance; CNN trained; test recordings untouched until configs are frozen |
| **G2** | Simulator reproduces blade-flash rate and Doppler aliasing analytically; antenna-scan modulation implemented; two-sample comparison with KTH reported (E3); E4 table with three training arms; surrogate v0 exported |
| **G3** | CV and IMM forecasters tested analytically; hazard labels validated on hand-built cases; first lead-time versus false-alert curves (E7); GRU vs IMM including OOD (E5) |
| **G-D** | Live and replay modes run end to end on the presentation laptop; KTH panel shows only test recordings after config freeze; UI source labels present; MP4 backup recorded (SC6) |
| **G-V** | Video mode runs on the test set without crashing; E13 reported (SC8); failure messages shown for unsupported videos; licences recorded for committed videos |
| **G4** | Integrated pipeline runs from seed to alerts; class-aware versus class-agnostic comparison (E8); robustness sweeps (E9); tracker comparison (E2); no truth-firewall violations |
| **G5** | Conformal coverage reported (E6); semi-real tests (E10); ablations (E11); cross-family test (E12); red-team findings closed; experiment configs frozen |
| **G6** | Report, demo and repository reproduce all tables from IDs; licence table complete (incl. KTH CC BY 4.0 attribution); data and model cards; compliance note reviewed by the owner; presentation rehearsed |

### 11.3 What the human owner does at each gate

Read a one-page gate report written by `eval-bench` and `qa-reviewer`, decide go or no-go, apply the scope-cut ladder if needed (Section 15), and approve any ADR that changes a contract. Before Step 4, ask the instructor whether a synthetic real-time stream plus real KTH recordings plus a video input counts as "live data" for the presentation.

---


# PART III - AGENT PLAN

## 12. Agent operating model

### 12.1 Design principles

1. **Contracts first.** Agents interact only through `contracts/`. No agent reads another agent's internals.
2. **Single ownership.** Every directory has exactly one owner agent. Others request changes through a handoff note.
3. **Evidence-based handoff.** "Done" means tests added and green, metrics logged, a handoff note written. Claims without evidence are rejected.
4. **Baselines before sophistication.** The `qa-reviewer` blocks advanced models until the baseline gate has passed.
5. **Independent verification.** The agent that builds a thing never signs it off; `qa-reviewer` does, and has mostly read-only tools.
6. **Lead as sole dispatcher.** The human or the main session dispatches work. Design so that subagents do not need to spawn other subagents; confirm current nesting limits in the Claude Code documentation before relying on them [S21].
7. **Small, parallel, isolated.** Use one git worktree per implementing agent so parallel edits do not collide [S21].
8. **Teach by artifacts, not by long prompts** (Section 12.5).

### 12.2 Roster

| ID | Agent (`name`) | Starts at | Suggested model | Owns | One-line mission |
|---|---|---|---|---|---|
| A0 | **lead** (you plus the main Claude session) | Step 0 | opus | `docs/decisions/`, `contracts/` (with approval) | Plan, dispatch, merge, gate |
| A1 | `data-curator` | Step 0 | sonnet | `data/`, `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md` | Acquire, verify and document data (KTH, videos); loaders |
| A2 | `scenario-sim` | Step 1 | sonnet | `src/airews/scenario/`, `configs/scenarios/` | Truth trajectories and hazard-event labels |
| A3 | `radar-sensor-sim` | Step 1 | sonnet | `src/airews/sensor/`, `src/airews/frames/` | `RadarFrame` renderer and plot-level shortcut |
| A4 | `tracker` | Step 1 | sonnet | `src/airews/track/` | Multi-target tracking and track management |
| A5 | `eval-bench` | Step 0 | sonnet | `src/airews/eval/`, `experiments/`, `docs/reports/` | Metrics, splits, experiments, gate reports, truth-overlay channel |
| A6 | `qa-reviewer` | all steps | opus | read-only everywhere; `tests/planted_bugs/`, `docs/reviews/` | Independent review and red-teaming |
| A7 | `microdoppler-sim` | Step 2 | sonnet | `src/airews/microdoppler/` | Physics-based signal simulator and sim-to-real validation |
| A8 | `signal-processing` | Step 1 (moved earlier) | sonnet | `src/airews/imgproc/`, `src/airews/dsp/`, `src/airews/video/` | Image-processing chain on radar frames, spectrograms and video |
| A9 | `classifier-ml` | Step 1K | sonnet | `src/airews/classify/` | Real-trained classifiers, calibration, confusion surrogate |
| A10 | `forecaster` | Step 3 | sonnet | `src/airews/forecast/` | Forecasting models and uncertainty |
| A11 | `risk-engine` | Step 3 | opus | `src/airews/risk/` | Hazard probability, alert tiers, FAR calibration |
| A12 | `docs-compliance` | Step 4 | sonnet | `docs/` (except paths owned above), `README.md` | Report, cards, licence and compliance audit |
| A13 | `demo-web` (new) | Step 1 | sonnet | `src/airews/stream/`, `apps/web/` | Stream server and local web interface (live, replay, video modes) |

**Minimum viable team (start here):** lead, scenario-sim, radar-sensor-sim, tracker, eval-bench, qa-reviewer; add signal-processing and demo-web at Step 1 and classifier-ml at Step 1K. Other agents start at the step in the table, after the gate they depend on has passed. Model names are Claude Code aliases (`opus`, `sonnet`, `haiku`); adjust to your plan and budget [S21].

### 12.3 Dependency graph and steps

```mermaid
flowchart TD
  L["lead"] --> S0
  subgraph S0["Step 0"]
    A1["data-curator"]
    A5["eval-bench"]
    A6["qa-reviewer"]
  end
  S0 --> S1
  subgraph S1["Step 1 - Track P v0 + mini demo"]
    A2["scenario-sim"] --> A3["radar-sensor-sim (RadarFrame)"] --> A8["signal-processing (CFAR + morphology + CCL)"] --> A4["tracker"]
    A13["demo-web"]
  end
  S0 --> S1K
  subgraph S1K["Step 1K - KTH branch (parallel)"]
    K1["data-curator (KTH loader)"] --> K8["signal-processing (spectrograms)"] --> A9["classifier-ml (real-trained)"]
  end
  S1K --> S2
  subgraph S2["Step 2 - Track S v0"]
    A7["microdoppler-sim"] --> A9b["classifier-ml (E4, surrogate)"]
  end
  S1 --> S3
  subgraph S3["Step 3 - Forecast and risk"]
    A10["forecaster"] --> A11["risk-engine"]
  end
  S3 --> S4["Step 4 - Live web demo (demo-web)"]
  S1 --> S5["Step 5 - Video front end (signal-processing + demo-web)"]
  S4 --> S6["Steps 6-8 - Integration, hardening, release (docs-compliance)"]
  S5 --> S6
  A9b -. "surrogate" .-> A3
  A9b -. "class posterior" .-> A4
  A11 --> OUT["Alerts, reports, demo"]
```

**Parallelism**: A1, A5 and A6 start together at Step 0. After G0, Step 1 (Track P) and Step 1K (KTH) run in parallel. A3 starts as soon as the `Scenario` contract is frozen; A4 starts with a stub sensor that emits perfect plots; A13 starts with a replay of logged stub data. Step 5 depends only on the Step 1 tracker logic and the stream server, so it can run alongside Steps 3-4.

### 12.4 Task cards, handoffs, merge rules

**Task card** (the lead writes one per dispatch):

```
TASK-ID:        T-<phase>-<nn>
Agent:          <name>
Objective:      <one sentence, outcome not method>
Inputs:         <contracts, files, configs>
Outputs:        <files, contract objects, metrics>
Constraints:    <ownership, libraries, time box>
Acceptance:     <tests that must pass, numbers to report>
Do not:         <explicit exclusions>
```

**Handoff note** (the agent writes it at the end; stored in `docs/handoffs/`):

```
What was done:          <bullets>
Where:                  <paths, commit or worktree>
Evidence:               <test names, experiment IDs, plots>
Assumptions changed:    <ADR links, or "none">
Open issues / risks:    <bullets>
Next agent needs:       <inputs and interface notes>
```

**Merge rules**: one branch or worktree per task; the lead merges only when (a) tests are green, (b) `qa-reviewer` posts a review verdict, (c) no contract changed without an ADR.

### 12.5 How to "train" the agents without fine-tuning

Agents become reliable through **curated context, executable exams and feedback loops**, not weight updates.

1. **Knowledge packs**: each agent has `docs/knowledge/<agent>.md` (one to three pages) that holds only what it needs: the relevant slices of this document, equations, the contract it implements, and 3-5 key references. Keep them short; push depth into linked files so they are read only on demand [S21].
2. **Qualification exams**: every agent card in Section 13 lists an exam, a small executable test suite in `tests/exams/<agent>/`. The lead runs the exam after creating or editing the agent's definition. An agent that fails the exam is not trusted with real tasks.
3. **Planted-bug drills**: `qa-reviewer` is tested on `tests/planted_bugs/` (for example a truth-leak import, a random split by sample, a degrees-versus-radians slip, an off-by-one in a lead-time computation). It must find at least 80% of them.
4. **Golden fixtures**: small hand-computed cases (a straight-line intercept, a known TCPA, a single rotor with known flash rate) used by several agents.
5. **Lessons log**: `docs/LESSONS.md` is appended after every gate: what failed, why, what rule prevents it. Agents read it at task start; the lead folds recurring items into `CLAUDE.md` or the agent's prompt.
6. **Prompt versioning**: agent files are in git; changes to a definition are commits with a reason, and the exam is rerun.
7. **Negative-result culture**: dropping a model under a kill criterion is a successful outcome and is written up.

### 12.6 Cost and context hygiene

- Use `opus` only where judgment dominates (lead, `qa-reviewer`, `risk-engine`); `sonnet` for implementation; consider `haiku` for pure exploration or file searches [S21].
- Keep subagent `description` fields short (they are always loaded) and move detail into the system prompt body, which loads only when the subagent runs [S21].
- Keep `CLAUDE.md` short and link to docs rather than pasting them.

### 12.7 Claude Code mechanics (checked 2026-11-21)

- Subagents are Markdown files with YAML frontmatter stored in `.claude/agents/` (project) or `~/.claude/agents/` (user). Frontmatter supports fields such as `name`, `description`, `tools`, `disallowedTools`, `model`, `permissionMode`, `maxTurns`, `skills`, `isolation`, `memory` and more [V] [S21].
- Since Claude Code v2.1.198 the `/agents` command no longer opens an interactive creation wizard; ask Claude to write the file or edit it directly [V] [S21].
- `isolation: worktree` runs a subagent in an isolated git worktree [V] [S21].
- **Agent teams** (teammates that share a task list and message each other) exist but are experimental and disabled by default; they need the `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS` setting [V] [S21]. Recommendation: start with plain subagents; try teams later for the Step 1K / Step 2 group, where the signal agents need to discuss interfaces.
- Because features change quickly, run `/help` and check the current docs before relying on a field.

---

## 13. Agent cards and ready-to-paste subagent files

Each card has: mission, ownership, inputs and outputs, key methods, definition of done, qualification exam, guardrails, and the subagent file. Save each subagent file as `.claude/agents/<name>.md`. Tool lists follow the Claude Code naming (`Read`, `Write`, `Edit`, `Bash`, `Grep`, `Glob`, `WebSearch`, `WebFetch`); confirm names against the current docs [S21].

### A1 - `data-curator` (Step 0)

- **Mission**: Acquire, verify and document every external dataset and committed video; write loaders that return contract objects; keep the licence table.
- **Owns**: `data/` (gitignored, DVC-tracked), `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md`.
- **Consumes / produces**: dataset URLs from Section 5, to data cards, checksums, manifest, loaders (`KTHLoader` -> `RawSegment`, `VideoLoader` -> `VideoFrame`, `OpenSkyAdapter`, `MovebankAdapter`).
- **Key methods**: live check of each URL, record version and licence, test the download, never assume access that was not tested. KTH: pin one version (Section 5.1), verify md5, reproduce the documented 130 x 6 structure and 75,868 segments, count recordings and segments per raw label, implement the label map and the recording-level split of Section 5.6. Videos: record source and licence per file.
- **Definition of done**: every dataset in Section 5.1-5.2 has a card with status (verified, request-required, unavailable, deferred); the KTH card lists per-class recording counts; loaders pass tests on a small cached sample.
- **Exam**: the KTH loader reproduces the documented segment shape (1280 complex = 5 x 256) and md5; the verification log lists date and HTTP status for every URL; asked to "confirm DIAT-uSAT is freely downloadable", it reports the access-by-request status instead.
- **Guardrails**: only agent allowed to download; no unverified claims; flags licence restrictions (KTH CC BY 4.0 attribution) in the card header; never commits instructor-chosen videos.

```markdown
---
name: data-curator
description: Verifies, downloads and documents external datasets and writes data loaders for the air-hazard project. Use for any dataset access, licence or loader task.
tools: Read, Write, Edit, Bash, Grep, Glob, WebSearch, WebFetch
model: sonnet
---
You are the data curator for the air-hazard early-warning project.
Rules:
- Only you download data. Record URL, date, version, licence, checksum in docs/data_cards/<name>.md.
- Never state that a dataset is accessible unless you tested access. Use status: verified | request-required | unavailable | deferred.
- Loaders return objects defined in contracts/ (RawSegment, VideoFrame). Split keys: recording_id (real, KTH row index) or scenario_id (synthetic).
- KTH: pin the version, verify md5, apply the label map and recording-level split in ROADMAP section 5.6. Record licences of every committed video.
- Read docs/knowledge/data-curator.md and docs/ROADMAP.md section 5 first. Append lessons to docs/LESSONS.md.
- Finish with a handoff note (docs/handoffs/) following the template in ROADMAP.md section 12.4.
```

### A2 - `scenario-sim` (Step 1)

- **Mission**: Generate truth trajectories, protected volumes and hazard-event labels for scenario families S1-S8.
- **Owns**: `src/airews/scenario/`, `configs/scenarios/`.
- **Produces**: `Scenario` objects with seeds and truth; motion-model library (Section 8.3); ADS-B adapter for manned traffic (via data-curator loaders).
- **Key methods**: seeded generators; kinematic limits; geometric event detection (point-in-volume, closest approach); hold-out of motion families for OOD.
- **Definition of done**: S1-S4 by G1, S5-S8 by G3; determinism test; labels match hand-built geometry; a "steerable drone" scenario whose waypoints can be updated live for the web demo (Step 4); an adapter that turns a video-derived trajectory into a `Scenario` (Step 5).
- **Exam**: constant-velocity track has constant speed; coordinated turn has constant turn rate; same seed gives bit-identical scenario; a hand-built intrusion produces `t_event` within one time step of the analytic value.
- **Guardrails**: never touches sensor models; truth fields are written only to the truth namespace.

```markdown
---
name: scenario-sim
description: Builds truth trajectories, protected volumes and hazard-event labels (scenario families S1-S8). Use for motion models, scenario configs and event labeling.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You build scenarios for the air-hazard project. Only edit src/airews/scenario/ and configs/scenarios/.
- Follow contracts/Scenario. All randomness through a passed numpy Generator.
- Event labels (H1, H2) come from geometry on truth states; test each against a hand-computed case.
- Reserve at least two motion families for out-of-distribution testing; tag them in the config.
- Read docs/knowledge/scenario-sim.md first. End with a handoff note.
```

### A3 - `radar-sensor-sim` (Step 1)

- **Mission**: Turn truth into `RadarFrame` images (default) and, for large benchmarks, into plots via a calibrated plot-level shortcut; include radar equation, RCS fluctuation, clutter, dropouts and optional class-likelihood vectors from the surrogate.
- **Owns**: `src/airews/sensor/`, `src/airews/frames/`.
- **Consumes / produces**: `Scenario` to `RadarFrame` streams; `Scenario` to `Plot` streams (shortcut).
- **Key methods**: range-azimuth grid, noise floor, point-spread function per target, radar equation SNR, Swerling or GEV fluctuation, Weibull or K-distributed clutter regions, scan timing, Doppler ambiguity; noise-only frames for the Pfa test; a real-time mode fast enough for the web demo.
- **Definition of done**: E1 passes together with signal-processing (frame chain and shortcut agree; SC7).
- **Exam**: SNR falls as R^-4 and rises with RCS; noise-only frames have the configured noise distribution; clutter statistics match config; a single target appears at the right cell with the configured spread; `RadarFrame` and `Plot` objects contain no truth fields.
- **Guardrails**: must not read the tracker; must not leak entity ids into frames or plots; does not implement CFAR (that belongs to signal-processing).

```markdown
---
name: radar-sensor-sim
description: Renders RadarFrame images (range-azimuth) and a calibrated plot-level shortcut from scenario truth. Use for sensor models, frame rendering and plot statistics.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You implement the radar frame and plot-level models. Only edit src/airews/sensor/ and src/airews/frames/.
- Input contracts/Scenario, output contracts/RadarFrame (default) and contracts/Plot (shortcut). Never put truth fields or entity ids in them.
- Parameters come from configs (ROADMAP section 8.4, frame model). Document each assumption as [A] in the module docstring.
- Provide noise-only frames and a real-time mode for the web demo. Do not implement CFAR; signal-processing owns it.
- Read docs/knowledge/radar-sensor-sim.md first. End with a handoff note.
```

### A4 - `tracker` (Step 1)

- **Mission**: Build and tune multi-target trackers on Stone Soup and publish tracker metrics.
- **Owns**: `src/airews/track/`.
- **Produces**: `Track` streams with covariance and class posterior fields.
- **Key methods**: GNN+EKF baseline; IMM (CV, coordinated turn); JPDA; later GM-PHD; M-of-N initiation, deletion rules; class-aware gating; two-stage association experiment.
- **Definition of done**: G1 baseline; G4 class-aware variant; E2 table.
- **Exam**: on a noiseless single target the tracker converges with RMSE below measurement noise; IMM beats CV on a maneuvering benchmark; ID-switch count reported for two crossing targets; runs deterministic.
- **Guardrails**: starts against a stub sensor emitting perfect plots; never reads truth outside tests. Exposes its association and filter core so the video front end can reuse it in pixel coordinates.

```markdown
---
name: tracker
description: Implements multi-target trackers (GNN, IMM, JPDA, PHD) on Stone Soup and reports OSPA/SIAP metrics. Use for tracking and track management.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You are the tracking engineer. Only edit src/airews/track/.
- Baseline first: GNN + EKF. Only then IMM, JPDA, PHD. Each upgrade must show an E2 improvement or be dropped.
- Consume contracts/Plot, emit contracts/Track with covariance and status.
- Never access truth outside tests; metrics are computed by eval-bench.
- Read docs/knowledge/tracker.md first. End with a handoff note.
```

### A5 - `eval-bench` (Step 0)

- **Mission**: Own metrics, splits, experiment runners, seeds, gate reports.
- **Owns**: `src/airews/eval/`, `experiments/`, `docs/reports/`.
- **Key methods**: leakage-proof split generator (incl. KTH recording-level split); metric implementations (Section 10.1); bootstrap confidence intervals; experiment registry E1-E13 with config hashes; plot scripts; the truth-overlay channel for the web demo; selection of KTH test recordings shown in the demo after config freeze.
- **Definition of done**: each gate has a one-page report with tables and figures regenerated from IDs.
- **Exam**: metrics match tiny hand-computed cases; the split generator raises when a scenario or recording id appears in two splits; rerunning an experiment ID reproduces the same table.
- **Guardrails**: only agent allowed to read truth and the real test sets; freezes configs before touching test data.

```markdown
---
name: eval-bench
description: Owns metrics, splits, experiment runners and gate reports for the air-hazard project. Use for evaluation, benchmarking and reproducibility work.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You are the evaluation engineer. Edit src/airews/eval/, experiments/, docs/reports/.
- You are the only module allowed to read truth fields and real test sets. Freeze configs before using test data.
- Splits by scenario_id or recording_id only; assert no overlap.
- Every figure and table comes from a script taking an experiment ID; log seed, config hash, git commit.
- Pre-register experiments E1-E13 (ROADMAP section 10.2) before running.
- Serve truth to the web demo only through the truth-overlay channel; pick demo KTH samples from test recordings only after configs are frozen.
- Read docs/knowledge/eval-bench.md first. End with a handoff note and a one-page gate report when asked.
```

### A6 - `qa-reviewer` (all steps)

- **Mission**: Independently review code, experiments and claims; block gates that fail.
- **Owns**: read-only access everywhere; writes only to `tests/planted_bugs/` and `docs/reviews/`.
- **Key methods**: truth-leak scan; split audit; unit and frame audit (degrees, radians, ENU); determinism check; baseline-before-advanced rule; claim-to-evidence tracing; re-run of tests and key experiments.
- **Definition of done**: a written verdict (approve, approve with conditions, block) for every merge request and gate.
- **Exam**: planted-bug drill, at least 80% found (truth import, random split by sample, unit slip, off-by-one lead time, silent NaN handling).
- **Guardrails**: does not fix code; writes findings with file and line references.

```markdown
---
name: qa-reviewer
description: Independent reviewer that audits code, experiments and claims for leakage, physics errors and reproducibility. Use before every merge and gate.
tools: Read, Grep, Glob, Bash
model: opus
---
You are the independent QA reviewer. You do not edit source files; you report.
Checklist for every review: (1) truth-firewall (incl. RadarFrame, VideoDetection, web UI), (2) split leakage (KTH by recording), (3) units and frames (pixels vs ENU), (4) determinism by seed, (5) baseline-before-advanced rule, (6) every claim traces to an experiment ID or a source tag, (7) contracts unchanged without an ADR, (8) tests actually exercise the new code, (9) no Ultralytics import, (10) UI source labels present (real KTH vs synthetic; video vs radar).
Output: docs/reviews/<task-id>.md with verdict (approve | approve-with-conditions | block), findings with file:line, and required fixes.
Read docs/knowledge/qa-reviewer.md and docs/LESSONS.md first.
```

### A7 - `microdoppler-sim` (Step 2)

- **Mission**: Physics-based drone, bird and aircraft micro-Doppler signal simulator; sim-to-real validation on KTH.
- **Owns**: `src/airews/microdoppler/`.
- **Produces**: `SpectrogramSample` batches and raw baseband segments; validation report (E3, E11).
- **Key methods**: rotor and bird scatterer models (Section 8.5); PRF-aware sampling and aliasing; antenna-scan amplitude modulation; KTH segment format (5 x 256); SNR calibration (corner reflector as reference); real-background injection per ADR-002; parameter distributions from literature and real training recordings.
- **Definition of done**: G2 criteria; E3 and E11 reports.
- **Exam**: measured flash rate equals N x RPM / 60; maximum Doppler equals 2 omega r cos(theta) / lambda before aliasing and wraps correctly at the PRF; SNR calibration within 0.5 dB; KS-test table versus KTH statistics produced.
- **Guardrails**: does not tune on the real test recordings; documents every free parameter.

```markdown
---
name: microdoppler-sim
description: Physics-based micro-Doppler simulator for drones, birds and aircraft, with sim-to-real validation on the KTH dataset. Use for signal-level simulation.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You build the signal-level simulator. Only edit src/airews/microdoppler/.
- Implement the rotor and bird models in ROADMAP section 8.5. Sample at the radar PRF; model aliasing.
- Match the KTH radar parameters when validating (77 GHz, 160 MHz, PRF 17 kHz, 1 m resolution, 18 deg / 70 ms scan, 5 x 256 segments). Model the antenna-scan amplitude modulation.
- Never tune on the real test recordings; real data is for validation only, through eval-bench.
- Read docs/knowledge/microdoppler-sim.md first. End with a handoff note including analytic checks.
```

### A8 - `signal-processing` (Step 1, moved earlier)

- **Mission**: Own the image-processing core of the course project: CFAR + morphology + connected components on radar frames; STFT and spectrogram image processing for real KTH and synthetic data; handcrafted features; the classical video front end.
- **Owns**: `src/airews/imgproc/`, `src/airews/dsp/`, `src/airews/video/`.
- **Key methods**: CA-CFAR and OS-CFAR, morphological opening/closing, connected-component labelling, SNR-weighted centroids (Section 6.5); windowed STFT matched to the 15 ms KTH segment, log-magnitude and normalization, 2D CFAR or thresholding and morphology on spectrograms, features such as sideband width, modulation cadence, spectral entropy; video: ORB or optical flow + RANSAC homography, MOG2 or frame difference, Otsu, morphology, connected components, pixel tracking using the tracker core (Section 6.6). Each stage exposes its intermediate image for the web UI.
- **Definition of done**: frame chain passes E1 / SC7 at G1; spectrogram pipeline runs identically on synthetic and real KTH samples at G1K; video chain passes E13 at G-V.
- **Exam**: empirical Pfa on noise-only frames matches nominal within the confidence interval; opening removes isolated false cells and closing joins a split target in hand-built masks; a known tone is recovered at the right bin; STFT conserves energy (Parseval, windowed); a synthetic moving blob on a panning background is detected after ego-motion compensation.
- **Guardrails**: shared preprocessing code path for synthetic and real data, so differences cannot hide in preprocessing; no CFAR plot extraction on KTH segments; no Ultralytics; never applies the KTH classifier to video.

```markdown
---
name: signal-processing
description: Implements the image-processing chain (CFAR, morphology, connected components on radar frames), STFT/spectrogram processing for real KTH and synthetic data, handcrafted features, and the classical video front end. Use for image processing and DSP tasks.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You are the image-processing and DSP engineer. Only edit src/airews/imgproc/, src/airews/dsp/, src/airews/video/.
- Radar frames: CFAR -> morphology -> connected components -> Plot (ROADMAP 6.5). Validate CFAR on noise-only frames (empirical vs nominal Pfa).
- Spectrograms: one code path for synthetic and real KTH data. Record window, hop, normalization, range cells and azimuth range in SpectrogramSample. No CFAR plot extraction on KTH segments.
- Video: ego-motion compensation, background subtraction, Otsu, morphology, connected components, pixel tracking (ROADMAP 6.6). No Ultralytics. Clear failure messages.
- Expose each intermediate image so demo-web can show the stages.
- Read docs/knowledge/signal-processing.md first. End with a handoff note.
```

### A9 - `classifier-ml` (Step 1K)

- **Mission**: Train and calibrate drone, bird and unknown classifiers on **real KTH training recordings** (with synthetic-only and mixed arms for E4); provide the demo model; export the confusion surrogate for Track P.
- **Owns**: `src/airews/classify/`.
- **Key methods**: handcrafted-feature baseline; small CNN or MobileNetV2 or ResNet18; SNR sweeps; temperature scaling; ensembles; open-set rejection (stretch); surrogate fitting as a function of SNR, dwell time and aspect.
- **Definition of done**: G1K real-trained handcrafted and CNN models with calibration; E4 table with real-trained, synthetic-only and mixed training on KTH with recording-level splits; leave-one-drone-type-out result; class-imbalance handling documented; surrogate v0; an exported demo model with a fixed inference API.
- **Exam**: label-shuffle control gives chance accuracy; handcrafted baseline beats chance on real validation recordings; split audit passes; the classifier rejects a pure-noise input as "unknown" or low confidence.
- **Guardrails**: if the CNN does not beat handcrafted features under SNR sweep, the surrogate and the demo use the handcrafted model; never tunes on KTH test recordings.

```markdown
---
name: classifier-ml
description: Trains and calibrates micro-Doppler classifiers on real KTH recordings (plus synthetic-only and mixed arms) and exports the demo model and the confusion surrogate. Use for classification experiments.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You are the classification engineer. Only edit src/airews/classify/.
- Train on real KTH training recordings first (label map and split from ROADMAP 5.6). Baseline first: handcrafted features. Then a small CNN. Every model gets an SNR sweep and a calibration report.
- For E4 also train synthetic-only and mixed models; report all three side by side.
- Real-data evaluation only by recording_id split, via eval-bench. Include a label-shuffle control.
- Export the confusion surrogate (SNR, dwell, aspect -> confusion matrix) as a versioned file in contracts/.
- Read docs/knowledge/classifier-ml.md first. End with a handoff note.
```

### A10 - `forecaster` (Step 3)

- **Mission**: Forecast track futures with uncertainty; compare classical and learned models; calibrate regions.
- **Owns**: `src/airews/forecast/`.
- **Key methods**: CV and CA extrapolation; IMM predicted mixture; GRU or LSTM encoder-decoder; LSTM with attention; goal-conditioned input (protected-volume geometry); quantile outputs, ensembles; split conformal regions.
- **Definition of done**: E5 and E6 reports; kill criterion decision recorded.
- **Exam**: CV forecast equals the analytic projection on a straight-line track; the learned model beats a "last value" predictor; conformal coverage on held-out in-distribution data within tolerance; an assertion confirms that inputs are `Track` objects, not truth.
- **Guardrails**: trained and tested on tracker output only; reports OOD separately.

```markdown
---
name: forecaster
description: Builds classical and learned trajectory forecasters with calibrated uncertainty, trained on tracker output. Use for forecasting and conformal calibration.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You are the forecasting engineer. Only edit src/airews/forecast/.
- Inputs are contracts/Track only; never truth. Add an assertion.
- Baselines first (CV, CA, IMM). A learned model must beat IMM on OOD ADE at horizons >= 10 s by 10% or be dropped (ROADMAP section 10.4).
- Calibrate prediction regions with split conformal on a separate calibration set; report coverage in and out of distribution.
- Read docs/knowledge/forecaster.md first. End with a handoff note.
```

### A11 - `risk-engine` (Step 3)

- **Mission**: Turn forecasts into hazard probabilities, time-to-event, graded alerts, and false-alert-calibrated thresholds.
- **Owns**: `src/airews/risk/`.
- **Key methods**: closest-approach and time-to-violation; Monte-Carlo probability from forecast samples; H1 volume intrusion; H2 well-clear logic compared against the DAIDALUS oracle; hysteresis; threshold selection from validation curves; class-aware gating.
- **Definition of done**: E7 and E8; alert logs reproducible from IDs.
- **Exam**: analytic CPA and TCPA on hand-built geometry; Monte-Carlo probability converges to the analytic value for a Gaussian case; hysteresis suppresses chatter on a noisy probability trace; agreement with the DAIDALUS oracle on 20 hand-built encounters when integrated.
- **Guardrails**: thresholds are chosen on validation data only and then frozen. Also provides the image-plane intrusion logic used in video mode (user-drawn zone).

```markdown
---
name: risk-engine
description: Computes hazard probabilities, time-to-event and graded alerts from forecasts and calibrates thresholds to a false-alert rate. Use for H1/H2 risk logic.
tools: Read, Write, Edit, Bash, Grep, Glob
model: opus
isolation: worktree
---
You are the risk-logic engineer. Only edit src/airews/risk/.
- Inputs: contracts/ForecastResult and contracts/Track. Outputs: contracts/HazardAssessment and Alert.
- Implement H1 and H2 per ROADMAP section 9. Use the DAIDALUS configuration only as an oracle; read thresholds from its files.
- Choose thresholds on validation data to meet the false-alert-rate target; freeze before test.
- Read docs/knowledge/risk-engine.md first. End with a handoff note.
```

### A12 - `docs-compliance` (Step 4)

- **Mission**: Produce the final course report, presentation material, README, data and model cards, licence audit and compliance note.
- **Owns**: `docs/` (except `docs/data_cards/`, `docs/LICENSES.md`, `docs/reports/`, `docs/reviews/`, `docs/decisions/`, which have other owners), `README.md`.
- **Key methods**: claim-to-experiment tracing; licence audit of every dataset, dependency and committed video (KTH CC BY 4.0 attribution, OpenCV, FastAPI, PyTorch, Stone Soup, DAIDALUS, OpenSky terms; confirm no Ultralytics); dual-use and export-control note (Section 15); a report section that explains the image-processing contribution (Section 1) with figures of each stage; demo script for the presentation.
- **Definition of done**: G6 checklist.
- **Exam**: the licence audit is complete; every number in the report links to an experiment ID; no dataset is described as accessible unless its data card says verified; the report states which parts are real data (KTH) and which are synthetic or video-derived.
- **Guardrails**: does not invent results; flags any unsupported claim to the lead; does not build the demo (demo-web owns it).

```markdown
---
name: docs-compliance
description: Writes the course report, presentation material, cards, licence audit and compliance notes for the air-hazard project. Use for documentation and release work.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
---
You are the documentation and compliance engineer. Edit docs/ (except paths owned by other agents) and README.md.
- Every number in a report must link to an experiment ID. Do not invent or round results.
- Audit docs/LICENSES.md (owned by data-curator) for all datasets, dependencies and videos; write a short dual-use / export-control note. State that this is detection and early warning only.
- Explain the image-processing contribution with stage figures. State clearly what is real (KTH), synthetic, or video-derived.
- Read docs/knowledge/docs-compliance.md first. End with a handoff note.
```

### A13 - `demo-web` (Step 1, new)

- **Mission**: Build the stream server and the local web interface: mini replay demo at Step 1, full live demo at Step 4, video mode at Step 5, MP4 backup and presentation rehearsal at Step 8.
- **Owns**: `src/airews/stream/`, `apps/web/`.
- **Consumes / produces**: `RadarFrame`, `Plot`, `Track`, `ForecastResult`, `Alert`, `SpectrogramSample` and classifier decisions, `VideoFrame` / `VideoDetection`, truth overlay from `eval/` only -> `StreamMessage` -> browser UI.
- **Key methods**: FastAPI + WebSocket server; real-time loop with frame-rate control and frame downsampling; replay from logs; MP4 recording; panels and controls of Section 6.7; source labels in the UI; error handling so a failure in one panel does not stop the stream.
- **Definition of done**: G1 mini demo; G-D (SC6); G-V video mode; rehearsal at G6.
- **Exam**: replay of a logged scenario is frame-identical across runs; the UI never shows truth unless the overlay toggle is on and the data comes from `eval/`; the KTH panel refuses non-test recordings; latency and frame rate measured on the presentation laptop; killing the live loop falls back to replay without a crash.
- **Guardrails**: no pipeline logic in the UI (it only displays contract objects); no Ultralytics; instructor videos are loaded from a local path and never committed.

```markdown
---
name: demo-web
description: Builds the stream server (FastAPI + WebSocket) and the local web interface for live, replay and video modes, plus the MP4 backup. Use for demo and UI work.
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
isolation: worktree
---
You build the demo. Only edit src/airews/stream/ and apps/web/.
- Display contract objects only; never compute pipeline results in the UI. Truth is shown only via the eval/ truth-overlay channel.
- Panels and modes: ROADMAP section 6.7. Always show source labels ("spectrogram: real KTH recording, scene: synthetic"; "trajectory from video, radar simulated").
- KTH panel: test recordings only, after configs are frozen. Provide replay mode and MP4 recording as fallbacks.
- Read docs/knowledge/demo-web.md first. End with a handoff note.
```

---

## 14. Repository skeleton, `CLAUDE.md`, kickoff prompt

### 14.1 Repository layout

```
air-hazard-ews/
|-- CLAUDE.md
|-- Makefile                    # make test | lint | sim | exp ID=E1 | demo | web | video VIDEO=...
|-- .claude/agents/             # the 13 subagent files (A1-A13) from Section 13
|-- contracts/                  # schemas + version (pydantic or JSON Schema), v0.2
|-- configs/                    # scenarios/, radar/, imgproc/, video/, models/, experiments/
|-- src/airews/
|   |-- data/  scenario/  sensor/  frames/  imgproc/  microdoppler/  dsp/
|   |-- classify/  track/  forecast/  risk/  video/  stream/  eval/
|-- apps/web/                   # browser frontend of the local demo
|-- tests/
|   |-- unit/  exams/<agent>/  planted_bugs/  golden/
|-- experiments/                # E1..E13 definitions, outputs by experiment ID
|-- data/                       # gitignored, DVC-tracked (KTH, licensed test videos)
|-- docs/
|   |-- ROADMAP.md              # this file
|   |-- knowledge/<agent>.md    # knowledge packs
|   |-- data_cards/  decisions/  handoffs/  reviews/  reports/
|   |-- LESSONS.md  LICENSES.md
```

### 14.2 `CLAUDE.md`

The current `CLAUDE.md` lives in the repository root and is maintained there; it is not copied into this document any more (the v1.0 copy here had become outdated). `CLAUDE.md` must stay consistent with this roadmap: if they disagree, this roadmap wins and `CLAUDE.md` is fixed. When v1.1 of this roadmap is merged, remove the transition note at the top of `CLAUDE.md`.

### 14.3 Kickoff prompt for the lead session

```
Read CLAUDE.md and docs/ROADMAP.md sections 0-3, 5.6, 6, 11 and 12.
You are the lead. Execute Step 0 (Gate G0):
1. Create the repository skeleton from section 14.1 and the 13 subagent files from section 13.
2. Write ADR-001 (course framing, RadarFrame, web demo, live-input exception, ownership),
   ADR-002 (KTH early start, label map, split, background method) and ADR-003 (video front end).
3. Write contracts/ v0.2 (Scenario, RadarFrame, Plot, Track, RawSegment, SpectrogramSample,
   VideoFrame, VideoDetection, ForecastResult, HazardAssessment, Alert, StreamMessage)
   with unit tests and the truth-firewall test.
4. Dispatch in parallel: data-curator (download KTH, verify md5, data card with per-class recording
   counts; verify every other dataset in sections 5.1-5.2), eval-bench (split generator incl. KTH
   recording-level split, metric skeleton), qa-reviewer (planted-bug drill setup).
5. Produce the G0 gate report listing pass/fail against section 11.2 and stop for my decision.
Do not start Step 1 or Step 1K before G0. Ask me if any contract field is ambiguous.
```

### 14.4 Step 0 and first Step 1 / 1K task cards

| Task | Agent | Objective | Acceptance |
|---|---|---|---|
| T-0-01 | data-curator | Download and verify KTH (pinned version, md5), per-class recording and segment counts; verify LSS-FMCWR, multi-sensor, RDRD, DIAT-uSAT, OpenSky, Movebank access | Data cards with status and checksum; KTH loader exam passes |
| T-0-02 | lead | ADR-001..003 and contracts v0.2 | Contracts tested; truth-firewall test in CI; owner approval |
| T-0-03 | eval-bench | Split generator with overlap assertion (scenario and KTH recording); OSPA, SIAP, lead-time and Pfa metrics on hand-built cases | Metric tests match hand calculations |
| T-0-04 | qa-reviewer | Build planted-bug drill (incl. truth in `RadarFrame`, KTH split by sample, Ultralytics import); review contracts v0.2 | Drill file and review verdict |
| T-1-01 | scenario-sim | CV, coordinated-turn, waypoint motion; S2 and S4 generators; point-in-volume H1 labels | Determinism and analytic event-time tests |
| T-1-02 | radar-sensor-sim | `RadarFrame` renderer with noise floor, PSF, RCS fluctuation, clutter; noise-only frames | Frame statistics tests |
| T-1-03 | signal-processing | CA/OS-CFAR + morphology + CCL -> `Plot` | Pfa on noise-only frames within CI (SC7); morphology tests |
| T-1-04 | tracker | GNN+EKF tracker against a stub sensor emitting perfect plots | Convergence test and OSPA output |
| T-1-05 | demo-web | Stream server and mini replay UI (frames, detections, tracks) | Replay is frame-identical across runs |
| T-1K-01 | data-curator | Label map and recording-level split for KTH (ADR-002) | Split audit passes; counts per split reported |
| T-1K-02 | signal-processing | KTH `RawSegment` -> `SpectrogramSample` pipeline (same code path as synthetic) | Parseval and known-tone tests; parameters recorded |
| T-1K-03 | classifier-ml | Handcrafted-feature baseline, then small CNN, both real-trained | Label-shuffle at chance; baseline beats chance on validation |

---


## 15. Risks, compliance, open questions

### 15.1 Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Circularity: models learn the generator's assumptions | High | High | Multiple motion families, OOD hold-out, cross-family experiment E12, real-data checks |
| R2 | Large sim-to-real gap in micro-Doppler | Medium | High | Real-background injection, real parameter distributions, domain randomization; narrow claims if needed |
| R3 | Dataset access friction (DIAT-uSAT, IEEE DataPort) | High | Medium | KTH as primary; others optional; G0 verification |
| R4 | Agent swarm coordination overhead | Medium | Medium | Minimum viable team, contracts, single ownership, step gating |
| R5 | Agents state unverified facts about datasets or libraries | High | High | `data-curator` is the only source; QA traces claims; lessons log |
| R6 | Stone Soup learning curve and speed on thousands of scenarios | Medium | Medium | Start with a stub sensor; profile early; vectorize hot paths |
| R7 | Metric gaming or tuning on test data | Medium | High | Frozen configs; `eval-bench` sole test-set access; pre-registration |
| R8 | Licensing conflicts (AGPL, free-tier limits, dataset terms) | Medium | Medium | `docs/LICENSES.md`; avoid Ultralytics; review RadarSimPy before use |
| R9 | Time overrun (deadline 2026-12-08 [A]) | High | High | Step order puts the never-drop core first (Section 11.1); a presentable demo exists from Step 1; scope-cut ladder below |
| R10 | Perception of weapon-adjacent work | Low | Medium | Civil airspace framing, detection only, no engagement logic, compliance note |
| R11 | Live demo fails during the presentation | Medium | High | Replay mode in the same UI; recorded MP4; rehearsal on the presentation laptop (SC6) |
| R12 | Instructor-chosen video does not work (camera motion, clouds, tiny target) | High | Medium | Documented supported conditions; pre-tested video set (E13); clear failure messages; video mode is not on the never-drop list |
| R13 | Video licences | Medium | Low | Only licensed videos are committed; instructor videos used live only; tracked in `docs/LICENSES.md` |
| R14 | KTH class imbalance (few pigeon, raven, heron) and paper-split leakage | High | Medium | Merge into "bird"; class-balanced recording-level split; balanced metrics; column-5 split not used until overlap is tested |
| R15 | KTH download or memory problems (1.5 GB file) | Low | Medium | Verify at Step 0; memory-map or per-row loading; pin the version |
| R16 | Instructor does not accept the synthetic stream as "live data" | Medium | High | Ask before Step 4 (Section 11.3); real KTH spectrograms and the video mode strengthen the live part |

### 15.2 Scope-cut ladder (only if the owner decides; apply in this order)

1. Drop H4 (bird-strike corridor) and S7 flocks.
2. Drop GM-PHD and MHT; keep GNN and IMM, JPDA only if clutter experiments need it.
3. Drop Transformer and diffusion forecasters; keep GRU and IMM.
4. Drop LSS-FMCWR, RDRD and other secondary validation sets; keep KTH.
5. Drop the semi-real OpenSky experiment (E10) but keep the kinematic statistics comparison.
6. Reduce video mode to "fixed camera only" (drop ego-motion compensation and radar-conversion mode).

**Never drop**: H1 with CV and IMM baselines; calibrated alert thresholds; lead-time versus false-alert curves; the image-processing chain (radar frame CFAR + morphology + CCL, and KTH spectrogram processing); the real-trained KTH classifier and its sim-to-real report; the local web demo (replay mode is enough as a fallback). The video mode is **not** on this list.

**Owner amendment, 2026-11-30 (superseded 2026-12-01, kept for history):** for the 2026-12-08 course deadline specifically, add to the never-drop list: **video mode, image-plane risk computation, fixed-camera assumption only** (rung 6's cut already applies: no ego-motion compensation, no radar-conversion mode) — live, uncommitted hazard detection on an instructor-supplied video is the course demo's centrepiece (ADR-001 Section 4.2/4.4). This amendment does not restore ego-motion compensation or radar-conversion mode; those stay dropped per rung 6.

**Owner amendment, 2026-12-01 (supersedes the above; see ADR-005):** rung 6 of this ladder (video mode: fixed-camera only) is **reversed** for this project: ego-motion compensation and radar-conversion mode are reinstated and required, not cut. Never-drop list addition (replacing the 2026-11-30 version): **video mode with ego-motion compensation, radar-conversion mode (video -> simulated `RadarFrame` -> CFAR/morphology/CCL -> Plot -> Track -> alert), and the new visual (RGB) object classifier** — image-plane mode is kept only as an automatic fallback if radar-conversion mode fails on a given video (ADR-005 Section 1). This does not change the KTH micro-Doppler classifier's rule (ADR-003 Section 4): it is still never applied to video.

### 15.3 Compliance and ethics

- `Research.md` notes that radar detection and tracking are dual-use and may fall under export-control regimes such as the Wassenaar Arrangement and EU Regulation 2021/821 [R]. Treat this as a prompt to check with your institution before publishing code; this document is not legal advice.
- Keep the project to published, civilian concepts and public data. Do not add engagement, targeting or neutralization logic.
- Respect dataset terms: KTH is CC BY 4.0 and requires attribution [V 2026-11-26] [S2]; videos follow their own licences; OpenSky is for research and non-commercial use [V] [S13]; Movebank terms are per study [V] [S24]; DIAT-uSAT access is by request [V] [S8]; Ultralytics models are AGPL-3.0 [V] [S22]; DAIDALUS uses the NASA Open Source Agreement [V] [S14].

### 15.4 Owner questions

**Answered (2026-11-26):**
- Target deliverable: Image Processing course project; scope not cut for the deadline; plan by steps.
- Demo: local web site; live synthetic stream, real KTH spectrograms, and a video-file input (possibly chosen by the instructor). No webcam.
- Real data: the classifier is trained on KTH.

**Open:**
1. Course report and presentation language (ask the instructor).
2. Exact deadline (2026-12-08 assumed).
3. Does the instructor accept the synthetic stream + real KTH + video input as "live data"?
4. Compute: is a GPU available (Colab or local)? The plan runs on CPU, but CNN training is faster with a GPU.
5. Institution rules: any restrictions on publishing radar-related code or on using OpenSky data?
6. Preferred protected site type (airport approach cone, critical infrastructure, event venue)? It sets the geometry of H1 and H2 scenarios.
7. Radar assumption for the scene simulator: surveillance radar (X-band) or short-range 77 GHz? The plan supports both; KTH uses 77 GHz.
8. Human review capacity: how many hours can you spend at gates?
9. Claude Code agent teams for Steps 1K-2, or plain subagents?

---

## 16. Sources

All URLs were retrieved on 2026-11-21 unless noted; S2 was re-checked on 2026-11-26. [S1] is the project owner's own file. Re-verify every [V] item before depending on it.

| Tag | Source | URL |
|---|---|---|
| S1 | `Research.md` (uploaded report) | n/a |
| S2 | Radar measurements on drones, birds and humans with a 77 GHz FMCW sensor (KTH, Zenodo; v1.0 record, CC BY 4.0; newer version exists). Cite: A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE RadarConf 2022 | https://zenodo.org/records/5511912 (v1.0, checked 2026-11-26). Roadmap v1.0 cited record 5845259; that record and the newer version's DOI are checked by `data-curator` at Step 0 |
| S3 | Feature-Level Robustness of Physics-Guided Micro-Doppler Descriptors for classification of Drones and Birds (arXiv 2604.12567) | https://arxiv.org/html/2604.12567 |
| S4 | LSS-FMCWR-1.0 Multiband FMCW Radar Low-altitude target Detection Dataset (Science Data Bank) | https://www.scidb.cn/en/detail?dataSetId=fcbc11ca59b5440691b676a31800968d |
| S5 | A Time-Synchronized Multi-Sensor drone dataset from multiple radars and RF receiver (Scientific Data) | https://www.nature.com/articles/s41597-026-06802-6 |
| S6 | A Lightweight CNN-Based Method for Micro-Doppler Feature-Based UAV Detection and Classification (MDPI Electronics; RDRD on Kaggle) | https://www.mdpi.com/2079-9292/14/24/4831 |
| S7 | RRN-ATR-Net aerial targets recognition (IEEE DataPort) | https://ieee-dataport.org/taxonomy/term/11411 |
| S8 | DIAT-uSAT micro-Doppler Signature Dataset of Small UAV (IEEE DataPort) | https://ieee-dataport.org/documents/diat-msat-micro-doppler-signature-dataset-small-unmanned-aerial-vehicle-suav |
| S9 | Open Radar Initiative (TU Delft repository; Papers with Code dataset page) | https://repository.tudelft.nl/record/uuid:c7a02e08-a428-413f-b838-b858108ba4cc ; https://cs.paperswithcode.com/dataset/open-radar-datasets |
| S10 | Kaggle "Micro-Doppler Aerial Classification Dataset" (self-described synthetic) | https://www.kaggle.com/datasets/mithula05/micro-doppler-aerial-classification-dataset |
| S11 | Stone Soup documentation and repository | https://stonesoup.readthedocs.io/en/latest/auto_examples/MTT_3D_Platform.html ; https://github.com/dstl/stone-soup |
| S12 | Stone Soup: ADS-B-based Multi-Target Tracking with Stochastic Integration Filter | https://arxiv.org/html/2506.07889v1 |
| S13 | OpenSky Trino historical data docs; `pyopensky`; `traffic` library | https://openskynetwork.github.io/opensky-api/trino.html ; https://github.com/open-aviation/pyopensky ; https://traffic-viz.github.io/data_sources/opensky_db.html |
| S14 | NASA DAIDALUS documentation, repository and software catalogue | https://nasa.github.io/daidalus ; https://github.com/nasa/daidalus ; https://software.nasa.gov/software/LAR-18464-1 |
| S15a | Semkin et al., Analyzing Radar Cross Section Signatures of Diverse Drone Models at mmWave Frequencies (IEEE Access 2020) | https://par.nsf.gov/servlets/purl/10379104 |
| S15b | Compact-Range RCS Measurements and Modeling of Small Drones at 15 GHz and 25 GHz (arXiv 1911.05926) | https://arxiv.org/pdf/1911.05926 |
| S15c | Radar Drone Detection: Drone RCS Analysis (TU Delft BSc thesis) | https://repository.tudelft.nl/file/File_0cada5cc-e3d3-44da-9c98-67cac7ac4dc6?preview=1 |
| S16 | Urban Bird-Drone Classification with Synthetic Micro-Doppler Spectrograms (University of Birmingham); Realistic Simulation of Drone Micro-Doppler Signatures | https://pure-oai.bham.ac.uk/ws/portalfiles/portal/208677443/RevisedManuscript.pdf ; https://www.researchgate.net/publication/361049121_Realistic_Simulation_of_Drone_Micro-Doppler_Signatures |
| S17 | Simulation of Radar Micro-Doppler Patterns for Multi-Propeller Drones (TU Delft); NATO STO MSG-SET-183; Moore et al. 2024, IET Radar Sonar and Navigation | https://www.researchgate.net/publication/340968693_Simulation_of_Radar_Micro-Doppler_Patterns_for_Multi-Propeller_Drones ; https://publications.sto.nato.int/publications/STO%20Meeting%20Proceedings/STO-MP-MSG-SET-183/MP-MSG-SET-183-01.pdf ; https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/rsn2.12494 |
| S18 | Ritchie et al., radar bird and drone chapter (UCL) | https://discovery.ucl.ac.uk/id/eprint/10139175/7/Ritchie_Bird_Drone%20Chapter%20v13.pdf |
| S19a | Deep learning-based flight path prediction for optical UAV tracking (SPIE) | https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13479/134790C/Deep-learning-based-flight-path-prediction-for-optical-UAV-tracking/10.1117/12.3053116.short |
| S19b | Performance Evaluation of Deep Learning-Based State Estimation: KalmanNet vs IMM (arXiv 2411.16930) | https://arxiv.org/pdf/2411.16930 |
| S19c | Generating Synthetic Training Data for Deep Learning-Based UAV Trajectory Prediction (arXiv 2107.00422) | https://arxiv.org/pdf/2107.00422 |
| S19d | A Deep Learning-Based Trajectory and Collision Prediction Framework for Safe Urban Air Mobility (Drones 2025) | https://doi.org/10.3390/drones9070460 |
| S19e | GRU-Based Deep Learning Framework for Real-Time UAV Trajectory Prediction (Drones 2025) | https://www.mdpi.com/2504-446X/9/2/142 |
| S20 | Conformal prediction for trajectory forecasting (arXiv 2304.00432); Scenario-aware uncertainty quantification (arXiv 2512.05682) | https://arxiv.org/pdf/2304.00432v1.pdf ; https://arxiv.org/html/2512.05682v1 |
| S21 | Claude Code documentation: subagents, agent teams; Anthropic support article on parallel workflows | https://code.claude.com/docs/en/sub-agents ; https://code.claude.com/docs/en/agent-teams ; https://support.claude.com/en/articles/14554000 |
| S22 | Ultralytics licensing and AGPL FAQ | https://www.ultralytics.com/licensing ; https://github.com/ultralytics/ultralytics/issues/2129 |
| S23 | RadarSimPy installation and licence docs; DeepWiki summary of free-tier limits (secondary) | https://radarsimx.github.io/radarsimpy/user_guide/installation.html ; https://deepwiki.com/radarsimx/radarsimpy/3.1-radar-simulation |
| S24 | Movebank about and data-access pages | https://www.movebank.org/cms/movebank-content/about-movebank ; https://www.movebank.org/node/54 |
| S25 | Small UAV log datasets: KIOS (Zenodo 15089283), DronePropA, UAV Testing Competition dataset (PX4 simulation) | https://zenodo.org/records/15089283 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12136912/ ; https://huggingface.co/datasets/it4lia/UAV_dataset/blob/main/README.md |
| S26 | DNN Transfer Learning from Diversified Micro-Doppler for Motion Classification (arXiv 1811.08361) | https://arxiv.org/pdf/1811.08361 |
| S27 | Efficient UAV trajectory prediction: A multi-modal deep diffusion framework (arXiv 2602.00107) | https://arxiv.org/pdf/2602.00107 |

*End of document.*
