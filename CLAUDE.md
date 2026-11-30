# airews - Air-Domain Radar Hazard Early-Warning (synthetic-first)

Read this file at the start of every session. It is deliberately short; depth lives in `docs/ROADMAP.md`.
**Source of truth: `docs/ROADMAP.md` (v1.0, 2026-11-21).** If this file and the roadmap disagree, the roadmap wins; then fix this file.

## Language
- Talk to the project owner in **Turkish**.
- Code, identifiers, comments, docstrings, commit messages, ADRs, reports and docs are in **English**.

## Mission
Forecast airspace hazards *before* they happen from synthetic radar data (validated on public real recordings) and issue graded alerts with a measured lead time at a controlled false-alert rate.

- **H1** protected-volume intrusion by a drone (core)
- **H2** loss of well-clear between a drone and a manned aircraft (core; DAIDALUS / DO-365 style as labeling oracle only)
- **H3** drone-vs-bird ambiguity = nuisance-alert control (core, as a metric)
- **H4** bird-strike corridor (stretch) | **H5** weather hazards (future work, out of scope now)

**Scope**: air domain only (small drones, birds, manned aircraft). No hardware, no live feeds, no sea/land/SAR/GPR, no Jetson/TensorRT.
**Detection and early warning for civil airspace protection only. Never add engagement, targeting or neutralization logic.**
Every result is a *simulation-validated method*. Never claim field performance.

## Headline metric
**Lead time at a fixed false-alert rate** (early-warning recall vs false alerts per hour of benign traffic, per lead-time bucket). Not mAP.
Success criteria: SC1 deterministic rerun from seed; SC2 H1 recall at lead >= 20 s at <= 1 false alert/h [A] with CIs vs CV and IMM baselines; SC3 synthetic-only classifier tested on real KTH with leakage-free split (gap reported, no minimum promised); SC4 ECE <= 0.05 [A] and conformal coverage within 2 pp of nominal in-distribution; SC5 every number traces to an experiment ID + config hash.

## Hard rules
1. **Contracts first.** `contracts/` is the only shared interface. Changes need an ADR (`docs/decisions/`) and a version bump.
2. **Single ownership.** Edit only your own directories (table below). Ask others via a handoff note.
3. **Truth firewall.** Only `src/airews/eval/` may read truth fields. `Plot` objects carry no truth and no entity ids. CI fails otherwise.
4. **Units/frames.** SI everywhere. Local ENU, radar at origin, metres. Angles in radians, time in seconds.
5. **Reproducibility.** Pass a `numpy.random.Generator` explicitly; no global seeds. Log seed + config hash + git commit.
6. **Splits** by `scenario_id` (synthetic) or `recording_id` (real). **Never random by sample.** Assert no overlap.
7. **Forecasters and risk modules consume tracker output (`Track`), never truth.**
8. **Only `data-curator` downloads data.** Record URL, date, version, licence, checksum in `docs/data_cards/`. Never say a dataset is accessible unless access was tested (status: verified | request-required | unavailable | deferred).
9. **Baselines first.** Advanced models start only after the baseline passes its gate. A learned model must beat the strong classical baseline (IMM, handcrafted features) on held-out and OOD data, or it is dropped and the negative result is reported.
10. **No claim without evidence:** an experiment ID or a source tag `[S#]`. Label statements `[V]` verified, `[R]` from Research.md unchecked, `[A]` assumption (changeable only via ADR).
11. **Test data discipline.** Real-data test sets are touched only by `eval-bench`, after configs are frozen. Thresholds are chosen on validation data, then frozen. Never tune on the real test set.
12. **Circularity guard.** Generator and learned models must not share the same simplifying assumptions: several motion families, at least two held out for OOD, wider parameter ranges at test time, mandatory cross-family experiment (E12).

## Do NOT (corrections to `Research.md`, see ROADMAP section 3)
- Do not trust `Research.md` for dataset or tool claims. It is a broad multi-domain survey; the roadmap overrides it.
- **DIAT-uSAT** is access-by-request (not open). Optional only; never plan on it for Weeks 1-5. Primary real data = **KTH 77 GHz FMCW** (Zenodo 5845259; pin the version, read the licence, split by recording).
- **Open Radar Initiative** is ground surveillance. Excluded from the air plan.
- **RadarSimPy**: pre-built module, free tier is very limited. Optional cross-check only, after licence review. Micro-Doppler simulator is in-house NumPy/SciPy.
- **No YOLO + ByteTrack on images.** Radar gives sparse plots. Tracking backbone = **Stone Soup** (GNN, IMM, JPDA, GM-PHD). ByteTrack's two-stage association is an experiment only.
- **No Ultralytics** (AGPL-3.0) unless the whole repo is released under AGPL-3.0.
- No TensorRT/Jetson (use ONNX export + CPU latency benchmark). No SSDD/HRSID/RadarScenes/CARRADA/GPR.
- The Kaggle / Hugging Face "micro-Doppler aerial" sets are self-described synthetic: smoke tests only, never validation.

## Architecture (ROADMAP section 6)
- **Track P** (kinematic core): `Scenario` -> radar-sensor-sim -> `Plot` -> tracker -> `Track` -> forecaster -> `ForecastResult` -> risk-engine -> `HazardAssessment` / `Alert`.
- **Track S** (signal): micro-Doppler sim -> STFT / range-Doppler / CFAR -> classifier + calibration -> **confusion surrogate** (confusion vs SNR, dwell, aspect).
- Surrogate feeds class likelihoods into Track P plots; until Gate G2 Track P runs **class-agnostic**.
- Contracts: `Scenario`, `Plot`, `Track`, `SpectrogramSample`, `ForecastResult`, `HazardAssessment`, `Alert`.
- Forecast horizons T_h in {10, 30, 60} s [A]. Alert tiers: Advisory (60 s) / Caution (30 s) / Warning (10 s), with hysteresis.
- KTH radar parameters for sim-to-real: 77 GHz, 160 MHz bandwidth, 17 kHz PRF, 1 m range resolution, 1 deg beamwidth. Rotor tip Doppler can alias at this PRF; the simulator must sample at PRF.

## Agents and ownership
Lead = the human owner + main session; the lead is the **sole dispatcher** (design so subagents need not spawn subagents). Subagent files live in `.claude/agents/<name>.md`.

| Agent | Wave | Owns |
|---|---|---|
| `data-curator` | 1 | `data/`, `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md` |
| `scenario-sim` | 1 | `src/airews/scenario/`, `configs/scenarios/` |
| `radar-sensor-sim` | 1 | `src/airews/sensor/` |
| `tracker` | 1 | `src/airews/track/` |
| `eval-bench` | 1 | `src/airews/eval/`, `experiments/`, `docs/reports/` |
| `qa-reviewer` | all | read-only everywhere; writes `tests/planted_bugs/`, `docs/reviews/` |
| `microdoppler-sim` | 2 | `src/airews/microdoppler/` |
| `signal-processing` | 2 | `src/airews/dsp/` |
| `classifier-ml` | 2 | `src/airews/classify/` |
| `forecaster` | 3 | `src/airews/forecast/` |
| `risk-engine` | 3 | `src/airews/risk/` |
| `docs-compliance` | 3 | `docs/`, `README.md`, `apps/demo/` |

Minimum viable team: lead, scenario-sim, radar-sensor-sim, tracker, eval-bench, qa-reviewer. Start Wave 2/3 only after the previous gate passes.
The builder never signs off its own work; `qa-reviewer` does (verdict: approve | approve-with-conditions | block).

## Workflow
1. Lead writes a **task card** per dispatch (TASK-ID, Agent, Objective, Inputs, Outputs, Constraints, Acceptance, Do not). Template: ROADMAP 12.4.
2. Agent reads its knowledge pack `docs/knowledge/<agent>.md` and `docs/LESSONS.md` first.
3. Agent works in its own worktree (`isolation: worktree`), one branch per task.
4. Agent ends with a **handoff note** in `docs/handoffs/` (What was done / Where / Evidence / Assumptions changed / Open issues / Next agent needs).
5. Merge only when: tests green + `qa-reviewer` verdict posted + no contract change without an ADR.
6. After every gate append to `docs/LESSONS.md` (what failed, why, which rule prevents it).

## Gates (12 weeks; the owner decides go/no-go at each, from a one-page report by eval-bench + qa-reviewer)
G0 foundations (contracts v0.1, data cards, CI, truth-firewall test) -> G1 Track P v0 (200 deterministic scenarios, E1, GNN+EKF) -> G2 Track S v0 (E3, E4, surrogate v0) -> G3 forecast and risk v0 (E5, E7) -> G4 integration (E8, E9) -> G5 hardening (E6, E10, E11, E12, red-team closed, configs frozen) -> G6 release. Pass conditions: ROADMAP 11.2.
Experiments E1-E12 are **pre-registered before running** (ROADMAP 10.2). At least 5 seeds per learned config, bootstrap CIs, one frozen test set per experiment, every figure from a script taking an experiment ID.

## Kill criteria (dropping a model is a successful, documented outcome)
- Learned forecaster does not beat IMM on OOD ADE at horizons >= 10 s by >= 10%: drop it, keep IMM.
- Deep classifier does not beat handcrafted features under the SNR sweep: use handcrafted features in the surrogate.
- Class-aware risk does not reduce nuisance alerts: fall back to class-agnostic.
- Very large signal-level sim-to-real gap: increase randomization + real-background injection once; if still large, narrow claims to "method demonstration".

## Scope-cut ladder (apply in this order)
1 drop H4 + S7 flocks -> 2 drop GM-PHD/MHT (keep GNN, IMM; JPDA only if needed) -> 3 drop Transformer/diffusion forecasters (keep GRU + IMM) -> 4 drop secondary validation sets (keep KTH) -> 5 drop E10 semi-real OpenSky (keep kinematic stats comparison).
**Never drop:** H1 with CV and IMM baselines, calibrated alert thresholds, lead-time vs false-alert curves, sim-to-real report on KTH.

## Definition of Done (all agents)
Tests added and green; docstring with assumptions marked `[A]`; metrics logged with experiment ID; handoff note written; `qa-reviewer` verdict for gate-relevant work. No invented or rounded results.

## Compliance
Radar detection/tracking is dual-use (Wassenaar, EU 2021/821); keep to published civilian concepts and public data; owner checks institutional rules before publishing code. Respect data terms: OpenSky research/non-commercial, Movebank per study, DAIDALUS NASA Open Source Agreement. Track every licence in `docs/LICENSES.md`.

## Commands (defined at G0)
`make test` | `make lint` | `make sim CONFIG=...` | `make exp ID=E1`

## Where to look
- `docs/ROADMAP.md`: sections 1-3 decisions and corrections; 5 data; 6-10 design; 11 gates; 12-13 agents; 15 risks.
- `docs/knowledge/<agent>.md`, `docs/LESSONS.md`, `docs/decisions/`, `docs/data_cards/`.
- Claude Code mechanics change fast: check `/help` and the current docs before relying on a subagent frontmatter field.

## Current status (lead updates after every gate)
- Phase: 0 Foundations. Gate G0: not started.
- Kickoff: lead reads this file + ROADMAP sections 1-3, 6, 11, 12, then executes Phase 0 and stops for owner decision at the G0 report. Do not start Wave 2 or 3 early.
- Open owner questions (ROADMAP 15.4): GPU availability, target deliverable (course/thesis/paper), institution rules, protected-site type, radar assumption (X-band surveillance vs 77 GHz), review hours per week, agent teams in Wave 2 or not.
