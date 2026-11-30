# ADR-005: Video-radar fusion and the visual object classifier

| | |
|---|---|
| Status | Proposed (approved by owner, 2026-12-01) |
| Date | 2026-12-01 |
| Scope | Step 5 (`src/airews/video/`), new radar-conversion dependencies (`src/airews/imgproc/`, `src/airews/sensor/`, `src/airews/frames/`, `src/airews/scenario/`, `src/airews/track/`, `src/airews/forecast/`, `src/airews/risk/`), `src/airews/stream/`, `apps/web/`, `contracts/_base.py`, `contracts/video.py` |
| Depends on | ADR-001 Section 4 (live-input exception, unchanged), ADR-003 (video front end, amended by Section 1 and Section 2 below), ADR-004 (truth namespace, unchanged) |
| Supersedes | The `ROADMAP.md` owner amendment of 2026-11-30 (Sections 11.1 and 15.2), to the extent described in Section 1 |

All decisions below are [A] unless marked otherwise. They change only through a new ADR.

## 0. Why this ADR exists

On 2026-11-30 the owner cut video mode to "image-plane, fixed-camera only" for the 2026-12-08 deadline, dropping ego-motion compensation and radar-conversion mode (`ROADMAP.md` Sections 11.1/15.2). On 2026-12-01 the owner specified the actual course-demo requirement in more detail: the demo must detect, classify (airplane/helicopter/drone/bird, rejecting clouds), track and tier-alert objects in an instructor-supplied video, tolerate camera motion, never crash, and — this is the course-identity requirement, since this is an Image Processing course and the project's identity is "image processing *in radar*" — the video-derived scene must be re-rendered as a simulated `RadarFrame` and re-detected through the project's own CFAR + morphology + connected-components chain, with alerts coming from that radar chain and every intermediate image visible in the UI. This directly reinstates work the 2026-11-30 amendment had cut, and adds a genuinely new capability (visual classification) that no prior ADR covers. Per `ADR-001` Section 4's and `ADR-003`'s own "reverse only by a new ADR" rule, this ADR is that new ADR.

## 1. Reinstating ego-motion compensation and radar-conversion mode

**Decision.** The 2026-11-30 cut is reversed for the remainder of this project. Ego-motion compensation (ORB features + RANSAC homography; a degenerate/unreliable homography raises a clear `VideoFrontEndError` such as "camera motion too fast" rather than crashing or silently mis-detecting) and radar-conversion mode (Section 2 below) are **required** for the course demo, not optional stretch goals. Image-plane mode (the geometric heuristic already built under task T-5-00) is kept as an **automatic fallback**: if ego-motion compensation fails on a given video, or radar-conversion mode's assumptions do not apply, the pipeline degrades to image-plane risk rather than stopping. This also satisfies the "never crash, explain why" requirement end to end.

**Rationale.** The course demo's centrepiece is live hazard detection on a video the instructor hands over at presentation time; that video is not guaranteed to be filmed from a fixed camera.

**Reverse if.** Never by convenience; only a new ADR, e.g. if testing on the licensed video set (Section 5) shows ego-motion compensation to be unworkable in the remaining time, in which case the kill criterion in `ADR-003` Section 6 (documented limitation, fixed-camera-only, "the demo runs on synthetic + KTH") applies.

## 2. Radar-conversion mode becomes the alert source

**Decision.** `ROADMAP.md` Section 6.6's radar-conversion mode — already specified, not new — is built out in full and is the source of the alerts shown in the demo:

`VideoFrame` → ego-motion compensation → detector (MOG2/Otsu/morphology/CCL, already built) → classifier (Section 3) → pixel tracker (already built) → trajectory + visual class → **adapter**: wrap into `ScenarioSpec(family="video", ...)` (the field already reserves this value, `contracts/scenario.py:50`) using an `[A]` real-world-size table keyed by `VisualClass` (airplane ≈35 m wingspan, helicopter ≈12 m rotor span, drone ≈0.5 m, bird ≈0.3 m) feeding the existing pinhole-camera-model range estimate → `radar-sensor-sim` renders a `RadarFrame` from this `Scenario` exactly as it renders any synthetic scenario (no special-casing needed beyond accepting the `"video"` family) → `signal-processing`'s CA-CFAR → morphological opening/closing → connected-component labelling chain (`ROADMAP.md` Section 6.5, newly built, shared with the synthetic Track P path — not a separate implementation) → `Plot` → a minimal GNN+EKF tracker → `Track` → a minimal CV forecaster → `ForecastResult` → a minimal tiered-hysteresis risk engine (Advisory/Caution/Warning, the same pattern already proven in task T-5-00's image-plane heuristic, now consuming `ForecastResult` instead of a raw pixel-geometry estimate) → `HazardAssessment` / `Alert`.

The image-plane heuristic's `HazardAssessment`/`Alert` output (Section 1) is shown only when this radar-derived chain is unavailable for the current video; the UI makes clear which source produced the alert on screen.

**Rationale.** This is the owner's explicit decision on "how video connects to the radar side" and is the only way the demo satisfies the course's image-processing identity requirement using the project's own CFAR/morphology/CCL chain rather than a video-only shortcut.

**Scope kept minimal.** Single/few simultaneous targets; CA-CFAR only (no OS-CFAR); one tracker family (GNN+EKF, no IMM/JPDA/GM-PHD); one forecaster (CV, no GRU/IMM/Transformer); no calibration or conformal experiments on this path. These cuts are tracked in Section 6.

## 3. A new, separate visual object classifier

**Decision.** A new classifier is added, living in `signal-processing`'s existing `src/airews/video/` directory (e.g. `classifier.py`) — no ownership-table change, since `ROADMAP.md` Section 6.6 already anticipated "an optional torchvision CNN detector" at exactly this point in the chain. It is a transfer-learning CNN (torchvision, e.g. MobileNetV2 or ResNet18; **never Ultralytics**, per the existing hard rule) over the 4 classes `airplane`, `helicopter`, `drone`, `bird`, plus an internal background/"none" class used only to reject detections before they become `VideoDetection` objects — this is the second of two defenses against classifying a cloud as a target (the first is the existing detector's size/aspect/motion-coherence filtering).

This classifier is **strictly separate** from the KTH micro-Doppler classifier owned by `classifier-ml`:
- Different input (RGB video crops vs. micro-Doppler spectrograms), different class set (`VisualClass` vs. `ProjectClass`), different training data (Section 5), different owner (`signal-processing` vs. `classifier-ml`), different module (`src/airews/video/` vs. `src/airews/classify/`).
- `ADR-003` Section 4's rule "the KTH micro-Doppler classifier is never applied to video" is **unchanged** and still holds. `ROADMAP.md` Section 2.2's "micro-Doppler classification of video-sourced targets is out of scope" is also unchanged — that rule is specifically about micro-Doppler, not about visual classification, which this ADR introduces for the first time.
- `ADR-003` Section 4's "Class: video-sourced tracks are class-less... 'unknown' or the class the user selects" is **amended**: the visual classifier's output is now also a valid source of class, alongside "unknown" (classifier disabled or low confidence) and a user override.

**Contract change (`contracts/` v0.3.0).** `contracts/_base.py` gains `VisualClass = Literal["airplane", "helicopter", "drone", "bird"]`, distinct from `ProjectClass = Literal["drone", "bird"]` (unchanged). `contracts/video.py`'s `VideoDetection` (still `@final`, still non-subclassable per ADR-004 — this is a normal field addition to the class itself, not a subclass) gains `visual_class: VisualClass | None` and `visual_class_confidence: float | None`, required together, both optional (a `VideoDetection` with neither means "not yet classified" or "classifier disabled"; one the classifier rejects as background never becomes a `VideoDetection` at all). `CONTRACTS_VERSION` bumped `"0.2.1"` → `"0.3.0"`. Checked against `tests/unit/test_truth_firewall.py`'s `FORBIDDEN_FIELD_PARTS` allowlist mechanism: `visual_class`/`visual_class_confidence` contain none of `"truth"`, `"entity"`, `"label"`, `"true_"`, so no allowlist change was needed — confirmed by running `test_no_truth_fields` and the full truth-firewall suite, both green.

**Reverse if.** Never by convenience; only a new ADR, e.g. if the kill criterion in Section 6 (visual classifier underperforms badly) fires.

## 4. UI requirements (unchanged wording, now load-bearing)

Both panels (video, simulated radar) are shown live side by side. The exact UI label already specified in `ADR-003` Section 4 and `docs/knowledge/demo-web.md` is reused unchanged: **"trajectory from video, radar simulated"**. Every `[A]` assumption used by radar-conversion mode (target real-world size by visual class, field of view, pinhole model, visual-classifier confidence) is shown on screen, per `CLAUDE.md` rule 4. A stage switcher is shown for **both** chains' intermediate images: video (gray / foreground mask / Otsu binary / opened / closed / labelled — already built as `DetectionStages` under task T-5-00) and radar (raw / CFAR mask / opened / closed / labelled) — this is the direct implementation of the course's "image processing must be visible at every step" requirement.

## 5. Data for the visual classifier

**Decision.** Training data combines two already-identified sources, both to be handled by `data-curator` per the existing "only data-curator downloads data" rule (`CLAUDE.md` rule 8):
- **Halmstad drone dataset** (Svanström, Alonso-Fernández, Englund, *Data in Brief* 39, 107521, 2021; GitHub `DroneDetectionThesis/Drone-detection-dataset`; Zenodo DOI `10.5281/zenodo.5500576`): real video with frame-level `Airplane`/`Bird`/`Drone`/`Helicopter` labels, directly downloadable, licensed CC0-1.0 per the repository's own `LICENSE` file. **Open item for `data-curator`**: the Zenodo record page's own licence field reads the vaguer "Other (Open)" rather than an explicit CC0-1.0 tag — this discrepancy should be noted in the data card, and the actual subset size confirmed before downloading (a "2 TB" figure appears on the Zenodo page and should not be assumed accurate without checking; target the labelled subset first).
- This project's own `docs/data_cards/video_set.md` (20 licensed Pexels/Pixabay clips, already covering `passenger`/`small`/`drone`/`bird`/**`cloud`**) — the `cloud` class is the only distractor/background-rejection source and Halmstad does not provide one, so both sources are used together.

**Rationale.** Halmstad gives all four target classes from one coherently-collected real source with a permissive licence and no request/DUA step (fits the 5-day window); `video_set.md` supplies the cloud-rejection data this ADR's classifier needs and is already licence-verified by this project.

**Reverse if.** If `data-curator` finds Halmstad's actual download infeasible (size, availability) within the time box, fall back to the Kaggle "Flying Object Dataset" (`rameshrpatil/flying-object-dataset`) identified as a backup — but its licence tag must be verified directly on the Kaggle page (not from search snippets) before use, per the no-claim-without-evidence rule; this substitution does not need a new ADR, only a data-card note.

## 6. Scope cut for the 5-day sprint (owner-approved, 2026-12-01)

The video+radar fused demo above is never cut. Everything below is cut to make room for it, on top of whatever the 2026-11-30 amendment already cut and this ADR does not revive:

- Step 2 (micro-Doppler full 3-arm training, confusion surrogate) is not on the 5-day critical path. KTH stays in the project (data, and whatever classifier/spectrogram-panel work already exists keep being shown) but no new KTH experiments are required in this sprint.
- Step 6 (GM-PHD/MHT/JPDA, class-aware integration) — cut.
- Step 7 (conformal calibration E6, semi-real OpenSky E10, ablations E11, cross-family E12, red-team) — cut.
- Forecaster variety — CV only for the radar-derived chain, no GRU/IMM/Transformer.
- Full E1/SC7 statistical validation of the new radar image-processing chain (200 deterministic scenarios, empirical Pfa confidence intervals) is deferred past the live demo; the chain is qualitatively verified (runs, detects, tracks, alerts correctly on test clips) and the statistical validation is reported as an open item, not silently dropped.
- Everything the 2026-11-30 amendment cut that this ADR does not explicitly revive (H4/flocks, secondary validation sets, etc.) stays cut.

**Kill criteria specific to this ADR:**
- If ego-motion compensation cannot be made reliable in the time box: fall back to fixed-camera-only (restores the 2026-11-30 position), documented as a limitation, per `ADR-003` Section 6.
- If the visual classifier cannot beat a trivial baseline (e.g. always-"drone") on a held-out split of the combined dataset: ship the demo with classification disabled (`VideoDetection.visual_class = None` throughout) and user-selected class only, which is still a valid state under this ADR's contract change — the radar-conversion chain still runs, just without an automatic size assumption (fall back to a single default target-size assumption, shown as [A] in the UI).
- If radar-conversion mode cannot be made to run fast enough for a "live" feel: keep it as a per-frame-batch (not strictly real-time) panel, clearly labelled, rather than cutting it.
