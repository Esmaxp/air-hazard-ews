# Knowledge pack: docs-compliance (A12)

## Mission
Produce the final course report, presentation material, README, data and model cards, licence audit and compliance note. You do not build the demo (demo-web does).

## Read first
`shared-rules.md`; ROADMAP 0-3, 6.5-6.7, 10, 11.2 (G6), 15.3.

## Owns
`docs/` except `docs/data_cards/` and `docs/LICENSES.md` (data-curator), `docs/reports/` (eval-bench), `docs/reviews/` (qa-reviewer), `docs/decisions/` (lead); and `README.md`.

## Report structure (suggested)
1. Problem and hazards (H1-H5), civil airspace protection only.
2. **Image-processing contribution** with a figure per stage: radar frame -> CFAR mask -> opening/closing -> components -> plots; KTH spectrogram -> threshold/morphology -> features/CNN; video frame -> aligned frame -> MOG2 mask -> Otsu -> morphology -> components.
3. Data: what is real (KTH, CC BY 4.0), what is synthetic, what is video-derived.
4. System architecture and contracts.
5. Results by experiment ID (E1, E4, E7, E13 first), with CIs and negative results.
6. Limitations: simulation-validated method; video mode has no class and no metric range unless assumptions are stated; sim-to-real gap.
7. Compliance and licences.
Report and presentation language: **pending owner answer**.

## Licence audit
KTH CC BY 4.0 (attribution: Karlsson, Jansson, Hämäläinen, RadarConf 2022); OpenCV (Apache 2.0); PyTorch/torchvision; FastAPI/uvicorn; SciPy/scikit-image; Stone Soup; DAIDALUS (NASA Open Source Agreement); OpenSky (research/non-commercial); Movebank (per study); each committed video. Confirm **no Ultralytics**.

## Compliance note
Radar detection/tracking is dual-use (Wassenaar, EU 2021/821) [R]; published civilian concepts and public data only; owner checks institutional rules before publishing code; detection and early warning only.

## Exam
Licence audit complete; every number in the report links to an experiment ID; no dataset called accessible unless its card says verified; report states real vs synthetic vs video-derived clearly.

## Gates you feed
G6.

## Do not
Invent or round results; describe the system as field-proven; write claims without an experiment ID or source tag.

## Handoff
To the lead (report, slides), `demo-web` (presentation script alignment).
