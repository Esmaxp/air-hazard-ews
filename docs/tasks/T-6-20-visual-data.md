# T-6-20: find and verify extra training data for the visual classifier

| Field | Value |
|---|---|
| TASK-ID | T-6-20 |
| Agent | data-curator |
| Date | 2026-12-01 |

## Objective

The visual (RGB) classifier (ADR-005 §3, `models/visual_classifier.pth`) is trained only on the Halmstad
drone dataset. That is one camera, mostly small and distant targets. It fails on footage that does not look
like Halmstad. Measured on dev clip 13 (`4457089`, a bird flock): the detector boxes real birds, but the
classifier calls most of them "helicopter"; only about 7% become "bird". The owner wants the classifier to
generalise to an unseen instructor video, so it needs diverse training data.

Find, verify and document openly licensed, labelled image or video datasets that contain **airplanes,
helicopters, drones and birds seen against the sky**, with bounding boxes or object-centred crops, so that
crops can be cut the same way as Halmstad.

## Inputs

- `docs/knowledge/data-curator.md`, `docs/LESSONS.md`, `docs/data_cards/halmstad_drone.md`,
  `docs/data_cards/video_set.md`, `docs/LICENSES.md`.
- Crop geometry used in training: `src/airews/data/halmstad.py::square_crop_window` (square, side
  max(32, 1.5 × box)).

## Outputs

1. A shortlist (3-6 candidates) in `docs/data_cards/visual_extra_candidates.md`. For each candidate record:
   - name, URL, version;
   - licence (exact wording and where it was read);
   - classes and approximate per-class counts;
   - annotation type, size on disk;
   - access status: verified | request-required | unavailable | deferred;
   - whether the scenes are sky / air-to-air / ground-to-air;
   - a recommendation.

   Candidates to check include (do not assume any of them is suitable or open):
   - Open Images V7 subsets (Bird, Airplane, Helicopter; check for any drone/UAV class);
   - Amazon Airborne Object Tracking (AOT);
   - drone-vs-bird datasets (check access terms);
   - any other dataset you find.
2. For the **best one or two verified, openly licensed** candidates:
   - download a subset of at most ~5 GB into `data/visual_extra/<name>/` (gitignored);
   - record URL, date, version, licence and checksum in a new data card;
   - add a row to `docs/LICENSES.md`;
   - write a loader `src/airews/data/visual_extra.py` that yields the same `VisualSample` crops as
     `src/airews/data/visual_dataset.py`, with the same crop geometry, the labels mapped to
     airplane / helicopter / drone / bird, and a source-level split (train / val / test by source image or
     video group, never by crop), with an assert that there is no overlap.
3. Unit tests for the loader (they skip if the data is absent). A handoff note `docs/handoffs/T-6-20.md`.

## Constraints

- Only openly licensed data that allows research and course use, with the licence recorded.
- No Ultralytics.
- Do not claim a dataset is accessible unless the download or access was actually tested.
- Keep downloads small: a subset, not full multi-TB sets.
- Never touch the video_set **test** clips (15, 16, 19, 20 and the other rows marked test in
  `video_set.md`).
- Self-described synthetic sets are smoke tests only, never training or validation (CLAUDE.md).

## Acceptance

- Shortlist written, with tested access status for every candidate.
- At least one candidate verified, downloaded (subset) and loadable, with per-class crop counts reported.
  If none is suitable, say so clearly; that is an acceptable outcome.
- `python -m pytest tests -q` is green.

## Do not

- Retrain the classifier. That is a later task.
- Edit `src/airews/video/` or `src/airews/classify/`.
- Commit any data or model files.
