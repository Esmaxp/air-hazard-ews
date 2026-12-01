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

   Candidates, in the lead's priority order (2026-12-01 web search; **licences were read only in
   search-result snippets, none verified on the page — verifying them is your job**, CLAUDE.md rule 8):

   1. **AOD-4** — Mendeley Data DOI 10.17632/cd5z895tr2.1 (v1, 2024-06-11), 22,516 images / 31,600 boxes,
      exactly our four classes (airplane, helicopter, drone, bird). Companion Data in Brief paper is
      CC BY 4.0; the Mendeley record's own licence field was blank in the snippet. **Caution:** the paper
      says it was compiled from YouTube-8M, Anti-UAV and a Roboflow dataset, so the upstream rights of the
      images may be unclear — record that explicitly, the way `halmstad_drone.md` records its YouTube
      caveat.
   2. **MBAOD** — Mendeley Data DOI 10.17632/zfc8hndczp.1, C-MBAOD 35,106 clean images, six classes
      (airplane, bird, helicopter, kite, parachute, UAV). Use only the **clean** version and only the four
      classes we map; the WA-MBAOD variant adds synthetic adverse-weather images, which are a smoke test
      only (CLAUDE.md), never training data.
   3. **Amazon Airborne Object Tracking** — https://registry.opendata.aws/airborne-object-tracking/,
      listed CDLA-Permissive-1.0 (the cleanest licence of the three). Full training set ~13 TB, so only a
      small subset is in scope; check whether its classes and its very small, air-to-air targets are
      useful for us at all before downloading anything.
   4. Lower priority, only if the above fail: Open Images V7 (annotations CC BY 4.0, images CC BY 2.0 with
      per-image verification), Roboflow Universe sets (user uploads, upstream rights unclear),
      Drone-vs-Bird challenge data (no licence or official download page found).
   The goal is a training set that is **diverse**, not merely larger: several cameras, ranges, lighting
   conditions and sky backgrounds, and in particular dark bird silhouettes against bright sky, which
   Halmstad does not contain. Report per-class counts so the lead can judge the class balance before
   retraining (Halmstad training counts today: airplane 1,247, bird 1,309, drone 2,608, helicopter 1,353,
   background 6,287).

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
