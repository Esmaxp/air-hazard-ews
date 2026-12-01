# T-6-21: retrain the visual classifier on the enlarged dataset, with a stronger recipe

| Field | Value |
|---|---|
| TASK-ID | T-6-21 |
| Agent | classifier-ml |
| Date | 2026-12-01 |
| Depends on | T-6-20 (extra labelled data + loader). Do not start before its handoff note exists. |

## Objective

The current visual classifier (`models/visual_classifier.pth`, E-visual-v1, val macro-F1 0.777) was trained
only on Halmstad crops. It does not transfer: on dev bird clip 13 (`4457089`) the detector boxes real birds
but the classifier calls most of them "helicopter"; only ~7% get "bird". Two causes are suspected and both
are addressed here: **too little variety in the training data** (T-6-20 supplies more) and **a training
recipe too weak for the domain gap** (this task).

Produce a new model that generalises to video the training set has never seen, and report honestly whether
it does.

## Inputs

- `docs/knowledge/classifier-ml.md`, `docs/LESSONS.md`, `docs/handoffs/T-5-04.md` (the current model),
  `docs/handoffs/T-6-20.md` (the new data), ADR-005 §3 and §6 (kill criterion), ADR-007 §4-5.
- `src/airews/classify/visual_trainer.py` (current recipe), `src/airews/data/visual_dataset.py`,
  `src/airews/data/visual_extra.py` (from T-6-20), `models/visual_classifier.metrics.json` (baseline).

## What to change in the recipe

Each item below is a hypothesis, not an instruction to keep: measure it, keep what helps on **validation**,
and report what did not help. Never tune on a test split.

1. **Combine the data sources.** Halmstad + whatever T-6-20 verified, each split at source-group level,
   with a no-overlap assert across sources. Report per-class, per-source counts.
2. **Augmentation aimed at the actual domain gap** (different optics, resolutions, silhouettes against
   bright sky). The current pipeline only does flip, +-15 deg rotation and mild colour jitter. Candidates:
   `RandomResizedCrop` with a real scale range, Gaussian blur, stronger colour jitter, `RandomGrayscale`,
   slight perspective, random erasing. A dark-silhouette-on-bright-sky augmentation is the most directly
   relevant to the observed bird failure.
3. **Class balance.** Background is ~50% of crops. Inverse-frequency weights are already there; compare
   against a balanced sampler.
4. **Input size.** Currently 96 px. Try larger, and report the CPU latency cost (the demo budget is
   ~13 ms/crop today; the whole front end runs at ~0.3 s/frame, see ADR-007 §5).
5. **Backbone.** mobilenet_v2 vs resnet18, chosen on validation macro-F1 against CPU latency.

## Outputs

1. `models/visual_classifier.pth` + `.metrics.json` (new experiment ID, config hash, git commit, seed).
   Keep the old weights as `models/visual_classifier_v1.pth` so the demo can be rolled back.
2. A report `docs/reports/visual-classifier-v2.md` with:
   - validation metrics per class (precision/recall/F1) and the confusion matrix, old model vs new;
   - which recipe changes helped and which did not (an ablation table, even a small one);
   - the trivial baseline and the handcrafted-feature baseline for comparison (ADR-005 §6 kill criterion);
   - CPU latency per crop;
   - **a video sanity check on dev clips only** (`4457089` bird, `4446375` drone, `9623271` passenger):
     the class distribution of the front end's detections, old model vs new. This is a qualitative check,
     not an accuracy claim: those clips have no hand labels (SC8 is still open).
3. A handoff note `docs/handoffs/T-6-21.md`.

## Constraints

- **Never train or validate on the video_set test clips** (rows marked test in `docs/data_cards/video_set.md`),
  and never on an instructor-supplied video. The whole point is an honest test on unseen footage.
- Splits by source group (recording / video / image group), never by crop. Assert no overlap.
- Pass a `numpy.random.Generator` / explicit torch seed; log seed, config hash and git commit.
- At least 3 seeds for the final configuration if the time budget allows; otherwise say how many were run.
- No Ultralytics. CPU-only is fine; say how long training took.
- The inference wrapper `src/airews/video/classifier.py` is owned by `signal-processing`: if the new model
  needs a different `input_size_px` or class order, say so in the handoff; do not edit that file.
- Do not commit weights or data.

## Acceptance

- New model beats the trivial baseline and the handcrafted baseline on validation (ADR-005 §6), or the
  negative result is reported and the old model is kept.
- Bird recall on validation is reported next to the old model's 0.705, and the dev-clip video check shows
  the bird-class share, old vs new.
- `python -m pytest tests -q` is green.
- Every number in the report carries its experiment ID and config hash.

## Do not

- Do not touch the test splits, in any dataset.
- Do not change `src/airews/video/` or `src/airews/stream/`.
- Do not report a number you did not measure, and do not round in your favour.
