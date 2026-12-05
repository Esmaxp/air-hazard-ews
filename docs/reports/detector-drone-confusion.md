# The detector names drones wrongly: two independent measurements

**2026-12-05.** Written before any retrain, so that the retrain can be judged against a
statement that existed before it. Sources: the camera tab's operator marks
(`data/snapshots/*/marks.jsonl` + `events.jsonl`, exported by
`experiments/E-marks/marks_to_labels.py`) and a direct read of the classifier's softmax.

Model under test: **E-detector-v3** (`models/detector_v3.pth`), the demo default since
2026-12-05 (Halmstad val 0.791, AOD-4 val 0.749, one frozen test run Halmstad 0.792
[0.719, 0.854] / AOD-4 0.668).

## 1. What the operator marked

31 marks over 14 clips, after superseded re-marks are reduced (40 raw lines on disk; every line
is kept).

| verdict | n |
|---|---:|
| wrong_class (right object, wrong name) | 16 |
| missed (a target the alarm never raised) | 9 |
| correct | 4 |
| false_alarm (nothing was there) | 2 |

Split by whether the clip may be tuned on, which is enforced by `airews.eval.video_roles` and
not by care:

| bucket | marks | clips | detection precision | class precision |
|---|---:|---:|---:|---:|
| usable (`dev` / `val`) | 11 | 6 | 0.750 | 0.500 |
| seen_in_training | 0 | 0 | – | – |
| quarantined (`test` / unrecorded) | 20 | 8 | 1.000 | **0.071** |

**Two numbers carry the finding.** Detection is close to fine — on the quarantined clips the
operator judged every raised alarm to be a real object (precision 1.000). **Naming is not**: on
those same clips the class was right in **1 of 14** judged alarms.

`false_alerts_per_hour` is `null` in every bucket, by design and asserted by a test: an alarm
that never came cannot be marked, so the 9 `missed` marks are a **lower bound** on misses and
can never be a recall denominator.

## 2. What it called them

Joining each mark to its event (`event_id`), for the marks that named a true class:

| the detector said | it really was | n |
|---|---|---:|
| bird | **drone** | 5 |
| airplane | **drone** | 4 |
| helicopter | **drone** | 3 |
| (no class) | **drone** | 2 |
| airplane | helicopter | 1 |
| bird | helicopter | 1 |
| airplane | cloud | 1 |
| airplane | nothing | 1 |

**14 of 18 are a drone given another name**, spread across all three wrong labels rather than
concentrated in one — so this is not a single confusable pair. The median detector confidence on
these 18 wrong calls is **0.86** (min 0.32, max 0.90).

## 3. The softmax says it is confidence, not doubt

Read directly on `vecteezy_drone-flying-over-green-fields_63231588.mp4` (role `dev`, so legal to
tune on; no threshold was changed from it):

| t | airplane | **drone** | bird | helicopter |
|---|---:|---:|---:|---:|
| 0.3 s | 0.883 | 0.134 | 0.038 | 0.007 |
| 0.5 s | 0.945 | 0.135 | 0.046 | 0.005 |
| 0.8 s | 0.797 | 0.262 | 0.022 | 0.009 |

`drone` is consistently **second** but 3–7× behind.

## 4. What follows, and what does not

**Does not follow:** that a threshold, an abstention margin or a re-ranking rule can fix this.
All three act on the ordering or the confidence of a distribution that is already confidently
wrong; none of them can promote a class sitting 3–7× behind. The ambiguity path built on
2026-12-03 (`ClassifierConfig.min_class_margin`) is the right mechanism for a *doubtful* call and
would have withheld no name here — the same result the cloud-clutter measurement gave
(39 surviving crops, median top-1 margin 0.43, **0.0%** under 0.10).

**Does follow:** this is a training-data gap. It is the `4446375` close-range-quadcopter gap
already recorded in CLAUDE.md, now confirmed independently on the owner's own footage, and it is
why `E-detector-v4` is a retrain rather than a tuning pass.

**The weight is uncertain, the direction is not.** 12 of the 16 wrong-class marks are on `test`
clips and stay quarantined; only 3 wrong-class marks sit in the usable bucket. Nothing here
chooses a threshold or a parameter — the marks are labels, and the path from them to a frozen
value runs through a new pre-registered experiment, as `experiments/E-marks/marks_to_labels.py`
enforces by refusing to emit one.

## 5. Caveats that travel with these numbers

- The marks are one operator's judgement, by eye, from event thumbnails. No second rater, so no
  agreement measure.
- 14 clips, 31 marks: small. No confidence interval is offered because the sampling is
  opportunistic, not designed.
- `wrong_class` was added mid-collection (2026-12-05); earlier marks stored as `false_alarm`
  **with** a true class are re-read as `wrong_class` by `effective_verdict`. The export reports
  both counts (`verdicts` and `verdicts_as_stored`) so nothing is silently rewritten: 9 marks
  differ between the two.
- Clip roles came from `docs/data_cards/video_set.md` and `visual_split_v1.json`, resolved to the
  **strictest** claim where they disagree. One disagreement is recorded (card rows 17–18 say
  `dev`, the manifest says `train`).
