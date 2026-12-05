# E-detector-v4 pre-registration

**Written 2026-12-05, before a single box has been drawn.** No v4 number exists, and no owner
clip has been labelled yet. This file is written now precisely because that is when a
pre-registration is worth anything.

## Why

The owner reported, twice, that the detector confuses drones. Two independent measurements say
what kind of problem that is.

1. **31 operator marks over 14 clips** (the camera tab's calibration panel): 16 wrong-class
   marks, and joining them to their events gives **14 of 18 named marks a drone under another
   name** — bird 5, airplane 4, helicopter 3, no class 2. Spread across all three wrong labels,
   not concentrated in one, at a **median detector confidence of 0.86**. Detection itself is
   close to fine: on the quarantined clips every raised alarm was judged a real object
   (precision 1.000) while the class was right in **1 of 14**. Full table:
   `docs/reports/detector-drone-confusion.md`.
2. **The full per-class softmax**, read on `vecteezy_drone-flying-over-green-fields_63231588.mp4`
   (role `dev`, so legal to tune on):

   | t | airplane | drone | bird | helicopter |
   |---|---:|---:|---:|---:|
   | 0.3 s | 0.883 | 0.134 | 0.038 | 0.007 |
   | 0.5 s | 0.945 | 0.135 | 0.046 | 0.005 |
   | 0.8 s | 0.797 | 0.262 | 0.022 | 0.009 |

   `drone` is consistently **second** but 3–7× behind. The model is **confidently wrong, not
   uncertain**, so no threshold move, abstention margin or re-ranking rule can recover it.
   Only training data can.

This is the `4446375` close-range-quadcopter gap already recorded in CLAUDE.md, now confirmed on
the owner's own footage. **12 of the 16 wrong-class marks are on `test` clips** and stay
quarantined, so the direction is certain and the weight is not.

E-detector-v3 is the current default (Halmstad val 0.791, AOD-4 val 0.749, one frozen test run
Halmstad 0.792 [0.719, 0.854] and AOD-4 0.668). v3 did **not** fix `4446375`.

## Question

Does adding the owner's hand-labelled clips to v3's training set reduce drone misnaming on
held-out footage, and what does it cost on the clean Halmstad test set?

## Change, and only this change

`--owner` added to v3's exact invocation. Everything else identical: Faster R-CNN
MobileNetV3-FPN, `--min-size 960 --max-size 1200`, `--aod4-stride 2`, `--aod4-val-stride 3`,
6 epochs, batch 4, lr 0.005, seed 20261203. Checkpoint `models/detector_v4.pth`; v1, v2 and v3
stay, and rollback remains one line in `detect/runtime.py`.

## The data, and its split, fixed before labelling starts

- Labels are drawn in the Etiketleme tab and stored by `airews.data.owner_labels`
  (`data/labels/owner/`, one append-only JSONL per clip). The training cache is **derived** from
  them by `airews.detect.data_owner`.
- Split is **by clip** (CLAUDE.md rule 6), never by frame.
- **A clip whose video-set role is `test` can never train.** It may be labelled; those labels go
  to the `heldout` bucket and are evidence only.
- **Detector-val clips, named here before any label exists** so the choice cannot be made after
  seeing a number: `4457089-hd_1920_1080_30fps.mp4` (bird) and
  `8723067-uhd_3840_2160_25fps.mp4` (small target). Everything else labelled and trainable goes
  to detector-train.
- The duplicate audit (`build_owner_cache`, 8×8 dHash ≤ 14/64 against every video-set `test`
  clip) **must pass**. If it does not, the offending clips are dropped; accepting a finding
  requires stating the leak in RESULTS.md, and the finding is stored in the index either way.

### The three mixed clips are a separate, droppable arm

`kar_s_k1/k2/k4.mp4` are almost certainly **AI-generated** (identical 1024×576 / 30.00 fps /
155-frame envelopes; k1's helicopter has an impossible tail boom — see
`docs/data_cards/video_set.md` addition 2026-12-05). They are also the only footage in the
project with two detector classes in one frame. They are therefore included, **and reported
separately** via `trainer._sources`, so that "the model learned a renderer" stays a visible,
testable possibility rather than an unmeasurable one.

## Evidence, in this order

1. **Validation by source**, against v3's own validation numbers: Halmstad val 0.791, AOD-4 val
   0.749 (drone recall 0.67), and the new `owner` source reported apart.
2. **One frozen test run.** Halmstad test and AOD-4 test (stride 3). `detect/test_eval_v2.py`
   already refuses a second run on a split. AOD-4 test stays an upper bound (capture-session
   leakage).
3. **The video-set `test` clips, hand-labelled, scored exactly once.** This is the only honest
   held-out evidence that drone misnaming improved, because every clip that trains stops being
   a validation clip — including `4446375`, the clip this effort is named after.
4. The 42-clip behaviour table, v3 against v4. **Unlabelled: it reports behaviour, never
   accuracy.**

## Decision rule, fixed now

v4 becomes the demo default only if **all** of:

- **(a) Price cap.** Halmstad test macro-F1 is not lower than v3's 0.792 by more than **0.05**.
  (v3's own cap was ~0.07 against v1; a tighter cap is used here because v4's addition is a few
  hundred frames, not a second dataset.)
- **(b) No validation regression.** Neither Halmstad val nor AOD-4 val is worse than v3's.
- **(c) The thing it was built for.** Drone recall on the hand-labelled video-set `test` clips
  is **higher** than v3's on the same frames, measured once.

If (c) fails while (a) and (b) hold, v4 is a **reported negative result** and v3 stays the
default — a successful, documented outcome under CLAUDE.md's kill-criteria clause, not a
failure to hide. If the owner-only arm is the sole source of gain and it does not transfer to
Halmstad or AOD-4, the report must say that the gain may be renderer-specific.

## Predictions, recorded so they can be wrong

1. Halmstad test will move by less than 0.02 in either direction: a few hundred added frames
   against Halmstad's thousands.
2. Drone recall on the owner's clips will rise substantially (> 0.2), because the model is
   currently confidently wrong on exactly those frames.
3. **Helicopter precision will fall.** k1, k2 and k4 all contain helicopters, and the only
   frames teaching "this is a drone, not a helicopter" also teach a new helicopter appearance.
4. The AOD-4 numbers will barely move.
5. `4446375` will improve only if it is itself labelled and trained on — in which case **that
   is not evidence**, and the clip must be reported as seen in training.

## Not run, and not claimed

- One seed (ROADMAP 10.2 wants ≥ 5). Disclosed, as v3's was.
- No empty-sky benign footage, so false alarms/min stays a lower bound.
- SC8 hand labels: the `heldout` bucket is a start, not the full SC8 set.
- No publication rights. The owner clips are not cleared and three have unknown provenance; the
  model card must carry **"local course submission, not cleared for publication"**, and
  `models/` stays git-ignored and untracked.

## Status

**Not run.** No labels exist yet. Nothing in this file may be cited as a result.
