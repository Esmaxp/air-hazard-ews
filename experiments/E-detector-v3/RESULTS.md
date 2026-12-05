# E-detector-v3 results (2026-12-05)

Pre-registration: `PREREGISTRATION.md`. Evidence: `final_val.json`, `final_test.json`,
`clip_behaviour.json` (v3) with `../E-detector-v2/clip_behaviour.json` (v1, v2, same clips and stride).
One seed (20261203); checkpoint `models/detector_v3.pth` (local, untracked); threshold **0.7** chosen on
the Halmstad-val + AOD-4-val union and frozen. Change against v2: input `min_size` 640 -> 960
(`max_size` 800 -> 1200) and AOD-4 train stride 3 -> 2 (6,188 images). Validation images identical to v2's.

## Validation, by source (macro-F1 at the chosen threshold, bootstrap CI over videos/groups)
| set | v3 | v2 | v1 |
|---|---|---|---|
| Halmstad val | **0.791** [0.692, 0.896] | 0.785 | 0.752 |
| AOD-4 val | **0.749** [0.522, 0.804] | 0.542 | not scored |
| AOD-4 val drone recall | **0.67** | 0.16 | - |

The drone-recall jump is the pre-registered hypothesis confirmed: AOD-4 drones are small in a 1024 px
image and were being lost when the input was shrunk to 640.

## Test, scored once (`final_test.json`, rule 11)
| set | v3 | v2 | v1 |
|---|---|---|---|
| Halmstad test (clean estimate) | 0.792 [0.719, 0.854] | 0.800 | **0.825** [0.745, 0.888] |
| AOD-4 test, stride 3 (UPPER bound, capture-session leakage) | **0.668** [0.500, 0.734] | 0.643 | 0.102 |

Inference: 0.056 s/frame at 960 px against v1's 0.028 at 640 px (GTX 1650) - about 18 fps, enough for the demo.

## Behaviour on the 42 unlabelled clips (stride 6, whole-frame zone, no labels so no accuracy claim)
Checked by eye on rendered boxes (frames in the session scratchpad, not committed):
- `istockphoto-868405368`: two white DJI-Phantom-style quadcopters. **v3 names them `drone` (0.73-0.83),
  110 detections, 10 ALARM**; v1 called them `airplane`/`helicopter` and raised nothing.
- `4078248` (night quadcopter): v3 `drone` on 45 of 45 frames, 1 ALARM (v2 the same, v1 `airplane`).
- `4457089` (flock), `istockphoto-654437134` (gulls), `85715` (stork): v3 says `bird` and the boxes are on
  real birds; **v1 called the same footage `airplane`/`helicopter`**. This is the H3 nuisance direction
  and v3 is the first version to get it right off Halmstad.
- **Not fixed: `4446375`, the clip the owner reported.** v3 puts the box on the quadcopter but still
  names it `airplane` 17 / `helicopter` 8. Close-range overcast-sky quadcopters remain a domain gap; no
  labelled data of that kind exists in Halmstad or AOD-4.
- ALARM totals over all 42 clips: v1 0, v2 3, v3 12. Every v3 alarm inspected was on a real drone, so
  the rise is recall, not nuisance - but the clips are unlabelled, so that is an eye check, not a rate.

## Decision
- (a) Halmstad test not lower than v1's 0.825 by more than ~0.07: **met** (-0.033).
- (b) Not worse than v2 on validation by source: **met** (+0.006 Halmstad, +0.207 AOD-4); clip table
  better by eye: **met except the owner's `4446375` clip**, which is unchanged in class.
- **`runtime.DEFAULT_WEIGHTS` switched to `models/detector_v3.pth`.** Rationale: the demo runs on
  arbitrary footage, where v1 is measurably bad (AOD-4 test 0.102; it calls flocks of birds `airplane`),
  and the only cost is 0.033 of Halmstad test macro-F1. **The owner may overrule**: one line in
  `src/airews/detect/runtime.py`; `detector_v1.pth` and `detector_v2.pth` stay in place.

## Limits
One seed; AOD-4 leakage means its numbers are upper bounds; the clip table has no labels; no empty-sky
footage, so false alarms per minute are still measured only on the single 59 s cloud clip (v1 numbers);
the reported close-range quadcopter failure is **not** fixed.
