# E-detector-v2 results (2026-12-04)

Pre-registration: `PREREGISTRATION.md`. Evidence: `final_val.json`, `final_test.json`, `clip_behaviour.json`.
Single seed (20261203), checkpoint `models/detector_v2.pth` (local, untracked), threshold 0.6 chosen on the
Halmstad-val + AOD-4-val union and frozen.

## Validation (macro-F1 at 0.6, CI over videos/groups)
| set | v2 | v1 |
|---|---|---|
| Halmstad val | 0.785 [0.684, 0.881] | 0.752 |
| AOD-4 val | 0.542 [0.412, 0.594] (drone recall 0.16) | not scored |

## Test, scored once (`final_test.json`)
| set | v2 | v1 |
|---|---|---|
| Halmstad test (clean) | 0.800 [0.716, 0.863] | 0.825 [0.745, 0.888] |
| AOD-4 test, stride 3 (upper bound: capture-session leakage) | 0.643 [0.461, 0.686] | 0.102 (v1 never saw AOD-4) |

## Decision rule
- (a) Halmstad test not lower than 0.825 by more than ~0.07: **met** (-0.025).
- (b) Better on the extra-clip behaviour table, judged by the owner by eye: **not shown.** The 42 clips
  are unlabelled (stride 6, whole-frame zone, `clip_behaviour.json`). On the white-quadcopter clip
  `4446375-uhd_3840_2160_25fps.mp4` v2 still says airplane (21) / helicopter (2) instead of drone. Only
  `4078248-hd_1920_1080_30fps (1).mp4` flips to drone (45 of 45 frames, 1 ALARM). v2 says "bird" far more often
  than v1 on many clips (e.g. 228691, 85715, 9239761, istockphoto-654437134); without labels that is neither
  right nor wrong. v1 raised no ALARM on any clip, v2 raised 3 (2 of them on `istockphoto-868405368`).
- Result: **`DEFAULT_WEIGHTS` is NOT switched; v1 stays the demo default.** Owner may overrule after looking.

## Limits
One seed; AOD-4 leakage; AOD-4 drone recall is low on validation (small drones in 1024 px images, min_size 640);
no labels for the clip table; no empty-sky footage, so false alarms per minute remain unmeasured.
