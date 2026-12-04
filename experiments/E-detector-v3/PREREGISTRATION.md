# E-detector-v3 pre-registration (written 2026-12-04, before any v3 number exists)

**Why.** v2 (E-detector-v2) kept Halmstad (test 0.800 vs v1 0.825) but did not fix the close-range white
quadcopter clip (`4446375`: still airplane 21 / helicopter 2) and AOD-4 validation drone recall is only
0.16 (macro-F1 0.542). Hypothesis: AOD-4 drones are small in a 1024 px image and are lost when the
image is shrunk to `min_size` 640; a larger input and more AOD-4 images help them. No labelled
close-range quadcopter data exists, so this experiment cannot target that clip directly.

**Change (only this, relative to v2).** `--min-size 960 --max-size 1200` (was 640/800) and
`--aod4-stride 2` for TRAIN (6,188 images, was 4,233 at stride 3). Everything else identical:
Faster R-CNN MobileNetV3-FPN, 6 epochs, batch 4, lr 0.005, seed 20261203, same guards.
Validation stays AOD-4 stride 3 (`--aod4-val-stride 3`) so the validation sets are the same images as
v2's and the numbers compare directly. Halmstad part unchanged (it is upsampled by the larger input).

**Selection (validation only).** Epoch and threshold chosen on the union of Halmstad val and AOD-4 val,
swept 0.1..0.9, then frozen. Checkpoint `models/detector_v3.pth`; v1 and v2 stay.

**Cost measured before starting** (`s/step` on the GTX 1650, batch 4): 0.63 at 640, 1.03 at 960. About
4,100 steps per epoch, so ~70 min training plus validation per epoch: ~8 h for 6 epochs.

**Evidence, in this order.** (1) validation by source against v2 (Halmstad 0.785, AOD-4 0.542, AOD-4 drone
recall 0.16); (2) ONE frozen test run, Halmstad test and AOD-4 test stride 3 (AOD-4 is an upper bound,
capture-session leakage); (3) behaviour table on the same 42 unlabelled clips (stride 6), v1 / v2 / v3.

**Decision rule.** v3 becomes the demo default only if (a) Halmstad test macro-F1 is not lower than
0.825 by more than ~0.07, AND (b) it beats v2 on validation (Halmstad val macro-F1 and AOD-4 val macro-F1,
neither worse) AND the owner judges the clip table better by eye, in particular the white-quadcopter
clip. The choice between v1, v2 and v3 uses validation and the clip table; the test numbers are reported
and used only as the (a) floor guard, so that three models are not ranked on one test set.
Otherwise v3 is a reported negative result and v1 stays the default.

**Limits.** One seed; AOD-4 leakage; no labels for the clip table; no empty-sky footage; the change may
not touch the white-quadcopter failure at all, because that is a domain gap (close range, below view)
that more AOD-4 images do not necessarily cover.
