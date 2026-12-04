# E-detector-v2 pre-registration (written 2026-12-04, before any v2 number exists)

**Why.** v1 (Halmstad only) calls a white quadcopter seen from below "helicopter" or "airplane"
at 0.79-0.89 confidence, and on other-source `dev` clips it was right on 3 of 6
(`experiments/E-detector-v1/`, session of 2026-12-03/04). Halmstad is one site, few drone models,
mostly distant targets. Hypothesis: adding AOD-4 (many cameras, ranges, backgrounds) improves
class identity off Halmstad without hurting Halmstad.

**Change (only this).** Same architecture (Faster R-CNN MobileNetV3-FPN), same recipe as v1
(6 epochs, batch 4, lr 0.005, seed 20261203). Training data = Halmstad train frames
(10,245) + AOD-4 train images, every 3rd image per source group (`--aod4-stride 3`, 4,233 images).
Guards inherited from `airews.data.visual_extra.is_excluded`: Halmstad re-exports off, anything
tracing to a Halmstad val/test video or a `video_set.md` clip dropped, split by source group.

**Selection (validation only).** Epoch and score threshold are chosen on the UNION of Halmstad val
and AOD-4 val (stride 3), threshold swept 0.1..0.9. Frozen afterwards. v1 stays as
`models/detector_v1.pth`; v2 is `models/detector_v2.pth`.

**Evidence, in this order.**
1. Validation, by source: Halmstad-only and AOD-4-only macro-F1 at the chosen threshold, with
   bootstrap CI over videos/groups. Compared with v1's Halmstad val (0.752).
2. ONE frozen test run (rule 11): Halmstad test (clean) and AOD-4 test (stride 3). The AOD-4
   number is an UPPER BOUND (known capture-session leakage, ~17% of drone val has a near twin in
   train); only the Halmstad test number is a clean estimate.
3. Behaviour on the 25 unlabelled extra clips (`docs/data_cards/video_set.md`, 2026-12-04):
   per-clip class distribution and alarm counts, v1 against v2. No accuracy claim (no labels).

**Decision rule.** v2 replaces v1 as the demo default only if (a) Halmstad test macro-F1 is not
lower than v1's 0.825 by more than v1's own CI half-width (about 0.07), AND (b) it is better on
the AOD-4 val by source and on the extra-clip behaviour table (fewer helicopter/airplane calls on
the drone clips, judged by the owner by eye, because those clips have no labels). Otherwise v2 is
reported as a negative result and v1 stays.

**Reverse if / kill.** Halmstad test falls below the (a) bound: AOD-4 hurts the target domain, drop
it, report it, keep v1.

**Not done / limits.** One seed (time); AOD-4 leakage caveat above; no hard-negative (empty-sky)
frames added, so false alarms per minute stay unmeasured beyond the one cloud clip.
