# ADR-009: Appearance-confirmation gate for video tracks - built, measured, default OFF

| | |
|---|---|
| Status | Proposed (owner decision 2026-12-03: ship the gate **default OFF**) |
| Date | 2026-12-03 |
| Amends | ADR-007 (appearance detector), ADR-008 Section 2.1 (the gate would be an explicit exception) |
| Evidence | `experiments/E-appearance-gate-v1.json` (config hash 9c3e830db9c6...), `src/airews/eval/appearance_recall_check.py` |

## 1. Problem
On a real airliner clip the motion chain emitted ~25 cloud blobs per frame and none on the aircraft;
the visual classifier let 8.2% of cloud crops through with a name (median confidence 0.62). The COCO
detector boxed the airliner in 16/16 frames and no cloud. A "hard" fix was requested: a motion track
never confirms until the appearance detector matches it.

## 2. What was built
`VideoFrontEndConfig.require_appearance_confirmation` -> `TrackerConfig.require_appearance_confirmation`:
confirmation then needs `hits >= min_hits_to_confirm` AND an appearance match; displacement alone no
longer confirms. Tracks gate the UI, alerts and radar scene. It switches itself off when the appearance
detector is unavailable. The UI states the gate's real state (`confirmation_gate`). The classical stage
images stay visible. No numeric parameter was introduced. Tests include control arms.

## 3. What it costs (measured, Halmstad validation, 1,197 frames, bootstrap over videos)
Share of labelled boxes the appearance detector confirms = share the gate lets through:

| Class | score >= 0.5 (shipped) | score >= 0.2 |
|---|---|---|
| drone | **0.19** [0.08, 0.32] (CLOSE 0.65, MEDIUM 0.12, DISTANT 0.00) | 0.64 |
| bird | **0.01** | 0.15 |
| airplane | 0.31 (CLOSE 1.00, MEDIUM 0.05, DISTANT 0.00) | 0.42 |
| helicopter | 0.61 | 0.75 |
| off-target COCO boxes / frame | 0.003 | 0.035 (12x) |

With the gate on at 0.5, ~81% of drones and ~99% of birds would never appear. That defeats ADR-008's
purpose (drone alert plus bird advisory) and makes the bird advisory unmeasurable.

## 4. Decision
Keep the gate, its tests and the measurement, but ship it **default OFF**. It helps for close, large
objects (airplane CLOSE 1.00) and is available as a flag for such footage.

## 5. Not done / open
- The cloud false-positive problem is not solved by this ADR. Options still open: calibrate the
  appearance threshold on validation (0.2 gives drone 0.64 at 12x more COCO false boxes; its effect on
  clouds is unmeasured), and mine motion-selected cloud crops from non-test clips as `background`
  negatives. The `background` class does contain real cloud crops (random positions); it lacks crops
  conditioned on what the motion chain fires on.
- ADR-008 Section 2.1 would need an explicit exception if the gate is ever turned on by default.

## 6. Reverse if
A threshold calibrated on validation shows a recall/false-box trade-off the owner accepts, or the
video demo is restricted to close, large targets: turn the default on.
