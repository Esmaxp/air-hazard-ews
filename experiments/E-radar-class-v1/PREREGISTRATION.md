# E-radar-class-v1 pre-registration

**Written 2026-12-05, before any model is fitted and before any split exists.** The diagnostic
measurements quoted below were taken first, on purpose, to decide which features can exist at
all; Section 6 records exactly which scenarios they saw and what that costs.

## Why

The owner asked that radar targets stop reading `bilinmeyen`, and chose **"only a trained
classifier"** — the shortcut of printing the scenario's own class was offered and explicitly
declined. Track P has been class-agnostic since it was built (`cls="unknown"`,
`class_source="none"`), which is also why a bird can raise the H1 alarm — the H3 nuisance
problem E1 measured end to end.

## Question

On tracker output alone, with no truth, how well can the three generator classes be told apart —
and does a learned model beat the classical baseline by enough to be worth shipping (rule 9)?

## What is already known, measured before any model

These are diagnostics, not results, and they are what shaped the feature set.

1. **Altitude is not observable.** The radar frame is range × azimuth with no elevation, so a
   track's `z` and `vz` never leave their initialisation — every track reads exactly 0.0 m.
   Altitude is the generator's cleanest separator (drone 20–120 m, manned 200–420 m) and it is
   **unavailable**. Three features were deleted after this.
2. **Turn rate is flat.** Families S1–S4 are straight-line passes; every class measures ≈1 °/s,
   so the generator's 40-vs-90 °/s separator never appears. S5–S8 do not exist yet.
3. **Range-corrected SNR recovers RCS.** Over 10 scenarios: drone −15.79 ± 3.00,
   bird −20.05 ± 1.77, manned +9.60 ± 0.33 dBsm against the generator's −15 / −20 / +10.
   **d′ = 1.73** for drone vs bird (pooled σ 2.46).

So the expected shape of the answer, stated now: **manned near-perfect on speed alone**,
**drone/bird modest and resting entirely on 5 dB of RCS**.

## Fixed before the run

- **Dataset**: `airews.eval.radar_class_dataset.build_dataset` over `ScenarioSetConfig()`
  defaults, 200 scenarios × 60 s at 2.0 Hz. Association is horizontal, lag-aware
  (60 m + 1.5 s·speed), one-to-one per scan.
- **Only pure, unambiguous tracks train or score** (`purity == 1.0`,
  `ambiguous_fraction == 0.0`, ≥ 4 observations). Excluded tracks are kept in the file and
  counted, never deleted.
- **Split by `scenario_id`** via `eval.splits.split_scenario_ids`, stratified by family,
  fractions `{train: 0.7, val: 0.15, test: 0.15}` in that key order (the splitter's
  largest-remainder tie-break depends on key order — a recorded property), seed **20261205**.
- **Features**: the 13 in `FEATURE_NAMES`, fixed now.
- **Baseline**: `KinematicBaseline`, unfitted, thresholds from published ranges and the
  diagnostics above. It has no `fit` method, so it cannot be tuned to any split.
- **Learned arm**: a single multinomial logistic regression on the 13 features, NaN imputed by
  the training-split median with an explicit `rcs_missing` indicator, class-balanced, fitted on
  train only, with its hyperparameters fixed here: `C=1.0`, `max_iter=2000`, no feature
  selection, no search.
- **Metric**: macro-F1 over the three classes, bootstrapped **over scenarios**, never over
  tracks (two tracks of one scenario share a seed, a geometry and a noise realisation).
- **Shuffle control**: 20 label permutations within the training split. The true-label score
  must beat all 20; if it does not, nothing ships.

## Decision rule, fixed now (CLAUDE.md rule 9)

> The learned model ships only if it beats `KinematicBaseline` on the **validation** split by
> ≥ 0.03 macro-F1 **and** its bootstrap CI's lower bound exceeds the baseline's point estimate.
> Otherwise the baseline ships and the learned arm is a reported negative result.

The test split is scored **exactly once**, after the choice is made, and only to report.

## Predictions, recorded so they can be wrong

1. `manned_aircraft` F1 > 0.95 for both arms: speed alone separates it and nothing else is
   needed.
2. Drone-vs-bird F1 between 0.70 and 0.85 for both arms. d′ = 1.73 is ~0.81 single-look, and a
   track averages many looks, but tracks are short and SNR is missing on coasting scans.
3. **The learned model will NOT clear the +0.03 bar**, because the baseline already uses the
   only two cues that survive, in the right direction. If it does clear it, the most likely
   reason is `range_mean_m` and `age_scans` leaking scenario geometry rather than class — which
   must be checked by refitting without them before the result is believed.
4. The shuffle control will sit near 0.33.

## 6. Rule-11 position, stated rather than assumed

Track P has **no frozen test set** and never has; this experiment creates the first one. Two
honest limits follow.

- The feature-selection diagnostics above ran on **scenario indices 0–9** of the default set.
  Those indices will fall wherever the splitter puts them. Following the project's own
  precedent for KTH recording 3, the test metric will be reported **twice**: over all test
  scenarios, and over test scenarios excluding any of indices 0–9. Neither number will be
  hidden, and the diagnostics are aggregate statistics only — no threshold was fitted on them.
- `BaselineConfig.drone_bird_rcs_dbsm = -17.8` and `rcs_slope_db = 2.46` **were read off those
  diagnostics**. That makes the baseline mildly informed by 10 scenarios of the same generator.
  It is recorded here rather than described as "from published ranges alone", and it makes the
  baseline *stronger*, which is the conservative direction for a rule-9 comparison.

## Not run, and not claimed

- **Rule 12, in its sharpest form.** Generator and model share every assumption, and the 5 dB
  drone/bird gap is a **constant the simulator assigns per class**. Real RCS fluctuates and
  overlaps. This is a **method demonstration**, not a statement about real drones and birds,
  and every report must use those words.
- No OOD arm in v1. The splitter supports holding a family out and that is the obvious v2.
- Families S5–S8 do not exist, so no flocks, no approach-and-abort, no degraded sensing.
- The class **must not reach the risk engine** (rule 7). The alarm stays class-agnostic, which
  also protects the freshly measured false-alert rate from being invalidated.
- No contract change. The class travels in the wire message, not in `Track`; `Track.class_posterior`
  is typed `drone|bird` (two classes) and a bump with no in-pipeline consumer would be churn.

## Status

**Not run.** Nothing in this file may be cited as a result.

---

## Amendment, written 2026-12-05 after the first run and BEFORE the second

The first run used `ScenarioSetConfig()` defaults (`set_id` "P1-v1", protected volume 150 m
north, hash `6f047aa8…`). **The demo does not run that set.** `LiveRadarConfig` runs
`P2-radar-centre-v1` with the volume on the radar (hash `2169d382…`), which is the geometry
E1-radar-5hz-fine measured and the frozen alarm threshold belongs to.

The live source's own guard refused the frozen model for that reason, and the refusal is
correct rather than bureaucratic: the generator places intruders so that they enter the volume
and everything else so that it clears the volume by `volume_margin_m`, so moving the volume
changes the trajectories themselves, and `range_mean_m` is one of the 13 features.

So this document is applied **verbatim a second time** to the demo's scenario set, as run id
`E-radar-class-v1-demoset`. Nothing in it is relaxed: the same seed, the same 0.7/0.15/0.15
split in the same key order, the same 13 features, the same `+0.03` decision bar, the same
once-only test scoring, the same twice-reported test metric.

Why this is not a second bite at the same cherry:

- The arm that shipped from run 1 is `KinematicBaseline`, which **has no `fit` method**. It
  cannot be tuned by being scored again, on this set or any other.
- The learned arm is refit from scratch on this set's training split, exactly as before.
- The first run's `final.json` is **kept unchanged** and both runs are reported side by side.
  If the two disagree, that disagreement is the finding.

**Predictions, recorded before the run:**

1. The shipped arm will again be the baseline (the learned arm will again miss the +0.03 bar).
2. Both arms land within **±0.05** macro-F1 of their run-1 validation scores (baseline 0.9649,
   learned 0.9466).
3. The test macro-F1 will be **below 1.000** this time. Run 1's perfect 43-track test score is
   small-sample luck as much as skill: zero errors in 43 tracks bounds the error rate at only
   about 7% (rule of three), and the bootstrap CI of [1.0, 1.0] is an artefact of there being
   no errors to resample, not a statement that the uncertainty is zero.
