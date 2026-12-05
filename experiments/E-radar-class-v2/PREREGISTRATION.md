# E-radar-class-v2 pre-registration

**Written 2026-12-05, before the corrected metric has been computed on anything.** Owner decision
of the same evening: fix the measurement the decision rule reads, and ship the learned arm **if
it then earns it**.

## The problem this run exists to fix, and when it was identified

The decision rule of `E-radar-class-v1` has two legs:

> the learned arm ships only if it beats `KinematicBaseline` on validation by ≥ 0.03 macro-F1
> **and** its bootstrap CI's lower bound exceeds the baseline's point estimate.

The second leg has now decided three runs, and twice it decided them on an artefact:

| run | baseline | learned | margin | learned CI low | shipped |
|---|---:|---:|---:|---:|---|
| `E-radar-class-v1` (default set, 3 classes) | 0.9649 | 0.9466 | −0.018 | — | baseline (margin leg, **no artefact**) |
| `E-radar-class-v1-demoset` (demo, 3 classes) | 0.7888 | 1.0000 | +0.211 | 0.6667 | baseline (CI leg) |
| `E-radar-class-heli` (demo, 4 classes) | 0.7148 | 0.9323 | +0.218 | 0.6464 | baseline (CI leg) |

**Why those CI lower bounds are artefacts, measured:** the bootstrap resamples **scenarios**, and
a rare class lives in a handful of them — `manned_aircraft` in 3 of 30 validation scenarios in
run 2 (4.1% of 2,000 resamples contained none of it), and run 3's validation holds 8 bird, 4
fixed-wing and 4 helicopter tracks. `macro_f1` scores a class with **no true positives** as
**0.0**, so a resample that happens to contain none of a class drags a *perfect* classifier down
to 3/4 (four classes) or 2/3 (three). The lower bound therefore describes the metric's behaviour
on absent classes, not the model's performance.

**The fix was written down before this run's numbers existed** — `E-radar-class-v1/RESULTS.md`
§1c, committed in `ace7625`, names exactly these two options: "score only the classes present in
a resample, or require a minimum per-class support, and stratify the split". This document picks
the first. That ordering matters: the correction is not being chosen now because it is known to
favour the learned arm.

## What changes, and what deliberately does not

**Changed — one function.** The bootstrap statistic becomes **macro-F1 over the classes with
non-zero true support in that resample**:

```
macro_f1_present(y_true, y_pred) = mean( F1(c) for c in RADAR_CLASSES if (y_true == c).any() )
```

On the **full** validation split every class is present, so **the point estimates do not move at
all** (baseline 0.7148, learned 0.9323). Only the interval changes. That is the whole point: a
fix that moved the headline numbers would be a different model, not a better measurement.

**Not changed:** the dataset, the generator, the split (same seed, same fractions, same key
order, so the same tracks), the 13 features, the learned arm's hyperparameters, the +0.03 bar,
and both legs of the decision rule.

**A known, bounded leak in the corrected metric, stated rather than discovered later.** If a
resample contains no true helicopters, a model that wrongly predicts `helicopter` is not punished
for it *in that resample's helicopter term*, because the term is dropped. The leak is bounded:
every such false positive is a track of some other class, so it still lowers **that** class's
recall, which is counted. The baseline is the arm that over-predicts helicopter (precision
0.100), so if this leak biases anything it biases **towards the baseline**, i.e. against the
conclusion this run is expected to reach.

## Test-set discipline, fixed now

`E-radar-class-heli` already scored the **baseline** on the test split once (0.7079 [0.600,
0.825]). The learned arm has **never** been scored on test. So:

- The baseline's test number is **not recomputed**. The published 0.7079 stands.
- **If and only if the learned arm ships**, it is scored on the test split **exactly once**, and
  that is its first and last test evaluation. The report prints it twice as always: over all test
  scenarios, and excluding the scenarios the feature diagnostics saw.
- If the learned arm does not ship, the test split is not touched at all in this run.

## Decision rule, unchanged in substance

> The learned arm ships only if it beats `KinematicBaseline` on **validation** by ≥ **0.03**
> `macro_f1_present` **and** its bootstrap CI's lower bound (same statistic) exceeds the
> baseline's point estimate. Both arms are scored with the same corrected statistic.

If it ships, `configs/radar/demo_class_model.json` carries `arm: "logreg"` with the fitted
pipeline serialised as plain numbers (imputer medians, scaler mean/scale, coefficients,
intercepts) — `airews.classify.radar_online.FrozenLinearModel`, which is already tested to
reproduce the scikit-learn pipeline it copies to within 1e-9.

## Predictions, recorded so they can be wrong

1. **The point estimates are unchanged**: baseline 0.7148, learned 0.9323, to four decimals.
2. **The learned arm ships.** Its corrected CI lower bound lands **above 0.80** (a resample
   missing helicopter now scores the mean of three good F1s, ≈ 0.91, instead of 0.75).
3. **The baseline's corrected CI lower bound also rises**, to **0.55–0.70** — it will remain
   below its own point estimate of 0.7148, so the bar it sets does not move.
4. **The learned arm's single test score lands 0.80–0.95**, i.e. below its validation 0.9323,
   because 0.9323 was the arm selected on validation and the test split has its own rare-class
   support (the published baseline test number fell 0.7148 → 0.7079 the same way).
5. **The helicopter column stops being mostly wrong**: helicopter precision on the test split
   above **0.70**, against the baseline's validation 0.100.

## Not claimed, whatever the numbers say

- **Still a method demonstration (rule 12).** Generator and model share every assumption, and
  the 5 dB RCS gaps are constants the simulator assigns per class. Nothing here says a real
  radar can tell a helicopter from an aeroplane without rotor micro-Doppler — it cannot, and
  this chain has none.
- **Shipping a learned arm does not fix the tracker.** 41.7% of drone tracks carry a speed
  outside the generator's whole drone range; a model that classifies them correctly anyway is
  reading the other features around a broken one. The repair still belongs in the tracker, and
  the CV forecaster still consumes the same broken velocity (unmeasured, hypothesis).
- **The alarm stays class-agnostic.** The class remains a display; the test that asserts the
  alarm stream is identical with and without a classifier must keep passing.
