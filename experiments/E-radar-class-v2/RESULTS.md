# E-radar-class-v2 — results: the learned arm ships, and the point estimates did not move

Pre-registration in this folder, committed in **`6846835`** before the corrected statistic had
been computed on anything. Raw: `final.json`, unedited. Rows saved as `dataset_rows.json.gz` so
the next question about this split costs no rebuild.

**One sentence:** repairing one function — average macro-F1 over the classes a resample actually
contains, instead of scoring an absent class 0.0 — left both point estimates **exactly** where
they were (0.7148 and 0.9323) and moved the learned arm's CI lower bound from 0.6508 to
**0.8558**, so the pre-registered rule now ships it: **validation 0.9323, one frozen test run
0.9117**, with the helicopter column going from precision **0.100** to **1.000**.

## 1. The decision

| arm | `macro_f1_present` | CI95 (corrected) | `macro_f1` (old) | CI95 (old) |
|---|---:|---|---:|---|
| `KinematicBaseline` | 0.7148 | [0.6028, 0.9167] | 0.7148 | [0.4602, 0.8159] |
| **Logistic regression (ships)** | **0.9323** | **[0.8558, 0.9789]** | 0.9323 | [0.6508, 0.9761] |

Margin **+0.2175** (bar: +0.03) and the learned CI's lower bound **0.8558 > 0.7148**, so both
legs pass for the first time. `point_estimates_unchanged.equal` is **true** in `final.json`: the
runner asserts it rather than leaving it to the reader, because a "fix" that moved the headline
numbers would be a different model and not a better measurement.

**The artefact, finally counted.** Of 2,000 scenario-level resamples of this validation split,
**241 contained no fixed-wing track at all** and **71 contained no helicopter** — 12% and 3.6%.
Each of those scored a perfect classifier at 3/4 under the old statistic. That is the whole
mechanism that refused the learned arm in the two previous runs.

## 2. Per class

Validation (95 tracks):

| class | baseline P / R / F1 | learned P / R / F1 | n | learned predicts |
|---|---|---|---:|---:|
| drone | 1.000 / 0.658 / 0.794 | 1.000 / 0.937 / 0.967 | 79 | 74 |
| bird | 1.000 / 1.000 / 1.000 | 0.615 / 1.000 / 0.762 | 8 | 13 |
| fixed-wing | 0.800 / 1.000 / 0.889 | 1.000 / 1.000 / 1.000 | 4 | 4 |
| **helicopter** | **0.100** / 0.750 / 0.176 | **1.000 / 1.000 / 1.000** | 4 | 4 |

**One frozen test run** — the learned arm's first and only test evaluation, as pre-registered;
the baseline's single test score (0.7079) was spent in `../E-radar-class-heli/` and is not
recomputed:

**0.9117** [0.8204, 1.000] over 88 tracks in 29 scenarios, **0.9265** excluding the scenarios the
feature diagnostics saw.

| class | test P | test R | test F1 | n | predicted |
|---|---:|---:|---:|---:|---:|
| drone | 1.000 | 0.971 | 0.985 | 69 | 67 |
| bird | 0.750 | 1.000 | 0.857 | 6 | 8 |
| fixed-wing | 0.900 | 1.000 | 0.947 | 9 | 10 |
| helicopter | **1.000** | 0.750 | 0.857 | 4 | 3 |

So on held-out data: when the tab says `helikopter` it is **right**, and it finds 3 of the 4
helicopters. The cost is a mild over-prediction of `bird` (precision 0.750) where the baseline
was perfect — the learned arm trades a little bird precision for the whole helicopter column.

## 3. The five predictions, all of them right

| Prediction | Outcome |
|---|---|
| 1. The point estimates are unchanged to four decimals | **Right** — asserted in `final.json`, both arms identical. |
| 2. The learned arm ships, corrected CI lower bound above 0.80 | **Right** — 0.8558. |
| 3. The baseline's corrected lower bound rises to 0.55–0.70 and stays below its own point estimate | **Right** — 0.6028, below 0.7148, so the bar it sets did not move. |
| 4. The learned arm's single test score lands 0.80–0.95 | **Right** — 0.9117. |
| 5. Helicopter precision on test above 0.70 | **Right** — 1.000. |

Five for five is worth a word of caution rather than a victory lap: these predictions were about
the behaviour of a statistic whose mechanism had already been **measured** (4.1% of resamples
missing a class, counted in run 2), not about a physical phenomenon. The predictions that failed
earlier today were the ones about physics.

## 4. What shipping a learned model does and does not change

- **The frozen file carries numbers, not a pickle.** `linear_model` holds the imputer medians,
  the scaler's mean and scale, the coefficients and the intercepts;
  `airews.classify.radar_online.FrozenLinearModel` replays impute → scale → softmax, and a test
  pins it against the scikit-learn pipeline to 1e-9. The demo needs no scikit-learn at serve
  time and no binary artefact in a git-ignored folder.
- **Verified live, not assumed:** the server serves `arm: logreg`, the page prints
  `logreg · E-radar-class-v2 · doğrulama macro-F1 (macro_f1_present) 0.932` with the test score
  beside it, and targets are named with confidences. The loading path for a learned arm had
  never run outside a unit test before today; it now has an end-to-end test as well.
- **The tracker is still broken.** 41.7% of drone tracks carry a mean speed outside the whole
  range the generator gives a drone. The learned arm classifies them correctly *anyway*, by
  reading the other twelve features around the broken one — it has **not** repaired the
  velocity, and the CV forecaster still consumes it (an unmeasured hypothesis about SC2).
- **The alarm is still class-agnostic** and the test that asserts it is unchanged and passing.
- **Still a method demonstration (rule 12).** Generator and model share every assumption, and
  the per-class RCS values are constants the simulator assigns. There is no rotor micro-Doppler
  anywhere in this chain, so none of this says a real radar can separate a helicopter from an
  aeroplane.

## 5. One behavioural difference the macro-F1 does not show: there is no "no evidence" state

The rule-based arm answered **"no preference"** when the RCS feature was absent — a track with
no plot on any scan got a flat 0.5/0.5 inside its pair, by an explicit branch in
`KinematicBaseline.predict_proba` ("with no SNR at all there is no evidence either way, and the
baseline says so"). The learned arm has no such branch. Fed a feature vector with `snr_*` and
`rcs_hat_*` missing, it returns a **confident** name — in a probe, `drone` at 85% (10 m/s) and
60% (50 m/s), against the baseline's 0.49/0.49 and 0.50/0.50.

That is not a defect, and it is not abstention either: with the RCS evidence gone the model
falls back on the training prior, and **drone is 77% of the trainable tracks** (464 of 602). It
is the statistically sound answer to "no evidence", and it is a different *kind* of answer from
the one the demo used to give.

**The limit of that probe, stated so the numbers are not over-read:** it zeroed the nine
features it was not varying, which no real track does, so the figures above illustrate the
**behaviour** (a confident name where the other arm declined) and not what any particular
coasting track would get. What is certain from the code rather than the probe is the absence of
the branch.

Consequence for the screen: a coasting track with no plots can now carry a confident class.
`class_n_obs` and the confidence are both printed beside the name, which is what lets a reader
discount it — and `min_observations` still prevents a track from being named at all before it has
four observations.
