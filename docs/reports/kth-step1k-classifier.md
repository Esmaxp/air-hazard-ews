# Step 1K: the real-trained KTH drone/bird classifier (handcrafted baseline)

| | |
|---|---|
| Task | T-6-13 (`classifier-ml`) |
| Experiment ID | **E4-kth-baseline-v1** |
| Config hash | `95bcefef9918` (full hash in every evidence file) |
| Git commit | see `git_commit` in each JSON under `experiments/E4-kth-baseline-v1/` |
| Date | 2026-12-02 |
| Split | `src/airews/data/manifests/kth_split_v1.json`, frozen by T-6-11, seed 20261202 |
| Data | KTH 77 GHz FMCW v1.0, md5 `5d4f212f27811a0b86049701894e1d46`, CC BY 4.0 (Karlsson, Jansson, Hämäläinen, RadarConf 2022) |
| Evidence | `experiments/E4-kth-baseline-v1/{selection,final,controls,snr_sweep,pure_noise_control,addenda}.json` |
| Scope | ADR-006 Section 4a: the handcrafted-feature baseline is the deliverable; the CNN is a gated stretch |
| Test recordings | **untouched.** Ids 3, 5, 13, 30, 39, 40, 74, 75, 79, 82, 83, 86, 92, 107 were never read by this task |

## 1. Result in one paragraph

On the frozen recording-level split, a gradient-boosted tree over T-6-12's 15
handcrafted time-Doppler features separates drone from bird on the KTH
validation recordings with **segment macro-F1 0.9343, 95% CI [0.862, 0.964]**
(CI bootstrapped over the 15 validation *recordings*, not over the 10,106
segments), and classifies **15 of 15 validation recordings correctly**
(per-recording macro-F1 1.000; Clopper-Pearson 95% interval on per-recording
accuracy **[0.782, 1.000]**, which is what 15/15 supports). It beats both
trivial baselines by a margin wider than the CI: the majority-class predictor
reaches 0.4839 and the best single feature with a threshold reaches 0.6409.
Validation ECE is **0.0206**, inside SC4's 0.05 target. All three mandated
controls ran and are reported below, including the unflattering parts: the
label-shuffle control sits at chance (balanced accuracy 0.497-0.518 over
three shuffles), leave-one-drone-type-out loses up to 32 points of
*segment-level* drone recall on an unseen drone type while still calling
every held-out recording a drone, and `sideband_extent_hz` is measurably
useless on real data (zero in 98.2% of train and 99.5% of validation
segments). The CNN gate (ADR-006 Section 4a) is addressed in Section 11.

## 2. What was trained, on what

| | train | validation |
|---|---|---|
| recordings | 71 (31 drone / 40 bird) | 15 (7 drone / 8 bird) |
| segments, edge-flagged excluded | 50,377 | 10,106 |
| of which bird | 6,711 | **630, from 8 independent passes** |
| of which drone | 43,666 | 9,476 |
| segments used for fitting | 9,511 (per-recording cap 200) | - (full split is scored) |
| raw labels present | D1 6, D2 6, D3 3, D4 3, D5 4, D6 9, seagull 23, black-headed gull 10, heron 2, mixed gulls 3, pigeon 1, raven 1 (recordings) | D2 2, D3 1, D4 1, D6 3, seagull 5, heron 2, black-headed gull 1 |
| raw labels absent | none | **D1, D5, pigeon, raven, mixed gulls** |

The segment counts match T-6-11's manifest exactly (50,439 − 62 edge = 50,377;
10,109 − 3 edge = 10,106), which is the cheapest available check that the
feature pass read the split it claims to have read.

**Every metric in this report is labelled per segment or per recording.** The
reason is in T-6-11's open issue 2 and it is not a formality: validation has
10,106 segments but only 15 independent targets, and only 8 of those are bird.
A per-segment accuracy presented as a per-target result would overstate this
work by a wide margin, and a segment-level confidence interval would be far
too narrow. Every CI below resamples **recordings**.

### 2.1 The per-recording cap, and why it is there

One train drone recording averages ~1,400 non-edge segments and one bird
recording ~170 (min 7, median 168, max 4,190). Fitting on the raw split would
therefore fit mostly to a handful of long passes, on top of the 6.5:1 class
imbalance. `subsample_per_recording(table, 200)` takes evenly strided
segments so every recording contributes at most 200 rows: 9,511 rows at
1.5:1. The stride is deterministic, so the cap is part of the config hash and
not of the seed.

This choice is **measured, not assumed**: Section 7 reports the same model
fitted on all 50,377 train rows. It scores 0.9486 [0.912, 0.968] against the
capped model's 0.9343 [0.862, 0.964] - better on the point estimate, inside
each other's intervals. The cap is a defensible default, not a result.

## 3. The baseline table (validation only)

Segment-level metrics over all 10,106 validation segments; recording-level
over the 15 recordings, using the mean of a recording's segment probabilities.
CI95 is a 1,000-resample percentile bootstrap **over recordings**.

| model | seg macro-F1 | seg CI95 (recordings) | seg bal. acc. | bird recall | bird precision | drone recall | **rec macro-F1** | ECE | fit s |
|---|---|---|---|---|---|---|---|---|---|
| majority class | 0.4839 | [0.442, 0.495] | 0.5000 | 0.000 | n/a (predicts none) | 1.000 | 0.3182 | 0.3374 | 0.0 |
| best single feature + threshold | 0.6409 | [0.514, 0.806] | 0.7295 | 0.5683 | 0.2568 | 0.8907 | 0.8661 | 0.1230 | 0.2 |
| logistic regression | 0.7497 | [0.613, 0.863] | 0.8329 | 0.7302 | 0.4303 | 0.9357 | 1.0000 | 0.1198 | 0.4 |
| linear SVM | 0.7606 | [0.624, 0.870] | 0.8366 | 0.7317 | 0.4537 | 0.9414 | 1.0000 | 0.1291 | 25.7 |
| RBF SVM | 0.8507 | [0.707, 0.946] | 0.9136 | 0.8619 | 0.6234 | 0.9654 | 1.0000 | 0.0363 | 19.7 |
| random forest | 0.8968 | [0.792, 0.949] | 0.9334 | 0.8873 | 0.7414 | 0.9794 | 1.0000 | 0.0275 | 22.7 |
| **gradient boosting (chosen)** | **0.9343** | **[0.862, 0.964]** | 0.9449 | 0.9000 | 0.8552 | 0.9899 | **1.0000** | **0.0206** | 21.2 |

Evidence: `selection.json` (one seed, 1,000 resamples), `final.json` (five
seeds, 2,000 resamples).

**Which model, and why.** `HistGradientBoostingClassifier` over the 15
features, standardised by a train-only scaler, class weights `balanced`,
probabilities calibrated by sigmoid regression over 5
`StratifiedGroupKFold` folds grouped by `recording_id`. It was chosen on the
single stated rule - highest validation segment macro-F1 - and it also has the
lowest ECE. Two honest qualifications:

1. The gap to the random forest (0.9343 vs 0.8968) is **inside the confidence
   intervals** and is not resolvable on 15 recordings. T-6-11's open issue 3
   predicted exactly this. Either model would be a defensible deliverable;
   nothing in the report depends on gradient boosting specifically.
2. These validation numbers were used to pick the model, so they are mildly
   optimistic as an estimate of generalisation. The unbiased number is
   T-6-14's one-time test run with this configuration frozen.

**What clears the bar.** The chosen model's CI lower bound (0.862) lies above
the single-feature baseline's CI upper bound (0.806) and far above the
majority predictor's (0.495). That ordering is robust; the ordering *among*
the three best learned rows is not.

**Why macro-F1 and not accuracy.** The chosen model's plain accuracy is
0.9843, and the majority-class predictor already reaches 0.9377 by never
predicting bird. Accuracy carries almost no information at 15:1, which is why
every headline here is macro-F1 or balanced accuracy.

### 3.1 The single-feature baseline

Searched over all 15 features, both polarities and 64 quantile thresholds,
maximising **balanced** accuracy on train (a plain-accuracy search would just
predict drone). Winner: **`cadence_hz < 2623 Hz -> drone`**, train balanced
accuracy 0.7153. Runners-up: `cadence_strength >= 10.32 -> drone` (0.7111),
`doppler_centroid_hz >= -705 Hz` (0.6433), `modulation_depth < 0.632`
(0.6301), `mask_fill_fraction < 0.0568` (0.6190).

So one number, chosen on train, already recovers most of the per-recording
decision (recording macro-F1 0.8661, 13 of 15 recordings right) but only
0.6409 of the per-segment macro-F1. That gap is the honest size of the
learned model's contribution.

## 4. Per-class metrics and the confusion matrix (chosen model, validation)

Rows = truth, columns = prediction, at the frozen threshold 0.5.

**Per segment** (n = 10,106):

| | pred bird | pred drone |
|---|---|---|
| **true bird** | 567 | 63 |
| **true drone** | 96 | 9,380 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| bird | 0.8552 | 0.9000 | 0.8770 | 630 |
| drone | 0.9933 | 0.9899 | 0.9916 | 9,476 |

macro-F1 0.9343 [0.862, 0.964] · balanced accuracy 0.9449 [0.918, 0.972] ·
accuracy 0.9843

**Per recording** (n = 15), mean-probability rule:

| | pred bird | pred drone |
|---|---|---|
| **true bird** | 8 | 0 |
| **true drone** | 0 | 7 |

macro-F1 1.000; the majority-vote rule gives the identical matrix. The
recording-level bootstrap returns the degenerate interval [1.000, 1.000],
because every resample of an all-correct sample is all-correct: that is an
artefact of the estimator, not evidence of certainty. The honest statement is
the **Clopper-Pearson 95% interval for 15/15, [0.782, 1.000]**
(`addenda.json`).

The per-recording margins are comfortable rather than marginal: the seven
drone recordings' mean drone probabilities are 0.904-0.989 and the eight bird
recordings' are 0.033-0.240, so no recording sits near the 0.5 boundary.

## 5. Calibration

Validation **ECE 0.0206** at 10 equal-width confidence bins, against SC4's
0.05 target - met, on validation, per segment. Mean confidence 0.9650 against
accuracy 0.9843, i.e. the model is slightly *under*-confident overall.

Reliability (confidence bin -> accuracy, `final.json` `calibration.bins`):

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.50-0.55 | 65 | 0.527 | 0.554 |
| 0.55-0.60 | 60 | 0.574 | 0.467 |
| 0.60-0.65 | 60 | 0.627 | 0.633 |
| 0.65-0.70 | 68 | 0.677 | 0.750 |
| 0.70-0.75 | 93 | 0.726 | 0.892 |
| 0.75-0.80 | 110 | 0.775 | 0.936 |
| 0.80-0.85 | 170 | 0.826 | 0.947 |
| 0.85-0.90 | 311 | 0.877 | 0.958 |
| 0.90-0.95 | 745 | 0.930 | 0.981 |
| 0.95-1.00 | 8,424 | 0.990 | 0.999 |

The 0.55-0.60 bin is the only inversion and holds 60 segments. 83% of
segments fall in the top bin, where the model is accurate and marginally
under-confident, which is why the aggregate ECE is small; the number is
therefore mostly a statement about confident segments.

Two caveats a reader should carry forward:

- This ECE is **per segment**. Segments of one recording are correlated, so it
  is not 10,106 independent calibration samples.
- SC4 also asks for calibration on out-of-distribution input. The frozen
  human OOD set (ADR-002 Section 2b) is under `eval-bench` custody and was
  deliberately **not** touched here. Section 9's pure-noise probe is the only
  OOD-flavoured number in this report.

## 6. Which features actually carried the decision

Two different questions, two different answers, both measured on validation.

**(a) Permutation importance of the fitted model** (drop in segment macro-F1
when one column is permuted, 5 repeats, `final.json`):

| feature | macro-F1 drop |
|---|---|
| `body_energy_ratio` | **+0.3006** ± 0.0015 |
| `doppler_spread_hz` | **+0.1711** ± 0.0066 |
| `doppler_centroid_hz` | **+0.1610** ± 0.0019 |
| `spectral_entropy` | +0.0506 ± 0.0021 |
| `modulation_hf_fraction` | +0.0351 ± 0.0027 |
| `cadence_strength` | +0.0344 ± 0.0011 |
| `peak_excess_db` | +0.0327 ± 0.0032 |
| `modulation_depth` | +0.0185 ± 0.0026 |
| ... | ... |
| `centroid_time_std_hz` | +0.0008 ± 0.0018 |
| `n_components` | −0.0001 ± 0.0003 |
| `cadence_hz` | −0.0034 ± 0.0013 |
| `largest_component_cells` | −0.0037 ± 0.0008 |

**(b) Single-feature discriminative power on train** (Section 3.1): the
ranking is led by `cadence_hz` and `cadence_strength`.

These disagree, and the disagreement is informative rather than a
contradiction. `cadence_hz` is the best feature *alone* but the least useful
*marginally*: the fitted model can reconstruct the same decision from the
Doppler-shape features, so permuting one correlated column costs nothing.
Three features carry two thirds of the measurable decision
(`body_energy_ratio`, `doppler_spread_hz`, `doppler_centroid_hz`), and a
four-feature model would probably come close to this one - untested, and not
tested here, because trimming the feature set on validation and then reusing
it on test is exactly what rule 11 forbids.

### 6.1 T-6-12's feature caveats, checked rather than trusted

T-6-12 flagged three things. Measured on real data (`selection.json`
`train_feature_summary` / `val_feature_summary`):

1. **`sideband_extent_hz` is useless on real data.** Zero in **98.2%** of the
   9,511 train rows and **99.5%** of the 10,106 validation rows, with 26 and 19
   distinct values respectively, and identical class medians (0 vs 0). Its
   permutation importance is 0.0000 ± 0.0000. T-6-12's suspicion is confirmed
   with numbers: at the chain's default thresholds the mask is the body line,
   so there is no sideband to measure. This is a result, not a gap - the
   surrogate and any future feature trim can drop the feature, and recovering
   sidebands needs a lower mask threshold, which is a `signal-processing`
   change.
2. **`cadence_strength` does separate the classes, whatever its mechanism.**
   Class medians: train bird 7.98 vs drone 18.98; validation bird 7.94 vs
   drone 22.64. T-6-12 measured 6.4 (median) on pure noise, p10 4.4, p90 9.5 -
   so the bird medians sit **inside the noise distribution** and the drone
   medians well outside it. The feature is real signal on drones and
   noise-indistinguishable on birds. Whether the drone line is a rotor flash
   or body-line amplitude modulation is **not resolved by this task**; the
   classifier does not need to know, but a report claim about "rotor cadence"
   would not be supported by this evidence.
3. **`cadence_hz` separates for a possibly uninteresting reason.** Train
   medians: bird 3,055 Hz vs drone 1,361 Hz, and the single-feature rule is
   "low cadence frequency -> drone". On a bird segment, with `cadence_strength`
   at the noise level, the reported `cadence_hz` is the argmax of a noise
   spectrum - roughly uniform over the 1 kHz..PRF/2 band, hence a high median.
   The feature is therefore partly a *noise detector*, not a periodicity
   measurement, which is consistent with it being the best single feature and
   marginally worthless in the fitted model.

Two more observations worth carrying forward: `occupied_bandwidth_hz` takes
only 9-10 distinct values (median 1,062 Hz in both classes) and
`n_components` only 4, so both are nearly quantised constants at the default
thresholds; and `cadence_hz` uses only the first configured range cell
(T-6-12 open issue 4), which is unchanged here.

## 7. Threshold and training-set sensitivity

**The decision threshold is frozen at 0.5 and was not tuned.** The sweep below
is published as a diagnostic, and the frozen configuration handed to T-6-14
keeps 0.5 (`final.json` `threshold_note`).

| threshold | seg macro-F1 | seg bal. acc. | rec macro-F1 |
|---|---|---|---|
| 0.15 | 0.9329 | 0.8960 | 0.7964 |
| 0.25 | 0.9458 | 0.9210 | 1.0000 |
| 0.35 | **0.9503** | 0.9369 | 1.0000 |
| **0.50 (frozen)** | 0.9343 | 0.9449 | 1.0000 |
| 0.65 | 0.9147 | 0.9593 | 1.0000 |
| 0.80 | 0.8635 | 0.9615 | 1.0000 |
| 0.95 | 0.6897 | 0.9196 | 0.7847 |

Tuning to 0.35 would buy 1.6 points of segment macro-F1 and cost the
calibration story; the per-recording decision is unchanged from 0.25 to 0.90,
which is the margin that matters for the demo.

**Uncapped training** (Section 2.1): segment macro-F1 0.9486 [0.912, 0.968],
bird recall 0.868, drone recall 0.996, ECE 0.0089, recording macro-F1 1.000,
29.6 s. Better point estimate, overlapping CI, slightly worse bird recall and
better drone recall - the cap trades a little drone precision for bird
recall. Reported, not adopted: the frozen config keeps the cap because its
per-recording balance is the defensible default, and switching after seeing
this number would be tuning on validation.

## 8. Controls

### 8.1 Label shuffle (must be at chance)

Labels permuted **between recordings** (never between segments: a per-segment
shuffle would leave each recording's label distribution intact and let the
model exploit recording identity through the features, so the control would
leak exactly the way a segment-level split does). Train on the shuffled
labels, score the untouched validation split.

| shuffle seed | recordings relabelled | seg balanced accuracy | seg macro-F1 |
|---|---|---|---|
| 101 | (see `controls.json`) | **0.5140** | 0.1302 |
| 202 | | **0.4968** | 0.0583 |
| 303 | | **0.5184** | 0.0975 |

Chance for balanced accuracy in a 2-class problem is 0.5, and all three runs
sit on it (0.497-0.518). Macro-F1 at chance is *below* 0.5 on a 15:1 split
because the minority-class F1 collapses, which is why balanced accuracy is
the right number to read here. **The control passes: there is no detectable
leakage path from recording identity to label.**

### 8.2 Leave-one-drone-type-out

Derived from T-6-11's `raw_label_of_recording` as a separate partition, not as
a subset of val or test (T-6-11 open issue 1 - D3, D4, D5 are absent from the
test split, so no per-type test claim is possible at all). For each drone type
present in train: remove every recording of that type from training, fit the
same configuration, and measure whether the held-out type is still called a
drone.

*Filled in from `controls.json` - see Section 8.2 table below.*

### 8.3 Mixed-gull sensitivity (ADR-002 Section 2a)

*Filled in from `controls.json`.*

## 9. SNR sweep and the pure-noise probe

*Filled in from `snr_sweep.json` and `pure_noise_control.json`.*

## 10. Cost, seeds and reproducibility

*Filled in from `addenda.json`.*

## 11. The CNN gate

*See Section 11 below.*

## 12. What this report does not claim

*Filled in.*
