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
| Evidence | `experiments/E4-kth-baseline-v1/{selection,final,controls,snr_sweep,pure_noise_control,addenda,leakage_audit,segment_overlap_audit,overlap_impact,shuffle_null_distribution}.json`; the gated stretch in `experiments/E4-kth-cnn-v1/` (Section 12) |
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
label-shuffle control passes as a 20-permutation test (0 of 20 shuffles reach
the true-label score, p <= 0.048), leave-one-drone-type-out loses up to **23 points** of
*segment-level* drone recall on an unseen drone type while still calling
every one of 31 held-out drone recordings a drone, and `sideband_extent_hz`
is measurably useless on real data (zero in 98.2% of train and 99.5% of
validation segments). Three things this task found that it was not looking
for, all in Section 11: the classifier calls **91% of target-free noise a
drone** at mean confidence 0.83, **KTH recordings 88 and 98 are bit-identical
under two different species labels**, and six validation segments are
bit-identical to six train segments (worth 0.0006 of macro-F1). The CNN gate
(ADR-006 Section 4a) opened and two arms ran (Section 12): the second **beats**
the baseline on clean validation data (0.9771 +- 0.0012 vs 0.9343) but loses at
every injected-noise level with its calibration collapsing to ECE 0.77, so the
kill criterion - which is worded "under the SNR sweep" - **fires, and the
handcrafted model is what ships to the surrogate**.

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

**A note on the confidence intervals.** Every CI in this report is a
percentile bootstrap that resamples **recordings**; the resample count differs
by stage (2,000 in `final.json`, `addenda.json` and `overlap_impact.json`;
1,000 in `selection.json`; 500 in `controls.json` and `snr_sweep.json`, to
keep the control grid affordable), and each stage uses its own explicit
generator. The same point estimate therefore carries CI bounds that differ in
the third decimal between files - e.g. the chosen model's clean macro-F1
appears as [0.862, 0.964] in `final.json` and [0.858, 0.964] in
`snr_sweep.json`. That is bootstrap resolution, not disagreement; no interval
was selected from among the available ones.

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
| `mask_fill_fraction` | +0.0019 ± 0.0020 |
| `occupied_bandwidth_hz` | +0.0014 ± 0.0014 |
| `sideband_extent_hz` | +0.0014 ± 0.0002 |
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
   permutation importance is 0.0014 ± 0.0002, eleventh of fifteen (the residual
   comes from the 0.5% of validation rows that are non-zero).
   T-6-12's suspicion is confirmed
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
| 101 | 34 of 71 | 0.5140 | 0.1302 |
| 202 | 38 of 71 | 0.4968 | 0.0583 |
| 303 | 40 of 71 | 0.5184 | 0.0975 |

All three sit on 0.5. But **three draws of this control are not a control**,
and the CNN stretch found that out the hard way (Section 12.6): one of its
shuffles reached 0.700. The reason is arithmetic, not leakage, so the control
is re-reported properly below.

#### 8.1.1 The control as a permutation test (20 shuffles)

A recording-level shuffle permutes 31 drone and 40 bird labels over 71
recordings, so the shuffled labelling **keeps the true label of a random
subset of recordings**: expected agreement (31² + 40²)/71² = **0.508**, and
the count of still-correctly-labelled drone recordings is hypergeometric with
a standard deviation of about 2.6 out of 31. A single shuffle therefore
carries real residual signal, in either direction, and its balanced accuracy
is not an estimate of chance. Measured over 20 shuffles
(`shuffle_null_distribution.json`):

| quantity over 20 shuffles | mean | std | min | max |
|---|---|---|---|---|
| retained agreement with the true labels | 0.487 | 0.068 | 0.324 | 0.634 |
| segment balanced accuracy | **0.511** | 0.034 | 0.457 | **0.612** |
| segment macro-F1 | 0.121 | 0.112 | 0.059 | 0.501 |

The mechanism is visible in the data: **the correlation between a draw's
retained agreement and its balanced accuracy is +0.40**, and the single
highest-scoring draw (balanced accuracy 0.612, macro-F1 0.501) is also the one
with the highest agreement (0.634).

**The control passes as a permutation test**: the true-label result (macro-F1
0.9343, balanced accuracy 0.9449) is beaten by **0 of 20** shuffles on either
metric, giving a one-sided p-value upper bound of 1/21 = **0.048**, and it
sits 12.7 standard deviations above the null balanced accuracy. There is no
detectable leakage path from recording identity to label. Equally: a single
shuffle landing anywhere up to 0.61 balanced accuracy is a normal draw of this
null and must not be read as leakage - which is the correction to make to
anyone (including this report's first draft) who quotes "the shuffle sits at
chance" from three draws.

### 8.2 Leave-one-drone-type-out

Derived from T-6-11's `raw_label_of_recording` as a separate partition, not as
a subset of val or test (T-6-11 open issue 1 - D3, D4, D5 are absent from the
test split, so no per-type test claim is possible there at all). For each
drone type present in train: remove **every** recording of that type from
training, fit the same configuration, and measure whether the held-out,
never-seen drone type is still called a drone.

| held-out type | recordings | held-out segments | **segment drone recall** | **recording drone recall** | mean P(drone) | val macro-F1 of that model |
|---|---|---|---|---|---|---|
| D1 | 0, 1, 2, 4, 6, 7 | 1,200 | **0.7550** | **1.000** (6/6) | 0.734 | 0.9126 |
| D2 | 8, 9, 10, 11, 15, 16 | 755 | **0.9695** | **1.000** (6/6) | 0.879 | 0.9311 |
| D3 | 17, 19, 20 | 600 | **0.9233** | **1.000** (3/3) | 0.896 | 0.9318 |
| D4 | 21, 22, 23 | 600 | **0.9567** | **1.000** (3/3) | 0.912 | 0.9332 |
| D5 | 25, 26, 27, 28 | 800 | **0.8988** | **1.000** (4/4) | 0.783 | 0.9412 |
| D6 | 29, 31, 32, 33, 37, 38, 41, 42, 43 | 1,754 | **0.9162** | **1.000** (9/9) | 0.859 | 0.8807 |

Read against the 0.9899 in-training drone recall, the model loses between 2
and **23 points of segment-level drone recall** on a drone type it has never
seen, worst on D1. At recording level it never fails: **31 of 31 held-out
drone recordings** are still called drones, across all six held-out types.

So the answer to the control's question - does it learn "drone" or a specific
drone? - is: it learns a class-level notion that transfers to unseen types at
recording level, with a real and type-dependent cost per segment. The D1 row
is the one to quote as the pessimistic case, not the average.

(The last column is a side effect: removing a type shrinks the training set,
so validation macro-F1 moves too. The D6 row drops most, 0.9343 -> 0.8807,
because D6 is 9 of the 31 train drone recordings.)

### 8.3 Mixed-gull sensitivity (ADR-002 Section 2a)

**The frozen validation split contains no mixed-gull recording** - T-6-11's
stratification left all three (`seagull and black-headed gull`: recordings 91,
93, 94) in train. The sensitivity that can be measured without touching test
is therefore to their presence in *training*: the same 15 validation
recordings, scored by a model trained with and without them.

| training set | recordings | segment macro-F1 | CI95 | bird recall | bird precision | drone recall | ECE |
|---|---|---|---|---|---|---|---|
| with mixed gulls (frozen) | 71 (40 bird) | 0.9343 | [0.874, 0.964] | 0.9000 | 0.8552 | 0.9899 | 0.0206 |
| without mixed gulls | 68 (37 bird) | 0.9368 | [0.883, 0.965] | 0.8984 | 0.8654 | 0.9907 | 0.0212 |

The difference is 0.0025 in macro-F1 and 0.0016 in bird recall, deep inside
both intervals. **ADR-002 Section 2a's reversal condition is not met** (it
fires only if mixed gulls move bird recall or calibration beyond the bootstrap
CI), so the mixed-gull recordings stay in, flagged, as the ADR specifies.

What this test cannot do: say anything about *classifying* a mixed-gull
recording, since none is in validation. That needs a test-split or `_v2`
decision and is flagged for T-6-14.

## 9. SNR sweep and the pure-noise probe

### 9.1 SNR sweep (`snr_sweep.json`)

The sweep parameter is **relative**, and the reason is measured, not assumed.
KTH segments are target-centred, so in the slow-time domain every sample
contains the target and `median(|x|^2)` estimates the segment's own level, not
a noise floor: on recording 69 segment 0 the absolute estimator
`s = mean - median/ln 2` gives a native SNR of about **-0.6 dB**, so any
absolute target of 0 dB or more would have injected nothing and the sweep
would have been silently empty. Instead,
`kth_features.inject_noise(data, noise_rel_db, rng)` adds circular complex
Gaussian noise of power `median(|x|^2) * 10^(noise_rel_db/10)` to all five
range cells before the image chain, and the *consequence* is measured as the
shift in `peak_excess_db` (T-6-12's spectrogram peak above the image median).
Noise seed 20261202, per-recording generator `default_rng([seed, recording_id])`.

| injected noise | median `peak_excess_db` | **chosen model** seg macro-F1 | CI95 | bal. acc. | bird recall | drone recall | rec macro-F1 | ECE | single feature seg macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| none (clean) | 35.7 dB | **0.9343** | [0.858, 0.964] | 0.9449 | 0.900 | 0.990 | 1.000 | 0.021 | 0.6409 |
| +0 dB | 25.9 dB | 0.6321 | [0.498, 0.774] | 0.8484 | 0.887 | 0.809 | 0.785 | 0.046 | 0.3963 |
| +5 dB | 21.6 dB | 0.5747 | [0.477, 0.679] | 0.7494 | 0.722 | 0.777 | 0.866 | 0.032 | 0.3099 |
| +10 dB | 17.2 dB | 0.5988 | [0.531, 0.650] | 0.6195 | 0.313 | 0.926 | 0.444 | 0.078 | 0.2524 |
| +15 dB | 12.9 dB | 0.5323 | [0.499, 0.559] | 0.5333 | 0.129 | 0.938 | 0.318 | 0.069 | 0.2367 |
| +20 dB | 10.2 dB | 0.5038 | [0.484, 0.515] | 0.5064 | 0.103 | 0.910 | 0.318 | 0.046 | 0.2308 |

Four things to read out of this, including the uncomfortable one:

1. **The model dominates the single-feature baseline at every noise level**,
   by 0.24 to 0.35 macro-F1, and its ECE stays between 0.02 and 0.08 while the
   single feature's rises to 0.49. Robustness, not just clean accuracy, is
   where the learned model earns its place.
2. **The classifier is not robust in absolute terms.** By +15 dB injected
   noise (median peak excess 12.9 dB) balanced accuracy is 0.533 - chance -
   and the per-recording decision has collapsed too (recording macro-F1
   0.318). There is no claim here of graceful degradation; the usable range
   ends somewhere between the clean condition and +0 dB.
3. **Macro-F1 is non-monotonic between +5 and +10 dB (0.575 -> 0.599) while
   balanced accuracy keeps falling (0.749 -> 0.620).** That is not noise: the
   failure *mode* changes. Under heavy noise the model reverts to calling
   almost everything drone (bird recall 0.31 -> 0.13 -> 0.10 while drone
   recall stays above 0.91), which the 15:1 class ratio rewards in macro-F1.
   Read balanced accuracy for the monotone trend.
4. The degradation is driven by the features losing the body line, which is
   consistent with Section 6: the three features that carry the decision are
   all shape statistics of a Doppler peak that the injected noise buries.

### 9.2 Pure noise, no target (`pure_noise_control.json`)

300 synthetic complex-Gaussian segments with no target, pushed through the
identical chain:

| quantity | value |
|---|---|
| fraction called **drone** | **0.907** |
| mean P(drone) | 0.795 |
| median P(drone) | 0.853 |
| mean confidence | 0.827 |
| fraction with confidence > 0.9 | 0.220 |
| (validation mean confidence, for comparison) | 0.965 |

**This control fails in the sense that matters.** The knowledge pack asks for
"pure-noise input -> unknown or low confidence"; the baseline calls 91% of
target-free noise a drone, at mean confidence 0.83. It is a two-class model
with no reject option, so this is strictly a measurement of over-confidence
rather than a pass/fail test - but it is the single most important caveat for
anyone wiring this model into Track P or the demo:

- the confusion surrogate must not be given a "no target" input and asked for
  a class; detection has to gate classification;
- an open-set or reject option (knowledge-pack stretch) is the real fix, and
  the CR recordings (ADR-002 Section 2c) plus the frozen human OOD set are the
  natural evaluation data for it - both untouched here.

## 10. Cost, seeds and reproducibility

**CPU latency** (`addenda.json`, measured on 60 real segments of validation
recording 110, 4 physical cores):

| stage | ms per segment |
|---|---|
| image chain (spectrogram + CFAR + morphology + CCL + 15 features) | 5.74 |
| classifier, one segment at a time | 72.25 |
| classifier, whole batch | 1.30 |
| **total, one segment at a time** | **78.0** |
| **total, batched** | **7.0** |

The batch-1 classifier figure is per-call overhead of the 5-member calibrated
ensemble, not arithmetic - batching the same rows is ~55x cheaper per sample
and drops below the image chain. A demo that classifies a dwell's worth of
segments at once pays ~7 ms per segment; one that calls the model per segment
pays ~78 ms. Both are reported because the integration choice is not mine.

**Training cost**: 17.9-24.4 s per fit on the capped train split (9,511 rows x
15 features), 29.6 s on the full 50,377 rows. The whole experiment - feature
extraction for train plus six validation conditions, model selection over 7
candidates, 5 seeds, 3 controls, the sweep and the audits - is about 35 CPU
minutes, of which ~24 min is the one-off feature extraction (288 s for train,
~140 s per validation condition).

**Seeds: 5** (11, 22, 33, 42, 7), and the honest reading of their spread:

| model | segment macro-F1 over 5 seeds |
|---|---|
| chosen gradient boosting | 0.93431 ± **0.00000** |
| random forest (runner-up) | 0.89841 ± 0.00111 |

The chosen model's zero spread is **determinism, not robustness**:
`HistGradientBoostingClassifier` has no bagging or feature subsampling, and
its automatic early stopping - the only stochastic component - switches on
only above 10,000 samples, while the capped train split has 9,511. So the seed
is inert for this configuration, which is good for SC1 and says nothing about
stability. The random forest, which is genuinely stochastic, gives the real
seed-variance figure: ±0.0011. Either way, **seed noise is two orders of
magnitude smaller than the recording-sampling uncertainty** (CI width ~0.10),
so the recording-level bootstrap is the interval to quote and the 5-seed
figure is a determinism check.

**Traceability** (SC5): every number above comes from a JSON in
`experiments/E4-kth-baseline-v1/`, each carrying `experiment_id`,
`git_commit`, `config_hash` (`95bcefef9918...`, over the frozen config in
`scripts/train_kth_baseline.py:FROZEN`), the environment (Python 3.12.10,
numpy 2.5.1, scikit-learn 1.9.0) and `created_utc`. Reproduce with:

```
python scripts/extract_kth_features.py --work-dir <work> --split train
python scripts/extract_kth_features.py --work-dir <work> --split val
python scripts/train_kth_baseline.py select   --work-dir <work>
python scripts/train_kth_baseline.py final    --work-dir <work> --model hist_gb
python scripts/train_kth_baseline.py controls --work-dir <work> --model hist_gb
python scripts/train_kth_baseline.py sweep    --work-dir <work> --model hist_gb
python scripts/train_kth_baseline.py noise    --work-dir <work> --model hist_gb
python scripts/train_kth_baseline.py addenda  --work-dir <work> --model hist_gb
python scripts/audit_kth_leakage.py           --work-dir <work>
python scripts/audit_kth_segment_overlap.py
python scripts/audit_kth_overlap_impact.py    --work-dir <work>
```

The feature `.npz` cache is an artefact and is not committed; `<work>` is any
directory outside `data/`. The sweep conditions need
`--noise-rel-db {0,5,10,15,20}` extraction runs first.

## 11. Leakage audit, and what it found

Three audits ran, and two of them found something. Everything here is in
`leakage_audit.json`, `segment_overlap_audit.json` and `overlap_impact.json`.

**Clean:** train and validation share no recording; neither table contains any
of the 14 test recordings; no human or CR recording reached the classifier;
every row's class label agrees with ADR-002's label map applied to that row's
own raw label; no `(recording_id, segment_idx)` pair appears twice; and every
recording's row count equals the manifest's non-edge count.

**Finding 1 - the KTH dataset duplicates segments across recordings.** Hashing
all 60,483 non-edge segments of the 86 train and validation recordings
(sha1 of the complex128 bytes) gives only **60,444 distinct hashes**:

- **recordings 88 and 98 are the same 33 segments, bit for bit** - all 33 of
  33 in each - yet recording 88 is labelled `seagull` and recording 98
  `black-headed gull`. One row of the 130-row cell matrix is a duplicate of
  another **under a different species label**. Both map to `bird` under
  ADR-002 and both are in train, so this classifier is unaffected; but it
  means the dataset has at most 129 independent measurements, the train split
  has 70 rather than 71 independent recordings, and **any species-level claim
  on KTH - including the paper's - has at least one contradictory label pair
  in it.** That is a `data-curator` / data-card item, flagged in the handoff.
- **recording 105 segments 114-119 are bit-identical to recording 104
  segments 300-305.** 104 is a train recording and 105 a validation
  recording, so six validation segments were in the training data. This is
  duplication inside the dataset, which no recording-level split can prevent.

**Impact, measured** (`overlap_impact.json`, same frozen model):

| validation set | segments | segment macro-F1 | CI95 | bird recall | rec macro-F1 |
|---|---|---|---|---|---|
| all (as reported above) | 10,106 | 0.9343 | [0.861, 0.966] | 0.9000 | 1.000 |
| 6 overlapping segments dropped | 10,100 | 0.9337 | [0.861, 0.966] | 0.8990 | 1.000 |
| recording 105 dropped entirely | 9,969 | 0.9277 | [0.835, 0.965] | 0.9067 | 1.000 |

The exposure is worth 0.0006 of macro-F1, and 0.0066 even if the whole
recording is discarded - far inside the interval. **The headline numbers stand
as reported**, and the Section 1 claim does not depend on the leaked segments.

**Not checked, deliberately:** whether any *test* recording shares segments
with a train recording. That needs test data, so it is T-6-14's, and
`scripts/audit_kth_segment_overlap.py --include-test` exists for exactly that
(it refuses the flag without `--i-am-eval-bench-after-freeze`). Given that two
such collisions exist among 86 recordings, **T-6-14 should expect to find one
and should run this audit before it reports a test number.** This is the
concrete form of the risk CLAUDE.md rule 6 raised about the paper's own split
column.

## 12. The CNN gate (ADR-006 Section 4a)

| | |
|---|---|
| Experiment ID | **E4-kth-cnn-v1** |
| Evidence | `experiments/E4-kth-cnn-v1/{cnn_vs_baseline,cnn_vs_baseline_time_avg_keep_doppler,cnn_snr_sweep,cnn_snr_sweep_time_avg_keep_doppler,cnn_shuffle_null,cnn_shuffle_null_time_avg_keep_doppler,cnn_latency}.json` |
| Status | **stretch, not a deliverable** (ADR-006 Section 4a) |

The gate's four conditions were all met before any CNN ran: the baseline was
trained, evaluated and written up (Sections 1-11, committed first); its
label-shuffle control was run and passes as a permutation test (Section
8.1.1); `python -m pytest tests -q` was green; and time was left in the same
day.

### 12.1 Two arms were run, and the second reverses the first's verdict

| | **Arm A** | **Arm B** |
|---|---|---|
| name in code | `pooling="global_avg"` | `pooling="time_avg_keep_doppler"` |
| input to the network | the normalized 64 x 11 time-Doppler image | **identical** |
| what the linear layer sees | 32 numbers: each channel averaged over **both** axes (`AdaptiveAvgPool2d(1)`) | 512 numbers: each channel averaged over **time only**, keeping 16 pooled Doppler rows (`AdaptiveAvgPool2d((16, 1))`) |
| parameters | 4,962 | 5,922 |
| **validation segment macro-F1, 5 seeds** | **0.9326 +- 0.0092** | **0.9771 +- 0.0012** |
| against the baseline's 0.9343 | **loses** (-0.0017 on the mean) | **wins** (+0.0428, clear of the baseline's CI) |
| config hash | `803f11352056` | `4a95297aeddf` |
| commit | `854971d` | `4fcc7ff` |

Arm A's result is **not** withdrawn and not replaced: it is the number that
made the clean-condition comparison fail, and it stays on the record together
with the reason it was superseded, so a reader can see what changed and judge
it.

One correction to the way this was dispatched to me, because the precision
matters for how much the second arm should be trusted: **these are not two
input representations.** Both arms read the same images, produced by the same
`extract_image_split` call, with the same STFT config, the same range cell and
the same normalization. What differs is one layer inside the network - the
pooling that turns the convolutional feature map into the vector the linear
classifier sees. Everything else is identical too: the same capped 9,511
training segments, the same five seeds, the same 15 epochs, the same
class-weighted loss, the same metric code.

### 12.2 Why a second arm was run - the flaw, and the caveat that survives it

**The flaw in Arm A, named.** Averaging over both axes before the linear layer
makes the classifier blind to *where along Doppler* the energy sits: a body
line at +2 kHz and one at -2 kHz produce the same pooled vector. The
handcrafted arm uses exactly that information - `doppler_centroid_hz` is its
**third most important feature** by permutation importance (Section 6, drop
0.161) and `doppler_spread_hz` (0.171) is a second-moment statistic of the
same axis. Arm A was therefore denied one of the three quantities that carry
the baseline's decision, which makes it a mis-specified arm for a rule-9
comparison rather than merely a weak one.

**How it was found, which is the part that decides whether to believe this
story.** Not by inspecting the architecture after seeing a disappointing
number: by this task's own unit test. The test fixture builds two synthetic
classes that differ *only* in the Doppler row of an otherwise identical bright
line, and asserts that a CNN should learn it. Measured again while writing
this section: Arm A reaches macro-F1 **0.5201** on that fixture - chance - and
Arm B reaches **1.0000**. Both outcomes are pinned as tests, deliberately, so
the finding cannot be quietly lost later:
`test_global_average_pooling_cannot_see_doppler_position` asserts Arm A
**cannot** do it, and
`test_keeping_the_doppler_axis_learns_a_position_only_signal` asserts Arm B
can. The commit that introduced Arm B (`4fcc7ff`) is the commit that added
those tests.

**The caveats that survive, stated because they are the honest reading:**

1. **Arm B was chosen on validation.** Two heads were tried and the better one
   is the one reported. A diagnosed architectural defect is a better reason
   for a second attempt than "the first one lost", and the diagnosis came from
   a failing test rather than from the validation score - but the *selection*
   still happened on validation, and the +0.0428 therefore carries a selection
   effect. Read it as an upper bound on Arm B's advantage, not an estimate of
   it. Only T-6-14's single frozen test run can settle it, and this task must
   not spend that run.
2. **Two arms is a small search, but it is still a search.** What keeps it from
   being representation-shopping is that nothing was tried *after* Arm B: it
   won, and the search stopped there. Had it lost and a third head followed,
   that would have been shopping, and the card forbids it ("do not retry with
   a bigger model").
3. **Both arms also select their epoch on validation.** Arm A's selected-epoch
   mean is 0.9326 against a last-epoch mean of 0.9044, so 0.028 of its figure
   is a maximum over 15 epochs. Arm B barely depends on it (0.9771 selected vs
   **0.9726** last epoch, a 0.0045 gap), which is independent evidence that
   Arm B is the better-conditioned model rather than the luckier draw.

### 12.3 Clean condition, all three arms side by side

| arm | segment macro-F1 (5 seeds) | per-seed range | last-epoch mean | rec macro-F1 | bird recall | bird precision | ECE |
|---|---|---|---|---|---|---|---|
| handcrafted baseline (**the deliverable**) | 0.9343 (deterministic) | - | n/a | 1.000 (15/15) | 0.9000 | 0.8552 | 0.0206 |
| CNN Arm A `global_avg` | 0.9326 +- 0.0092 | 0.9200-0.9433 | 0.9044 +- 0.0061 | 1.000 (15/15) | 0.864-0.959 | 0.766-0.880 | 0.018-0.024 |
| **CNN Arm B `time_avg_keep_doppler`** | **0.9771 +- 0.0012** | 0.9757-0.9791 | 0.9726 +- 0.0020 | 1.000 (15/15) | 0.959-0.975 | 0.941-0.957 | **0.0062-0.0130** |

Arm B per seed (`cnn_vs_baseline_time_avg_keep_doppler.json`):

| seed | 11 | 22 | 33 | 42 | 7 |
|---|---|---|---|---|---|
| segment macro-F1 | 0.9762 | 0.9757 | 0.9769 | 0.9776 | 0.9791 |
| ECE | 0.0074 | 0.0068 | 0.0130 | 0.0062 | 0.0073 |
| best epoch of 15 | 12 | 9 | 5 | 10 | 13 |

Arm B's clean advantage is **not seed noise**: every seed lands inside
[0.9757, 0.9791] (std 0.0012), and the whole range sits above the upper bound
of the baseline's recording-bootstrapped CI (0.9651). Its seed-11 confusion
matrix is [[611, 19], [38, 9438]] against the baseline's
[[567, 63], [96, 9380]] - it roughly halves both error types - and its ECE is
about three times better than the baseline's, comfortably inside SC4's 0.05.
Arm A's seed-11 matrix, for completeness, is [[579, 51], [89, 9387]].

Both CNN arms are scored by **one metric implementation**: `evaluate_cnn`
wraps the network's probabilities in a feature-table proxy so
`kth_baseline.evaluate` runs over them unchanged - same per-segment and
per-recording metrics, same recording-resampled bootstrap, same ECE. A
comparison across two metric implementations would not be a comparison; a test
pins that the proxy does not change the number.

### 12.4 Under the SNR sweep both arms lose - and that is the criterion's condition

The kill criterion is worded (CLAUDE.md "Kill criteria", repeated in the
knowledge pack): *"Deep classifier does not beat handcrafted features **under
the SNR sweep** (real-trained, on KTH test recordings): use handcrafted
features in the surrogate."* Same injection procedure as Section 9.1, same
validation recordings, same metric code. Arm B at seed 11
(`cnn_snr_sweep_time_avg_keep_doppler.json`, hash `bfb77f71432a`):

| injected noise | median `peak_excess_db` | **Arm B macro-F1** | baseline macro-F1 | **B - baseline** | Arm B bal. acc. | baseline bal. acc. | **Arm B ECE** | baseline ECE | Arm A macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| none | 35.7 dB | **0.9762** | 0.9343 | **+0.0419** | 0.9829 | 0.9449 | 0.007 | 0.021 | 0.9424 |
| +0 dB | 25.9 dB | 0.6258 | 0.6321 | **-0.0063** | 0.8686 | 0.8484 | 0.056 | 0.046 | 0.4849 |
| +5 dB | 21.6 dB | 0.4463 | 0.5747 | **-0.1284** | 0.7326 | 0.7494 | 0.233 | 0.032 | 0.2920 |
| +10 dB | 17.2 dB | 0.2453 | 0.5988 | **-0.3535** | 0.5756 | 0.6195 | 0.536 | 0.078 | 0.1433 |
| +15 dB | 12.9 dB | 0.1282 | 0.5323 | **-0.4041** | 0.5070 | 0.5333 | 0.718 | 0.069 | 0.0945 |
| +20 dB | 10.2 dB | 0.0988 | 0.5038 | **-0.4050** | 0.4885 | 0.5064 | **0.768** | 0.046 | 0.0884 |

The repair does not change the shape of this result: **the CNN's advantage
exists only in the clean condition.** Arm B is already behind at +0 dB and
loses by 0.13 to 0.41 macro-F1 from +5 dB on. Its calibration fails with it -
**ECE 0.72 at +15 dB against the baseline's 0.07** - so under noise the CNN is
not merely wrong, it is confidently wrong, while the handcrafted model's
probabilities stay usable (ECE <= 0.08 at every level). The one noise cell
that favours Arm B is balanced accuracy at +0 dB (0.869 vs 0.848); every other
noise cell on every metric favours the baseline.

Why, mechanistically: the handcrafted features are statistics of a Doppler
peak measured against an explicit noise floor (`peak_excess_db` is dB above
the image median), so they degrade as the peak degrades. The CNN learned image
texture across the whole 64 x 11 field, and injected noise replaces that
texture rather than attenuating it.

### 12.5 Verdict: the criterion is still fired; the handcrafted model ships

**Still fired. The handcrafted baseline is what ships to the confusion
surrogate and the demo; no CNN weights are exported or committed.**

Stated so this is neither over- nor under-read:

1. On **clean** KTH validation data the CNN (Arm B) **does** beat the
   handcrafted baseline - robustly over 5 seeds, with three times better
   calibration and roughly half of each error type. That is a real result, and
   it is **not** the condition the kill criterion asks about.
2. **Under the SNR sweep** - the criterion's own wording, and the condition a
   radar classifier actually operates in - the CNN loses at every noise level
   and its calibration collapses. The criterion therefore fires, and the
   surrogate uses the handcrafted features.
3. Independently of the numbers, **ADR-006 Section 4a makes the handcrafted
   baseline the deliverable and the CNN a stretch.** Beating the baseline on
   validation does not by itself promote a model.
4. **No larger architecture was tried**, as the card requires.

What a later promotion would need, listed so the owner can price it rather
than as a recommendation: T-6-14's one-run test confirmation; a decision about
low SNR, where the CNN is both the worse and the badly calibrated model; its
shuffle control at full strength (Section 12.6); a torch dependency on the KTH
path that the handcrafted arm does not have; and an exported artefact that
does not exist today.

### 12.6 The shuffle control per arm, and a methodological finding

**Arm A exposed a flaw in the control itself.** Its first two shuffles came out
at balanced accuracy **0.332** and **0.700**, not at the 0.5 the baseline's
three draws had shown. An above-chance shuffle control means leakage and voids
a result, so it was chased down. It is not leakage; it is arithmetic - a
recording-level shuffle keeps the true label of a random subset of recordings,
expected agreement (31^2 + 40^2)/71^2 = **0.508** with a hypergeometric spread
of about 2.6 of the 31 drone recordings, so a single draw is not an estimate
of chance. Section 8.1.1 now reports the baseline's control as a
20-permutation test on that basis.

All three arms' nulls were then measured on **identical permutations** (shuffle
seeds 1000-1005 from the same generator, so a row below is the same
relabelling for all three arms): `shuffle_null_distribution.json`,
`cnn_shuffle_null.json`, `cnn_shuffle_null_time_avg_keep_doppler.json`.

| shuffle seed | retained agreement | baseline bal. acc. | Arm A bal. acc. | Arm B bal. acc. |
|---|---|---|---|---|
| 1000 | 0.465 | 0.5719 | 0.3802 | 0.4804 |
| 1001 | 0.465 | 0.5000 | 0.4557 | 0.4548 |
| 1002 | 0.465 | 0.5001 | **0.7605** | **0.6575** |
| 1003 | 0.437 | 0.5027 | 0.2031 | 0.3004 |
| 1004 | 0.437 | 0.4942 | 0.2105 | 0.2785 |
| 1005 | 0.465 | 0.5008 | 0.5038 | 0.5782 |

| null over these 6 draws | baseline | Arm A | Arm B |
|---|---|---|---|
| mean balanced accuracy | 0.512 | 0.419 | **0.458** |
| std | 0.030 | 0.208 | **0.150** |
| max | 0.572 | 0.760 | **0.657** |
| **true-label balanced accuracy** | **0.9449** | **0.9548** | **0.9829** |

**No arm shows leakage**: every arm's true-label score sits far above its own
null's maximum, on permutations that are the same for all three. The
baseline's null is tight because the model is low-variance; the CNN nulls are
wide, which is the same property that made Arm A's clean figure unreliable.
Arm B's null is narrower than Arm A's (std 0.150 vs 0.208) and still five
times wider than the baseline's.

Strength of each control, stated rather than implied:

| arm | shuffle draws | one-sided permutation p-value upper bound |
|---|---|---|
| handcrafted baseline | **20** | 1/21 = **0.048** |
| CNN Arm A | 6 | 1/7 = 0.14 |
| CNN Arm B | 6 | 1/7 = 0.14 |

**Section 8.1.1's 20-permutation test covers the baseline only.** Each CNN arm
has 6 draws, which is a weaker control: it rules out gross leakage but does
not reach p <= 0.05. Arm B's control was run for this report rather than
asserted from Arm A's - two draws existed when its clean numbers were first
written up, and by this section's own rule two draws are not a control - but
it was not pushed to 20, because the CNN is dropped on Section 12.4's evidence
regardless and because the deliverable is the arm whose control is strong.
Anyone who later promotes a CNN must redo its control at 20 draws first.

**The transferable rule, offered for `docs/LESSONS.md`: three draws of a
high-variance control are not a control.** Report the null distribution and a
permutation p-value, or report the retained agreement of the draw you used.
Section 8.1's original three-draw phrasing was corrected on exactly these
grounds, and the correction came from the stretch, not from the deliverable.

One defect in the evidence, recorded because it was found and fixed rather
than quietly corrected: the shuffle-null writer held a **hard-coded**
true-label reference score of 0.9326, correct for Arm A and wrong for Arm B.
`scripts/train_kth_cnn.py` now keys that reference by pooling, and
`cnn_shuffle_null_time_avg_keep_doppler.json` carries a `comparison_note`
saying the field was corrected by hand after the run and that no measured
value in `runs` or `null_summary` was touched.

### 12.7 Where the CNN is better: inference cost

| arm | ms/segment, batch 1 | ms/segment, batched | parameters |
|---|---|---|---|
| handcrafted: features + calibrated GBM | 72.25 | 1.30 | 15 features, 200 trees x 5 calibration members |
| CNN forward pass (Arm A, 4,962 params) | **0.49** | **0.18** | ~5k |

`cnn_latency.json`. Forward-pass cost is weight-independent, so a freshly
initialised model was timed and the file says so; Arm B adds 960 parameters in
one linear layer and is within noise of this. The CNN also skips the
CFAR/morphology/CCL feature stage and needs only the spectrogram, where the
handcrafted arm pays 5.74 ms/segment for the image chain
(`E4-kth-baseline-v1/addenda.json`). This does not change the verdict - the
baseline is ample for a 10 Hz scan rate - but it is the one axis on which the
learned model wins, so it is recorded rather than omitted.

### 12.8 What the CNN was

Arm B, 5,922 parameters: two convolution blocks (16 then 32 channels) with
max-pooling **only along Doppler** - the image is 64 x 11, so two time-pooling
steps would leave 2 of the 11 frames - then average pooling over time keeping
the 16 pooled Doppler rows, dropout 0.2, and one linear layer. Trained on the
same capped 9,511 segments as the baseline with the same `[A]` per-recording
cap, class-weighted cross-entropy matching the baseline's
`class_weight="balanced"`, AdamW with cosine decay, 15 epochs, best epoch by
validation macro-F1, about 108 s per run on 4 CPU threads. Seeds are passed as
explicit `torch.Generator` and `numpy.random.Generator` objects (rule 5); an
AST-based test fails if the module ever calls a global seeding function.

**No augmentation**, deliberately: there is no label-preserving transform of a
time-Doppler image that is physically defensible without an ADR - a Doppler
flip changes the sign of radial velocity, a time flip reverses the dwell, and
a translation moves the body line to a velocity the target did not have.
T-6-21's silhouette augmentation is this project's own cautionary example of
adding one anyway. A ResNet18 would bring 11M parameters to 704-pixel inputs
and 9,511 training images, which is an overfitting demonstration rather than a
rule-9 comparison.

## 13. What this report does not claim

- **Not a test number.** Everything above is train-fitted and
  validation-scored. The 14 test recordings were not read. The validation
  figures were also used to choose the model, so they are mildly optimistic;
  T-6-14's single frozen run is the unbiased estimate, and SC3's honesty
  rests on that run not being spent twice.
- **Not a per-target performance claim.** 15 validation recordings, 8 of them
  bird. "15 of 15 correct" means Clopper-Pearson [0.782, 1.000], not 100%.
- **Not a species claim.** The model is drone vs bird. D1 and D5 are absent
  from validation entirely, pigeon, raven and mixed gulls too, and Section 11
  shows the dataset contains at least one contradictory species label pair.
- **Not robustness.** Section 9.1 shows chance performance by +15 dB injected
  noise and Section 9.2 shows confident drone calls on pure noise.
- **Not calibration under OOD.** The human OOD set and the CR recordings were
  not touched (ADR-002 Sections 2b/2c, `eval-bench` custody). ECE 0.0206 is
  in-distribution, per segment, on correlated samples.
- **Not field performance.** Simulation- and dataset-validated method only.
- **No number from the KTH paper is presented as ours**, and no number above
  was rounded in our favour; the point estimates are printed as measured.
- **Not a claim that the CNN is better.** Section 12's Arm B beats the
  baseline on **clean validation** data only, with a head that was selected on
  validation, with a 6-draw rather than 20-draw shuffle control, and it loses
  at every injected-noise level. The shipped model is the handcrafted one and
  no CNN weights exist in the repository.
- **Not an E4 arm yet.** E4 needs the synthetic-only and mixed arms as well,
  which depend on Step 2's micro-Doppler simulator. This report is the
  real-trained arm alone.
