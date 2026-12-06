# airews — Air-Domain Radar Hazard Early Warning

**Course report, Image Processing (Görüntü İşleme), 2026-12-05.**
Repository: `Esmaxp/air-hazard-ews`. Every number in this document carries an experiment
directory and, where one exists, a config hash (SC5). Numbers that were not measured are marked
**not run**, never estimated.

> **The central claim, stated once and narrowly.** This is a *simulation-validated method
> demonstration* for early warning in protected low-altitude airspace. There is **no radar
> hardware** in the project. Nothing here is a statement of field performance. The one component
> trained and tested on real measured data is the drone/bird classifier on the KTH 77 GHz
> recordings; everything on the radar scene side is synthetic by construction.

---

## 1. Problem and what the system produces

Forecast an airspace hazard **before** it happens and issue a graded alert with a *measured* lead
time at a *controlled* false-alert rate. The headline metric is therefore not detection accuracy
and not mAP — it is **lead time at a fixed false-alert rate**.

Hazards in scope: **H1** protected-volume intrusion by a drone (built and measured); **H2** loss
of well-clear (labelling oracle only); **H3** drone-vs-bird ambiguity as nuisance-alert control —
treated as the central *design* problem, not a metric; **H4** bird-strike advisory (**not
built**); **H5** weather (out of scope).

Two products from one discrimination: a `drone` raises a graded intrusion alert with
time-to-event; a `bird` would raise a bird-strike advisory, not a drone alarm. The aid is allowed
to say **"unknown target"** — abstention withholds a target's *name*, never the target itself.
**Detection must gate classification**, and the report returns to why that rule exists in §6.3.

---

## 2. The image-processing contribution (the course's subject)

Three independent image-processing chains were built. All three are visible in code, in the live
demo and in the results below.

### 2.1 Synthetic radar frames — `RadarFrame` → `Plot`

`src/airews/frames/` renders a range × azimuth intensity image from scenario truth; then
`src/airews/imgproc/`:

1. **CA-CFAR** (cell-averaging constant false-alarm-rate detection) with a configurable guard
   and training window, threshold multiplier α derived analytically from the nominal P_fa and the
   number of training cells.
2. **Morphological opening then closing** on the CFAR mask, to delete isolated speckle and close
   target interiors.
3. **Connected-component labelling** with a minimum-area rule, then **centroid extraction** in
   range–azimuth to produce a `Plot` (range, azimuth, SNR, blob area, blob extent).

This is the chain the live radar tab runs, once per scan, over a full 360°.

### 2.2 KTH spectrograms — the time-Doppler plane

`src/airews/dsp/` and `src/airews/imgproc/tdoppler.py` turn a real 15 ms radar segment into an
image and then process it as one: **STFT** (Hann window, 87.5 % overlap) → normalisation →
**two parallel threshold branches, both always computed** — Otsu's method and a Doppler-axis
CA-CFAR — → morphology → connected components → **15 handcrafted features** including a cadence
group. Eleven named intermediate stage images are produced and are what the course demo shows.

### 2.3 Video front end — fixed-camera detector

`src/airews/detect/` and `src/airews/video/`: ego-motion compensation (ORB + homography),
background subtraction (MOG2), Otsu thresholding, morphology and connected components for the
motion path; and a fine-tuned Faster R-CNN (MobileNetV3-FPN, 960 px input) for the appearance
path, which is the demo's default.

---

## 3. Architecture

```
Track P (kinematic):  Scenario → radar frame render → RadarFrame
                      → CA-CFAR + morphology + CCL → Plot
                      → GNN + EKF tracker → Track
                      → CV forecaster → ForecastResult
                      → RiskEngine → HazardAssessment / Alert

Track S (signal):     KTH RawSegment → STFT → time-Doppler image processing
                      → 15 handcrafted features → classifier + calibration

Video:                VideoFrame → detector → VideoDetection → tracker
                      → warning chain (vote, zone dwell, tiered alert)
```

Shared interfaces live in `contracts/` and may only change through an ADR plus a version bump.
A **truth firewall** is enforced by a test: only `src/airews/eval/` may read synthetic truth
fields, and `Plot`, `RadarFrame` and `VideoDetection` carry no truth and no entity ids.

---

## 4. Results

### 4.1 SC7 — is the CFAR's false-alarm rate actually what it claims?

The question an image-processing course should ask of a CFAR: does the measured false-alarm rate
match the nominal one? Measured on **1,200 target-free frames, 86.4 million cells**
(`experiments/E1/sc7_followup.json`):

| Region | Cells | Empirical P_fa | 95 % CI | Nominal 1e-4 inside CI? |
|---|---:|---:|---|---|
| **Whole frame** | 86,400,000 | **1.014e-4** | [9.931e-5, 1.0357e-4] | **yes — SC7 passes** |
| Interior | 73,440,000 | **1.001e-4** | [9.779e-5, 1.0238e-4] | yes |
| Outermost 10 range cells | 8,640,000 | **1.101e-4** | [1.0318e-4, 1.1729e-4] | **no — 10 % high** |
| ±180° azimuth seam | 4,320,000 | 1.072e-4 | [9.764e-5, 1.1740e-4] | yes (7 % high, unresolved) |

**Reading.** The α formula is exact where the training window is whole (interior: 1.001e-4
against 1e-4). At the range edges `edge_mode="nearest"` folds the window and the rate runs 10 %
high — **the same border band as the open morphology defect F-12-07**, which is a position error,
not a cosmetic one: a border target's plot lands at 22.50 m where truth is 20.00 m, and with
`min_area_cells = 5` border and corner targets produce **zero** plots while an identical interior
target produces one.

**Morphology's contribution, isolated:** 8,763 CFAR-flagged cells on those 1,200 frames →
**0 cells surviving morphology → 0 false plots.** The opening/closing stage is what makes the
chain usable at a 1e-4 cell-level rate.

**Honesty note.** The pre-registered 300-frame run gave 1.047e-4 and *failed* its binary test at
+2.2 σ. It is **kept unchanged** in `experiments/E1/final.json`; the 1,200-frame follow-up is a
separate file. 300 frames cannot resolve a 5 % bias, and "nominal inside the 95 % CI" fails about
5 % of the time even for an exact CFAR.

### 4.2 SC2 — lead time at a controlled false-alert rate (the headline)

Measured over 200 deterministic scenarios, 2.283 hours of benign traffic, 63 scenarios containing
an H1 event. Operating point frozen by a rule written **before** each run.

| | 2 Hz (superseded) | 5 Hz, 3 classes | **5 Hz, 4 classes, shipped** |
|---|---:|---:|---:|
| `p_raise` | 0.030 | 0.025 | **0.025** |
| False alerts / h | 0.88 | 0.00 | **0.00 (0 events in 2.283 h)** |
| H1 recall | 0.794 [0.683, 0.889] | 0.714 [0.603, 0.825] | **0.714** |
| Median lead | 11.1 s | 10.7 s | **10.7 s** |
| Recall at lead ≥ 20 s | 0.000 | 0.016 | **0.016** |
| evidence | `E1-radar-centre` | `E1-radar-5hz-fine` | `E1-radar-heli-fine` |

**The fourth class (ADR-011) changed this table by nothing, and that was tested rather than
assumed.** Adding the class invalidated the frozen threshold — a false-alert rate measured on
helicopter-free traffic cannot describe traffic with helicopters, and the scenario-set hash
cannot see the difference, which `generator_physics_hash` now does — so E1 was re-run twice: once
on the default coarse grid (which cost 2.1 s of lead for want of a flag, my error, recorded) and
once on the incumbent's fine grid, with the prediction **0.025 / 0.00 fa/h / 0.714 / 10.7 s**
fixed in advance. It held on all four numbers, and the pre-registered falsification threshold
(0.03 recall or 1.0 s at the same threshold) was missed by **0.000 and 0.0 s** at every one of
the five thresholds. The curve is the same curve: H1 events come from family S4, which is
drone-only and untouched, and helicopters enter only S1, where every entity must clear the
protected volume.

**SC2 is half met and the frozen config file says so in two separate booleans.** The rate leg
passes (0.00/h ≤ 1.0). The lead leg **fails**: recall at lead ≥ 20 s is 0.016 — one event
scenario of 63 — against a stated floor of 0.40.

**The cause is structural, not a threshold.** A constant-velocity forecast's uncertainty cloud
grows as ½·σ_a·T², so at 30 s it is roughly 450 m across against a 60 m protected cylinder. The
60 s advisory tier *cannot* localise inside that volume; all useful alerts come from the 10 s
tier. Buying 20 s of median lead costs **8.8 false alerts/h** at 5 Hz (and **42/h** at 2 Hz).
Geometry alone caps recall-at-20-s at 0.8095 for this scenario set.

**Three caveats that must travel with the 0.00.**

1. It is a point estimate from **zero events**. The one-sided 95 % upper bound by the rule of
   three is about **1.3/h**, so the measurement *cannot exclude* a true rate slightly above
   SC2's own 1.0/h bar.
2. Benign traffic is families **S1–S4 only** — straight-line passes. S5–S8 (approach-and-abort
   hard negatives, flocks, degraded sensing) **are not built**, so this is the easy case and the
   rate is a lower bound.
3. The chain is **class-agnostic**, so **every bird is a candidate drone.** This is H3's nuisance
   problem measured end to end for the first time, and it argues for class-aware risk, not for
   threshold tuning.

**A finding worth the course's attention: raising the data rate improved the trade-off.** Going
2 Hz → 5 Hz, with every hysteresis window rescaled to the *same wall-clock duration*, cut the
false-alert rate **2× to 6× at every operating point**. The pre-registration predicted the
opposite and the error is instructive: the hysteresis requires *k consecutive* samples, and
preserving a window's duration at a higher rate turns "2 consecutive in 1.0 s" into "5
consecutive in 1.0 s". Five consecutive noise excursions are far rarer than two over the same
second, so **the same wall-clock window is a much stronger filter at a higher sample rate.**

### 4.3 SC3 — the drone/bird classifier on real KTH recordings

The only component trained and tested on real measured radar data.
`experiments/E4-kth-baseline-v1/`, config hash
`95bcefef9918c8ca154cdedb3df847fb75071baab6f704d293ae29d5c582c79c`.

| Metric | Value |
|---|---|
| Validation **segment** macro-F1 | **0.9343** [0.862, 0.964], bootstrapped over recordings |
| Validation **recording** macro-F1 | **1.000** (15 / 15 correct) |
| Expected calibration error (ECE) | **0.0206** |
| Features / model | 15 handcrafted (§2.2) / `hist_gb` |
| Seed spread over 5 seeds | **0.000** (deterministic given the frozen config) |
| Shuffle control | 20 label permutations, **0 of 20** reach the true-label score (p ≤ 0.048) |

Split: **71 train / 15 val / 14 test** recordings of the 100 drone+bird recordings, frozen in
`src/airews/data/manifests/kth_split_v1.json`, seed 20261202, **by `recording_id` — never by
sample**. Verified independently from the cache: the split reproduces exactly, all 130 ids appear
once, no recording spans two splits.

**The gated CNN was dropped, and the kill criterion is recorded as having fired.** On clean
validation the fixed CNN head scores **0.9771 ± 0.0012** over 5 seeds against the baseline's
0.9343 — but it **loses at every injected-noise level of the SNR sweep** (−0.006 at +0 dB to
−0.405 at +20 dB) with ECE collapsing to **0.72 at +15 dB** against the baseline's 0.07. The
criterion is worded "under the SNR sweep", so the handcrafted model ships and **no CNN weights
were exported or committed**. The report of that experiment also states that the winning head was
chosen on validation, so its +0.043 is an **upper bound**, not an estimate.

**Two content-level duplicates in the published KTH data**, both found by hashing all 130
recordings from the cache and both verified independently:

- Recordings **88 and 98 are the same 33 segments, bit for bit, under two different species
  labels** (`seagull` vs `black-headed gull`). The dataset therefore holds at most **129**
  independent measurements, and any species-level KTH claim contains a contradictory pair. Both
  are in *train*, so the reported validation figure is unaffected; the independence count is.
- Recording **105's segments 114–119 are bit-identical to recording 104's 300–305**, which
  straddles train and validation — 6 of 10,106 validation segments, measured at **0.0006** of
  macro-F1 in a dropped-segments arm, inside its own CI.
- **No test recording shares a single segment with any other recording.**

**What SC3 does not have.** The **test** split has not been scored. The synthetic-only and mixed
arms **do not exist**, because the micro-Doppler simulator was never built (§7). SC3 therefore has
**one of its three required arms**.

### 4.4 The time-Doppler CFAR, measured rather than assumed

`experiments/E-tdoppler-v1/`. The Doppler-axis CA-CFAR's **empirical P_fa is 9.1e-4 at a nominal
1e-4** — a 9× miss. The cause was found rather than guessed: a Hann window with 87.5 % overlap
correlates neighbouring cells, so `n_train = 36` counts *cells*, not independent looks; the
measured effective number of looks is **8.11**, a true 1e-4 would need α = 17.13 where the code
uses 10.50, and α never sees `hop`, `nperseg` or `window`. **This is a legitimate adaptive
threshold but not a CFAR in the sense the field name promises**, and it is reported that way. The
α mathematics itself is exact and hits nominal on i.i.d. noise, which is why the radar-frame CFAR
of §4.1 is unaffected — and §4.1 *measured* that rather than assuming it.

After morphology, **4 of 2,000** noise-only segments keep a CFAR component against **100 of
2,000** for the Otsu branch — the quantitative reason both branches are kept and shown.

**Rotor-tip Doppler aliases at this radar's 17 kHz PRF.** The unambiguous interval is
±16.55 m/s; an illustrative 0.12 m rotor at 6,000 rpm folds **4.6×** over. This is a property of
the real sensor, not a simulation artefact, and the demo states it.

### 4.5 SC8 — the video front end

Default path: Faster R-CNN fine-tune, `experiments/E-detector-v3/`, config hash
`bbb745c6…` (val) / `2ba06680…` (test). Each test split was scored **exactly once**
(`test_eval_v2.py` refuses a second run), and both pre-registrations were written before any
number existed.

| | Halmstad | AOD-4 | Combined |
|---|---|---|---|
| Validation macro-F1 | 0.7909 | 0.7495 (drone recall 0.67) | **0.7737** |
| **Frozen test macro-F1** | **0.7923** [0.719, 0.854] | **0.6676** [0.500, 0.734] | — |

The score-threshold of 0.7 was selected on the **combined** validation figure (0.7737, the
maximum of a nine-point sweep from 0.1 to 0.9), not on either source alone; the per-source
numbers are reported beside it because the two sources behave very differently.

The AOD-4 figure is an **upper bound**: four Anti-UAV capture sessions straddle the splits, so
about **17 % of drone validation support has a near-identical sibling in training** (minimum
cross-split 16×16 ahash distance 13/256, against 2/256 within-group and 63/256 for a genuinely
different pair). Worst-case bound ≈ 0.02 macro-F1 — eight times the 0.0027 seed spread that was
offered as uncertainty. Byte level is clean: all 22,516 AOD-4 images were audited by CRC-32 with
zero cross-split duplicates.

**The pre-registered price was paid and reported:** adding AOD-4 and the 960 px input cost
0.825 → 0.792 on the clean Halmstad test (−0.033, inside the ~0.07 bound stated in advance) and
0.056 s/frame against 0.028. The earlier v1 was Halmstad-only and **does not transfer** —
AOD-4 test macro-F1 **0.102**.

Warning chain (`detect/warning.py`: merge, 15-frame vote, zone dwell, BİLGİ/UYARI/ALARM, once per
track), validated on 45 validation videos: **17/17 drone alarms, 0 alarms in 4.8 minutes of
non-drone video.**

**SC8 is not met.** Hand labels on a held-out video set were never produced, there is **no
empty-sky benign footage** in the set (so false alarms per minute is a lower bound), and the
42-clip behaviour table in `experiments/E-detector-v3/clip_behaviour.json` is **unlabelled** —
it reports behaviour, never accuracy.

**One failure is named rather than smoothed over.** Clip `4446375`, the close-range quadcopter
that started this line of work, is **still named `airplane`/`helicopter`**. It is a **data gap**
— there is no labelled close-range quadcopter footage in either training set — not a threshold.
That diagnosis is not an inference: reading the full softmax shows `drone` consistently second
but **3–7× behind** (e.g. airplane 0.883 / drone 0.134), so no abstention margin, re-ranking rule
or threshold move can recover it. Operator marks agree: of 16 wrong-class marks, **14 are a drone
given another name** at median confidence 0.86.

### 4.6 SC1 and SC5 — reproducibility

- **SC1 (deterministic rerun from seed): met.** `(set_id, seed, scene_index)` reproduces a radar
  scene exactly; two replays of a recorded session are message-identical (sha256-compared in a
  test); the KTH baseline's seed spread over 5 seeds is **0.000**; the frozen KTH split
  reproduces bit for bit and `verify_manifest_reproduces` fails closed.
- **SC5 (every number traces to an experiment ID + config hash): met by convention, not yet
  fully by mechanism.** The gap is recorded: `TDopplerConfig` is serialised nowhere although 5
  of the 15 KTH features depend on it, and the KTH frozen hash pins `spectrogram_config` but
  neither `max_iter`, the t-Doppler config, nor the calibration splitter.

### 4.7 Naming a radar target from tracker output (E-radar-class-v1 … v2)

Not a success criterion — the owner asked for it on 2026-12-05, because every target in the
radar tab read `bilinmeyen`. It is included here because it produced the sharpest sim-to-sim
lesson in the project, and because the route from "no name" to "a name worth reading" took four
pre-registered runs and two failures of the project's own decision rule.

**What ships: a logistic regression on 13 features of tracker output, at validation
`macro_f1_present` 0.9323 and one frozen test run 0.9117.** It got there last: the rule-based
baseline shipped first and the learned arm lost the pre-registered comparison **twice**, once on
the margin leg (no artefact) and once on a CI leg that two measurements showed to be an artefact
of scoring an absent class as zero.

| scenario set | baseline (rule-based) | logistic regression | shipped | why |
|---|---:|---:|---|---|
| `P1-v1` (default, volume 150 m north), 3 classes | **0.9649** [0.883, 1.000] | 0.9466 | baseline | margin −0.018 < +0.03 |
| `P2-radar-centre-v1` (the demo's), 3 classes | **0.7888** [0.620, 1.000] | 1.0000 | baseline | margin +0.211, but the learned CI's lower bound (0.667) does not exceed the baseline's point estimate — the rule's second leg |
| the demo's, 4 classes (ADR-011) | 0.7148 [0.462, 0.806] | 0.9323 | baseline | margin +0.218, same second leg (CI lower bound 0.646) |
| the demo's, 4 classes, **corrected statistic — what ships** | 0.7148 [0.603, 0.917] | **0.9323** [0.856, 0.979] | **learned** | both legs pass at last |

**That second leg fired on an artefact; the artefact was measured three times and then
repaired.** Of 2,000 scenario-level resamples of the four-class validation split, **241
contained no fixed-wing track and 71 no helicopter** — and `macro_f1` scores an absent class
0.0, so a *perfect* classifier read 3/4 on those. `E-radar-class-v2` averages instead over the
classes a resample contains: both point estimates stay **exactly** where they were (asserted in
the result file) and the learned arm's lower bound moves 0.6508 → 0.8558, so it ships. The
repair was specified in `experiments/E-radar-class-v1/RESULTS.md` §1c and committed in
`ace7625`, **before the numbers it favours existed** — the ordering is what makes it a
correction rather than rule-shopping.

**What ships now, measured on held-out data:** validation 0.9323, one frozen test run **0.9117**
[0.820, 1.000], and the helicopter column goes from precision 0.100 to **1.000** (recall 0.750).
The cost is bird precision 0.750 against the baseline's 1.000. The frozen file carries the fitted
pipeline as plain numbers, so the demo needs neither a pickle nor scikit-learn at serve time.

**The earlier, superseded finding, kept because it is the reason any of this happened:**
`manned_aircraft` lived in only **3 of the 30 validation scenarios** of the three-class run, and
the bootstrap resamples scenarios: over 2,000 resamples, **4.1% contain no manned track at
all**, and `macro_f1` scores a class with no true positives as 0.0, so even a perfect classifier
scores exactly 2/3 there — which is the 0.6667 the CI reports. The four-class run has 8 bird, 4
fixed-wing and 4 helicopter validation tracks, so the same mechanism produces a 0.6464 lower
bound under a 0.9323 point estimate. The decision is **not** revisited (changing a pre-registered rule after seeing
how it fired is what pre-registration prevents), and the learned arm has still never cleanly
won: on the default set it lost on the *margin*, which is no artefact. But the rule is defective
for a three-class metric with a rare class, and a v2 must fix the measurement — score only the
classes a resample contains, and stratify the split — before it can decide.

Validation macro-F1, bootstrapped over scenarios. **What ships** is the last row: one frozen
test run **0.9117** [0.820, 1.000], 0.9265 excluding the scenarios a diagnostic had seen, with
test per class drone P 1.000 / R 0.971, bird P 0.750 / R 1.000, fixed-wing P 0.900 / R 1.000 and
**helicopter P 1.000 / R 0.750**. Earlier arms' test runs, each scored once: 0.8219 (3 classes,
rule-based) and 0.7079 (4 classes, rule-based).

**For about an hour the fourth class was the one the owner asked for and the one that did not
work, and that hour is the most instructive part of this section.** The rule-based arm then on
screen read, on validation: drone P 1.000 / **R 0.658**, bird P/R 1.000, fixed-wing P 0.800 /
R 1.000, and **helicopter P 0.100 / R 0.750 / F1 0.176** — its column held 4 real helicopters and
about 30 impostors, nearly all drones whose speed the tracker over-estimates, and drone recall
had fallen 0.792 → 0.658 losing exactly those tracks. This was **predicted before that run**:
41.7% of drone tracks were already measured carrying a speed outside the generator's whole drone
range, and 16–60 m/s stopped being an empty band the moment a helicopter occupied it.

**The repair was not to the classifier.** The learned arm had been scoring 0.9323 with helicopter
1.000/1.000 the whole time and was being refused by a broken statistic; fixing the statistic
(next paragraph) is what put a usable fourth class on screen. **The tracker's velocity is still
wrong** — the shipped model reads the other twelve features around it — so the defect was
*worked around*, not repaired, and the CV forecaster still consumes the same velocity.

**Four findings worth more than the numbers:**

1. **A classifier does not transfer between scenario sets.** The same code and split rule score
   0.9649 and 0.7888 on two sets that differ only in where the protected volume sits — because
   the generator places intruders to enter the volume and everything else to clear it, so moving
   the volume changes the trajectories, and `range_mean_m` is one of the 13 features. The live
   source refuses a model frozen on another geometry, and that guard is what caught this: the
   first run was measured on a set the demo does not run.
2. **Every confusion these arms made traced to the tracker, not to the classifier.** In the
   three-class run bird was clean (P 1.000 / R 1.000) while drone recall was 0.792 and `manned`
   precision 0.318; adding a fourth class moved the same confusion onto `helicopter`. Measured over
   12 demo-geometry scenarios: **7 of 18 drone tracks report a mean speed above 34.1 m/s** — the
   line where the baseline starts saying `manned` — with speeds to 64.6 m/s against a generator
   range of 4–16 m/s, every one of them on a short track (`n_obs` 5–6, `hit_ratio` 0.71–0.75).
   Their RCS estimates are correct, and a separate measurement ruled out the obvious
   alternative: range-corrected RCS is flat (−17.25 dBsm for a drone at every range from 30 m to
   700 m). So an unsettled EKF velocity is being read as a class cue. On the full validation
   split the effect is **41.7% of drone tracks** carrying a speed outside the whole range the
   generator ever gives a drone (`experiments/E-radar-class-abstain-v1`). **The same velocity
   feeds the CV forecaster**, so this plausibly contributes to SC2's lead-time failure — a
   hypothesis, not a finding; the clean test is forecast error inside versus outside the band,
   and it was not run.
3. **A second pre-registered arm was measured and dropped, and then its premise expired.**
   Withholding the name when the speed lands in the generator's then-empty 16–60 m/s band raised
   macro-F1 over the named tracks to 0.8316 (+0.043) but dropped coverage to **0.667** against a
   floor of 0.70 fixed in advance, so it did not ship — and three of its four recorded
   predictions were wrong. ADR-011 then put a helicopter class at 25–75 m/s, so the band is no
   longer empty and the rule's justification is void; the experiment is marked superseded rather
   than re-run, and the measurement it produced (41.7%) is what the later runs cite.
4. **The class is a display.** It reaches no forecaster, risk engine or alarm, and
   `test_naming_targets_changes_no_alarm` runs the live chain twice over 24 scans, with and
   without the classifier, asserting the alarm stream is identical. The frozen "0.00 false
   alerts/h" printed beside the alarm was measured on a class-agnostic chain; this is what keeps
   it true of the running system.

Three classes, not four: no elevation and no rotor micro-Doppler, so a helicopter and an
aeroplane are one class (`manned`) and the page says so. It is a **method demonstration** — the
classifier and the scene come from one simulator, and the 5 dB drone/bird RCS gap is a constant
the generator assigns per class.

---

## 5. Success-criteria scoreboard

| | Criterion | Status | Evidence |
|---|---|---|---|
| SC1 | Deterministic rerun from seed | **met** | §4.6 |
| SC2 | H1 recall at lead ≥ 20 s at ≤ 1 false alert/h, with CIs, vs CV and IMM | **partially met** — rate leg yes, lead leg no, **and the IMM arm does not exist** | `E1-radar-heli` |
| SC3 | KTH classifier, recording-level split, real / synthetic-only / mixed arms side by side | **partially met** — real-trained arm only; the other two arms were never built | `E4-kth-baseline-v1` |
| SC4 | ECE ≤ 0.05; conformal coverage within 2 pp | **partially met** — ECE **0.0206** on KTH; **no conformal calibration was built** | `E4-kth-baseline-v1` |
| SC5 | Every number traces to an experiment ID + config hash | **met by convention** | §4.6 |
| SC6 | Local web demo end to end, live and replay, with an MP4 backup | **partially met** — live and replay both work; **the MP4 backup has no UI path** | §6 |
| SC7 | CFAR empirical P_fa within the CI of nominal, on noise-only frames | **met** (whole frame), with a measured 10 % edge bias disclosed | `experiments/E1/sc7_followup.json` |
| SC8 | Video detection/tracking accuracy on hand-labelled videos | **not met** — hand labels were never produced | §4.5 |

Three of eight met, four partial, one not met. Every shortfall above is a **named missing
component**, not an unexplained number.

---

## 6. The demo

Two tabs, both local (FastAPI + WebSocket → browser canvas).

### 6.1 Radar Simülasyonu

A live 360° PPI. Targets come from **the chain, not from a list**: once per scan,
`generate_scenario` → `render_radar_frame` → CA-CFAR + morphology + CCL → GNN+EKF → CV forecast →
`RiskEngine`, with the target list taken from the **tracker**. 200 × 360 cells to 1000 m, one
complete frame every **0.2 s**, measured at **27.9 ms/scan** (p95 33.7) against a 200 ms budget.

Honesty features that are part of the deliverable, not decoration:

- A permanent **SİMÜLASYON** banner.
- The **measured** false-alert rate printed beside the alarm panel, read from the frozen file.
- The server **refuses to start** the live source if the frozen operating-point file is missing,
  incomplete, frozen at a different scan rate, or frozen for a different geometry — a threshold
  does not transfer across either. A test greps the module for `p_raise=` literals.
- A note, in Turkish, that the **alarm** is class-agnostic and **a bird can raise it** — even
  now that the targets carry names (§4.7). Each name is shown with its confidence and with how
  many scans it rests on, and the panel's caption prints the arm, the experiment id and the
  measured validation macro-F1 **read from the frozen file**, never written into the page.
- The sweep line is **cosmetic and decoupled** from the data rate (one revolution per second
  against 5 Hz data), and the caption says so. Blips never interpolate between frames, because
  that would draw positions nothing measured.
- The developer panel is built **around the plots** (rebuilt 2026-12-06): one power map with
  range and azimuth axes and the plots marked T1…Tn, then one row per plot with 21×21 cutouts
  through CFAR → opening → closing, each column coloured against the previous one (white
  survived, red removed, green added) and captioned with its counts or "değişiklik yok". It is
  **display only and pinned to be**: a test decodes the PNG the server sent and compares it pixel
  for pixel with the stage arrays' own window.
- That view measured, on its first day, something the old full-frame strip could not show: over
  300 scans and 956 plot windows the **opening changed 93.0%** of them (−2,395 cells) and the
  **closing changed 0.7% (−7 cells, and never added one)**. On this configuration the closing
  stage does essentially nothing for the targets.
- What looks like a noisy CFAR mask was measured rather than explained: with four targets in the
  scene, 184 cells are flagged per scan, **95% of the ones away from a target lie on a target's
  own bearing** (range sidelobes), and the cells aligned with nothing run at 8.47e-5 against a
  nominal 1e-4 — the same rate a target-free frame of this config gives (7.9 cells, 1.10e-4). So
  SC7's result is not contradicted by a busy picture.
- The display zooms to **200 m** by default so the 60 m protected volume is legible, while the
  chain still measures to 1000 m; out-of-view targets stay in the table and are counted.
- Replay: a live session is written to `data/sessions/<id>/radar.jsonl` and replayed with a
  REPLAY badge. The replay path imports **neither** the simulator nor the operating-point file,
  so it works when the live chain does not.

### 6.2 Kamera Uyarı

Fixed-camera detection with the warning chain of §4.5, plus an **operator calibration panel**:
per-event ✓ / ✗ marks with class correction, written to `marks.jsonl`.

**Rule 11 is enforced by a lookup, not by care.** `src/airews/eval/video_roles.py` is the single
answer to "is this clip test data?"; the page shows a clip's role before the first mark and turns
the panel **red** for a `test` clip. Conflicts between the manifest and the data card resolve to
the **strictest** claim, and an unrecorded clip is quarantined rather than assumed safe. This
immediately caught a live case: a clip the owner had just previewed was video-card row 24, role
`test`, and marking it would have been a violation.

**The one number marks cannot support stays absent.** Marks judge *raised* events, so they
support **precision**. A missing alarm cannot be marked, so misses are under-counted by an unknown
amount: the export sets `false_alerts_per_hour: null` with the reason attached, and a test asserts
that field is null in every bucket.

### 6.3 Why "detection gates classification" is a rule and not a slogan

Two independent measurements forced it.

- The KTH baseline is **confidently wrong on empty sky**: 91 % of 300 target-free noise segments
  are called `drone` at mean confidence 0.83. It is a two-class model with no reject option.
- The visual classifier on real sky clutter: **8.2 % (39/475)** of cloud crops survive as named
  objects at median confidence 0.62, **none ≥ 0.9**, median top-1 margin 0.43 and **0.0 % below
  0.10** — so an abstention margin would have withheld *no* name. They are confidently-enough
  wrong, not ambiguous.

On the radar side the gate is in place: a tentative track is never forecast and never alarms.

---

## 7. What is not built, and is therefore not claimed

- **The micro-Doppler simulator** (`src/airews/microdoppler/` is empty). Consequence: Track S's
  synthetic-only and mixed arms, the sim-to-real experiment, and the confusion surrogate do not
  exist. This is the largest single gap and it is why SC3 has one arm.
- **IMM** — SC2's comparison baseline. Reported as "not run" (ADR-006 §4c).
- **The plot-level sensor shortcut** (`src/airews/sensor/` is empty), so the frame-versus-shortcut
  question is unanswered.
- **Scenario families S5–S8**: no approach-and-abort hard negatives, no flocks, no degraded
  sensing.
- **Class-aware risk and class-aware tracking** (Step 6). The radar tab now *names* its targets
  (§4.7), but the alarm does not consult the name: a bird can still raise it, and that is
  asserted by a test rather than intended.
- **H4**, the bird-strike advisory, in even its minimal form.
- **Conformal calibration** (SC4's second half).
- **Hand labels for SC8**, benign empty-sky footage, and labelled close-range quadcopter footage.
- **The MP4 demo backup** (SC6's fallback) has no UI path.
- **An independent review of most of the code.** The review round covered eight tasks; the Step 1
  and Step 3 radar chain, the video sprint and all Phase C/D/E work — including the runs behind
  SC7 and SC2 — were never reviewed by a second party. Detail in §9.6.
- **The border fix for `imgproc/morphology.py`** (F-12-07). The defect is measured, pinned by a
  strict xfail and disclosed in §4.1; it is not repaired, and `tdoppler.py`'s pad-and-crop is not
  a drop-in template (its pad of 2 is itself insufficient; 4 is needed).

---

## 8. Kill criteria — three fired, and each is a documented outcome

| Criterion | Outcome |
|---|---|
| Deep classifier must beat handcrafted features under the SNR sweep | **Fired.** The KTH CNN wins on clean validation (+0.043, an upper bound) and loses at every noise level with ECE collapsing to 0.72. Handcrafted features ship; no CNN weights exported. |
| Learned visual classifier must beat the strong classical baseline | **Fired for v1** (0.5413 against 0.5406) and cleared by v2 (0.9126). **But v1's margin of 0.0007 sits inside a 0.0004 nuisance shift visible in the task's own logs**, the classical baseline was unconverged, unscaled and trained on 7,999 of 31,450 crops with its `ConvergenceWarning` absent from the report, and **rule 9's OOD leg never ran**. So +0.372 is an **upper bound**, by exactly the standard applied to the KTH CNN. |
| Video front end fails on most test videos | **Not fired**, but partially true: the fixed-camera path works and the close-range quadcopter case does not. Kept with the limitation named. |

Dropping a model is recorded here as a **successful, documented outcome**, which is what the
project's own rules require.

---

## 9. Honest-practice record

Things this project did that are worth more than any single number, and the mistakes that forced
each one:

1. **Pre-registration before every experiment, and the predictions are scored whether they
   hold or not.** Early examples that **failed**: the 5 Hz false-alert rate was predicted to rise
   and fell 2–6×; the finer grid was predicted to reach recall ≥ 0.75 at ≤ 1 fa/h and reached
   0.714; the CNN was expected not to matter and won on clean data only.

   The radar-classifier and generator work of 2026-12-05 recorded **24 numbered predictions
   across five pre-registrations**: **14 held, 7 failed, 2 were never run** (a shuffle control
   that the shipped arm made meaningless, and one that needs a measurement nobody has taken) and
   1 was still running when this was written. The seven failures are each scored in their own
   results file, and the pattern in them is worth more than the count: **every prediction about
   a statistic's behaviour held, and the ones about physics and about analogy failed** — "the
   false-alert rate will rise when fast strong targets enter the traffic" (it did not move at
   all), and "a helicopter will separate like a bird does, on the same 5 dB of RCS" (F1 0.176,
   because the helicopter's speed band is where a broken tracker puts drones).
2. **A frozen result file is never hand-edited.** When a 300-frame SC7 run failed its binary
   test, it stayed in `final.json` and the larger sample went to a separate file.
3. **Quarantine, never delete.** A test recording (KTH #3) was read before the split existed; its
   row is marked `use_as_evidence: false` rather than removed, and the affected metric is
   reported **twice** — over all 14 test recordings and over the 13 without it.
4. **Rounding is a reporting error.** "0.000 false plots/frame" in a draft was a rounded 1.667e-5;
   the true figure is **1 false plot in 60,000 frames** and the correction is in the file.
5. **A grid is refined only by a new pre-registered experiment**, never by re-reading an old
   curve — and the refinement stopped the moment the grid became finer than the data could
   resolve (0.025 and 0.027 give identical numbers), which is recorded as the reason no third
   grid was run.
6. **An independent review round** (`docs/reviews/`, 1,815 lines over five tasks) reproduced every
   headline number from the raw cache. **No headline number was overturned**; several claims were
   corrected, all in the conservative direction, and the corrections are in the files.
   **What that round did not cover, stated because the paragraph above invites the opposite
   reading:** nine review documents exist, for contracts v0.2 and for eight tasks (T-0-01,
   T-0-02c, T-0-03, T-6-10, T-6-11, T-6-12, T-6-13, T-6-21). **Everything else merged carries no
   independent review** — the radar frame renderer and CFAR chain (T-1-\*), the tracker, CV
   forecaster and risk engine (T-3-\*), the video sprint (T-5-\*), T-6-01/02, T-6-20, and **all
   Phase C/D/E work, which the lead both built and measured**: E1 and its SC7 follow-up, the
   operating-point freeze, detector v1–v3, the marks panel and both demo tabs. So the two
   headline results of this report, **SC7 and SC2, were never reproduced by a second party**;
   their checks are the builder's own tests, the planted-bug drill and pre-registration. Reviewing
   the backlog was Phase E gate debt and was not paid.
7. **A missing licence row was treated as a gate blocker.** The project's only real radar data —
   CC BY 4.0 with *mandatory* attribution — was absent from `docs/LICENSES.md` from download day
   until 2026-12-05, although the attribution existed in three other places. That is exactly how
   such a gap survives, and it is now closed.

---

## 10. Compliance and data terms

Radar detection and tracking is dual-use (Wassenaar, EU 2021/821); this work keeps to published
civilian concepts and public data, and contains **no engagement, targeting or neutralisation
logic** — the architecture has no such component and adding one is prohibited by the project's
own rules.

- **KTH 77 GHz** (Zenodo 10.5281/zenodo.5511912 v1.0, md5 `5d4f212f27811a0b86049701894e1d46`):
  **CC BY 4.0, attribution required.** Cite A. Karlsson, M. Jansson, M. Hämäläinen,
  *Model-Aided Drone Classification Using Convolutional Neural Networks*, IEEE RadarConf22.
- **Halmstad drone-detection dataset** v1.0.0: CC0-1.0 per the archive's `LICENSE`; the Zenodo
  licence field says "Other (Open)" and that discrepancy is recorded.
- **AOD-4**: CC BY 4.0 on the record page, with the recorded caveat that it was compiled from
  third-party sources whose upstream rights could not be verified.
- **Owner-supplied clips**: **not cleared, provenance unknown**, local course use only.
- **Models trained on AOD-4 or the owner's clips are for local course use only** and must carry
  the words *"local course submission, not cleared for publication"*. The repository is public,
  so the standing requirement is that `models/` stays git-ignored and untracked — no weight file
  has ever been tracked or pushed, and **any future commit of a model artefact publishes it**.

Full table: `docs/LICENSES.md`. Per-dataset detail: `docs/data_cards/`.

---

## 11. Recommendation

The project delivers a **working, measured, reproducible early-warning pipeline** whose
image-processing core is validated where it matters: the CFAR's false-alarm rate matches its
nominal value on 86.4 million cells, morphology is shown to remove every false plot, and the
real-data classifier reaches 0.9343 segment macro-F1 with a 1.000 recording-level score, ECE
0.0206 and a clean shuffle control.

It does **not** deliver its headline criterion. **SC2's lead leg fails, and the reason is
understood rather than merely observed:** a constant-velocity forecast cannot localise a target
inside a 60 m cylinder 20 seconds ahead, and a class-agnostic chain treats every bird as a
candidate drone. The two named fixes — a motion model better than CV, and class-aware risk — are
Steps 3 and 6 of the original plan and were not reached.

The most useful single sentence for a reader deciding what to trust: **every number here is
reproducible from a seed and a config hash, each shortfall names the component that is missing,
and no claim of field performance is made anywhere.**

---

## Appendix A — Evidence index

| Topic | Directory / file |
|---|---|
| H1 lead time, frozen operating point | `experiments/E1-radar-heli/` (4 classes, shipped); `experiments/E1-radar-5hz-fine/` (3 classes, superseded) |
| The fourth entity class and its cost | `docs/decisions/ADR-011-helicopter-entity-class.md`, `experiments/E1-radar-heli/`, `experiments/E-radar-class-heli/` |
| 2 Hz → 5 Hz rate change | `experiments/E1-radar-5hz/RESULTS.md` |
| SC7, 1,200-frame follow-up | `experiments/E1/sc7_followup.json` |
| First end-to-end E1 run | `experiments/E1/` |
| KTH classifier (shipped) | `experiments/E4-kth-baseline-v1/`, `docs/reports/kth-step1k-classifier.md` |
| KTH CNN (dropped) | `experiments/E4-kth-cnn-v1/` |
| KTH frozen split | `src/airews/data/manifests/kth_split_v1.json`, `experiments/E4-kth-split-v1/` |
| Time-Doppler image chain | `experiments/E-tdoppler-v1/` |
| Detector v1 / v2 / v3 | `experiments/E-detector-v1..v3/`, `experiments/E-detector-v3/RESULTS.md` |
| Detector v4 (pre-registered, not run) | `experiments/E-detector-v4/PREREGISTRATION.md` |
| Visual classifier v2 | `experiments/E-visual-v2/`, `docs/reports/visual-classifier-v2.md` |
| Appearance-confirmation gate | `experiments/E-appearance-gate-v1.json` |
| Radar track classifier | `experiments/E-radar-class-v1/` (`RESULTS.md`, run 1), `experiments/E-radar-class-v1-demoset/` (the demo's geometry), `configs/radar/demo_class_model.json` |
| Operator marks → labels | `experiments/E-marks/marks_to_labels.py` |
| Drone-confusion diagnosis | `docs/reports/detector-drone-confusion.md` |
| Independent reviews (all nine; nothing else was reviewed — §9.6) | `docs/reviews/contracts-v0.2.md`, `T-0-01.md`, `T-0-02c.md`, `T-0-03.md`, `T-6-10.md`, `T-6-11.md`, `T-6-12.md`, `T-6-13.md`, `T-6-21.md` |
| Known limits, one line each | `docs/SCOPE-FENCE.md` |
| Decisions | `docs/decisions/ADR-001` … `ADR-010` |
| Licences | `docs/LICENSES.md` |

## Appendix B — Reproducing the results

```bash
make test                 # 819 passed, 4 xfailed
make lint                 # green
make setup-demo           # once: installs the torch CPU extra
make demo                 # backend; the browser page has both tabs

python -m airews.eval.e1 --scan-hz 5 --exp-id <ID> --set-id P2-radar-centre-v1 \
    --volume-center 0 0 --out experiments/<ID>/final.json
python experiments/E1-radar-5hz/freeze_operating_point.py --final experiments/<ID>/final.json
```

Real data is not redistributed: `data/` and `models/` are git-ignored. The KTH `.mat` must be
downloaded from Zenodo and its md5 checked against the data card before the per-recording cache
is built.
