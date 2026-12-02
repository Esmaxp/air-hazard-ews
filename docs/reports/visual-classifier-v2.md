# Visual (RGB) classifier v2: retraining on Halmstad + AOD-4

Task **T-6-21** (`classifier-ml`), 2026-12-02. Experiment ID **E-visual-v2**.
Previous model: **E-visual-v1** (T-5-04, config hash `a71373159dc0`, git `89a7afc`).

TBD-SUMMARY

## 0. What this report is and is not

- Every number below is a **validation** number on splits frozen before this task
  (Halmstad `visual_split_v1`, AOD-4 `visual_extra_aod4_split_v1`), both split by source
  group, never by crop.
- **No test split of any dataset was touched** (CLAUDE.md rule 11): not the AOD-4 test
  split, not the Halmstad test split, not the `video_set.md` SC8 test clips.
- The dev-clip section (6) is a **qualitative** check. Those clips have no hand labels
  (SC8 is still open), so it reports class *distributions*, never an accuracy.
- Hardware for every timing: one Windows laptop, 8 logical / 4 physical CPU cores,
  torch 2.15.0+cpu, torchvision 0.29.2+cpu, `torch.set_num_threads(4)`. No GPU.

## 1. Data

Two sources, concatenated per split name (train with train, val with val) by
`airews.classify.visual_data_v2.iter_combined_samples`:

| source | split unit | manifest |
|---|---|---|
| Halmstad visible videos + `video_set.md` cloud clips (`background`) | video | `visual_split_v1` |
| AOD-4 (Mendeley `10.17632/cd5z895tr2.1`, CC BY 4.0) | source group | `visual_extra_aod4_split_v1` |

Crops per split and source (counted from the crop cache, not from a manifest):

| split | source | airplane | background | bird | drone | helicopter | total | groups |
|---|---|---|---|---|---|---|---|---|
| train | halmstad | 1,247 | 6,287 | 1,309 | 2,608 | 1,353 | 12,804 | 196 |
| train | aod4 | 4,616 | 0 | 5,677 | 4,713 | 3,640 | 18,646 | 347 |
| train | **both** | **5,863** | **6,287** | **6,986** | **7,321** | **4,993** | **31,450** | **543** |
| val | halmstad | 319 | 1,521 | 468 | 540 | 315 | 3,163 | 46 |
| val | aod4 | 1,330 | 0 | 1,017 | 719 | 1,215 | 4,281 | 74 |
| val | **both** | **1,649** | **1,521** | **1,485** | **1,259** | **1,530** | **7,444** | **120** |

The Halmstad half is **exactly** the data `E-visual-v1` was trained and validated on
(`frame_step=10`, 1 Halmstad negative + 2 cloud crops per frame; the per-class counts above
match `models/visual_classifier_v1.metrics.json` crop for crop). So "v1 vs v2" differs only
by the added AOD-4 crops and the recipe, not by Halmstad frame density.

### 1.1 Contamination guards (T-6-20 findings) -- all left on

AOD-4 physically re-exports 4,942 Halmstad frames, 1,593 of them from videos in our frozen
Halmstad val/test splits. **No run reported here switched a guard off**: every AOD-4 load
used `families=DEFAULT_FAMILIES` (the `halmstad_like` family excluded),
`exclude_halmstad_valtest=True` and `exclude_video_set_clips=True`.
`visual_data_v2._check_guards` *refuses* to load with any guard off unless the caller passes
`contaminated=True`, and no run in this task did. A deliberate contamination experiment was
**not** run: it would have cost a full training run and could not have appeared in any
headline figure anyway.

Two independent audits ran before training:

- `visual_data_v2.assert_no_source_group_overlap()` ->
  `{halmstad_entries: 289, aod4_groups: 680, aod4_groups_in_guarded_families: 185, total_keys: 969}`;
  no group in two splits, no group-name collision across sources, and the 185 AOD-4 groups
  that trace to a Halmstad video all sit in a guarded family.
- `visual_trainer_v2.assert_disjoint_groups` runs inside **every** training call on the
  actual `(source, group)` pairs of that run's train and val sets.

### 1.2 Reproducibility bug found and fixed

`visual_trainer.load_crops` (v1) derived the background-crop RNG seed with the builtin
`hash(split)`, which PEP 456 randomizes per process. The *background* crops of a v1 run were
therefore not reproducible from the seed alone (CLAUDE.md rule 5, SC1); target crops always
were. `visual_data_v2.split_seed` now uses `zlib.crc32`, pinned by
`test_classify_visual_v2.py::TestSplitSeed`. The crop cache used for every number in this
report was rebuilt after the fix, so it is reproducible from
`(seed=42, halmstad_frame_step=10, cache side 128 px)` plus the two pinned archives.

### 1.3 Bird-crop audit (the specific thing T-6-20 could not vouch for)

T-6-20 open issue 4 warned that the AOD-4 bird crops were never reviewed image by image for
the "dark silhouette against bright sky" case. 60 random train bird crops per source were
rendered as a montage and looked at (`audit_bird_<source>_train.png`,
`scripts/train_visual_classifier_v2.py audit-birds`):

| statistic (train bird crops) | halmstad | aod4 |
|---|---|---|
| crops | 1,309 | 5,677 |
| source groups | 35 | 298 |
| mean luminance | 141.4 | 158.2 |
| share of crops with mean luminance > 170 | 0.000 | 0.483 |
| mean within-crop luminance std | 5.0 | 31.9 |

What the images show:

- **Halmstad birds are a few dark pixels on a near-uniform blue sky.** A within-crop
  luminance std of 5.0 means there is almost no structure in the crop at all: the bird is
  typically 5-20 px wide inside a 96 px crop. No crop is backlit-bright.
- **AOD-4 birds are what this task needed**: mostly large, dark, backlit silhouettes
  against bright sky, with visible wing shape, from hundreds of different cameras. Almost
  half the crops are bright-sky scenes.
- Honest caveats from looking at them: roughly a third of the AOD-4 bird crops carry
  Roboflow's own augmentation baked in (heavy blur, salt-and-pepper noise, hue shifts to
  orange/blue, rotation with padded corners), and a handful are not sky scenes at all
  (a bird standing on a rock, birds against trees or snow). Labels were not audited; a few
  crops contain several birds.

This also explains the v1 failure mechanically. In Halmstad, "target fills the crop and has
structure" is almost a synonym for *helicopter* (see the helicopter montage: large, centred,
well-resolved rotorcraft) while *bird* means "a dot". A real HD bird clip gives the
classifier a large, structured, dark target - Halmstad's helicopter signature.

## 2. Baselines on the combined validation split (ADR-005 §6 kill criterion)

All on the same 7,444 combined validation crops.

| model | accuracy | balanced accuracy | macro-F1 |
|---|---|---|---|
| trivial, always the majority class (`airplane`) | 0.2215 | 0.2000 | 0.0725 |
| trivial, always `drone` (the wording in ADR-005 §6) | 0.1691 | 0.2000 | - |
| handcrafted 68-dim features + RBF SVM (balanced) | 0.5454 | 0.5606 | 0.5406 |
| **v1 CNN** (`E-visual-v1`, MobileNetV2 96 px) | 0.5740 | 0.5656 | **0.5413** |

The SVM was trained on a (source, label)-stratified 7,999-crop subsample of the 31,450
training crops (51 s); features and model are v1's `handcrafted_features` /
`train_handcrafted_baseline`, unchanged.

**This is the headline problem in one line: on the combined validation split the v1 CNN
(macro-F1 0.5413) does not beat the handcrafted baseline (0.5406).** Its advantage over
handcrafted features, measured in T-5-04, existed only on Halmstad-shaped data.

## 3. The old model, re-measured

`models/visual_classifier_v1.pth` (= the former `visual_classifier.pth`, `E-visual-v1`,
config hash `a71373159dc0`) evaluated on the new crop cache, 96 px, CPU latency 11.02 ms/crop
(T-5-04 reported 13.35 ms on a busier machine; all latencies in this report are measured the
same way, batch size 1, 10 warm-up + 50 timed forwards).

Combined validation (7,444 crops): accuracy 0.5740, balanced accuracy 0.5656, macro-F1 0.5413.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| airplane | 0.4946 | 0.5294 | 0.5114 | 1,649 |
| background | 0.6474 | 0.9849 | 0.7812 | 1,521 |
| bird | 0.7461 | **0.2593** | 0.3848 | 1,485 |
| drone | 0.4812 | 0.3550 | 0.4086 | 1,259 |
| helicopter | 0.5573 | 0.6993 | 0.6203 | 1,530 |

Confusion matrix, rows = true, columns = predicted (airplane / background / bird / drone / helicopter):

| true \ pred | airplane | background | bird | drone | helicopter |
|---|---|---|---|---|---|
| airplane | 873 | 40 | 55 | 98 | 583 |
| background | 5 | 1498 | 2 | 15 | 1 |
| bird | 476 | 143 | **385** | 269 | 212 |
| drone | 301 | 409 | 48 | 447 | 54 |
| helicopter | 110 | 224 | 26 | 100 | 1070 |

Split by source, the picture is unambiguous:

| subset | accuracy | balanced accuracy | macro-F1 | bird recall |
|---|---|---|---|---|
| Halmstad val only (3,163 crops) | 0.8463 | 0.7602 | 0.7719 | 0.7009 |
| AOD-4 val only (4,281 crops) | 0.3728 | 0.2562 | 0.2391 | **0.0560** |

The Halmstad-only row reproduces T-5-04's published numbers (macro-F1 0.7771, bird recall
0.7051) to within 0.005; the small difference is the 128 px crop cache plus the re-seeded
background crops (§1.2). On AOD-4 validation the same weights recover **5.6%** of birds: of
1,017 bird crops, 467 are called `airplane` and 200 `helicopter`. The model did not learn
"bird", it learned "a dot on Halmstad's sky".

## 4. Ablation: which recipe change helped

### 4.1 How the ablation was run (and its honest limits)

CPU-only training of this dataset costs about 45 crops/s, i.e. ~11 min per 31,450-crop epoch,
so a full-data grid was not affordable. Every ablation cell therefore shares one **fixed
budget**: a (source, label)-stratified **5,000-crop** training subsample, **5 epochs**, no
early stopping, **seed 42**, scored on a fixed (source, label)-stratified **3,000-crop**
subsample of the combined validation split (seed `VAL_SUBSAMPLE_SEED = 12345`, identical
crops in every cell).

Consequences, stated plainly:

- Ablation numbers are **not** comparable to the final numbers in §5 (6x less training data,
  fewer epochs, a different validation subsample). They are only comparable **to each other**.
- Because the budget is fixed, the `sources` rows measure the effect of the AOD-4 crops on
  the training *distribution*, not the effect of training-set *volume*. The volume effect is
  in §5.
- For the same reason every cell is under-trained; the ranking, not the level, is the result.

For reference on the same 3,002-crop validation subsample, the **old model**
(`E-visual-v1`) scores macro-F1 **0.5412**, balanced accuracy 0.5669, accuracy 0.5753,
bird recall **0.2487**, helicopter precision 0.5492 - i.e. essentially the same as on the
full split (§3), so the subsample is not distorting the comparison.

### 4.2 Results

| cell | what it changes vs the row above it | macro-F1 | balanced acc. | accuracy | bird recall | helicopter precision | train s |
|---|---|---|---|---|---|---|---|
| A1 | v1 recipe, **Halmstad only** (v1's own setting at this budget) | 0.4622 | 0.4919 | 0.4990 | **0.2204** | 0.3860 | 597 |
| A0 | v1 recipe, **+ AOD-4 crops** | 0.6720 | 0.6763 | 0.6736 | **0.8381** | 0.6068 | 516 |
| A2 | **+ strong augmentation** (RandomResizedCrop, 20 deg rotation, strong jitter, RandomGrayscale, Gaussian blur, perspective, random erasing) + cosine LR + label smoothing 0.05 + lr 3e-4 + select on val macro-F1 | **0.8644** | 0.8634 | 0.8664 | 0.8948 | 0.8975 | 561 |
| A3 | + `SilhouetteOnSky` augmentation (p=0.25) | 0.8417 | 0.8411 | 0.8424 | 0.8948 | 0.8344 | 529 |
| A4 | A3 but class-balanced sampler instead of inverse-frequency class weights | 0.8405 | 0.8411 | 0.8421 | 0.8948 | 0.7846 | 576 |
| A9 | label-shuffle control on the A3 recipe (4 epochs) | 0.2267 | 0.2328 | 0.2249 | 0.1586 | 0.0873 | 554 |

Chance level for 5 classes is 0.2000. The label-shuffle control lands at balanced accuracy
**0.2328** and macro-F1 0.2267, i.e. at chance, so the real models are learning class
structure and not memorising the crop cache. (`v1` by comparison is at 0.5412 macro-F1 on
these crops, and the best v2 cell at 0.8644.)

`cpu_latency_ms` is also reported per cell in the JSON but is **not** usable from the
ablation stage: those measurements were taken while other runs were competing for the same
cores (values between 9.2 and 19.9 ms for identical architectures). The latency numbers used
in this report are the dedicated measurements in §5.3.

Reading it:

- **Adding AOD-4 is the single biggest win and it is specifically a bird win.** Same recipe,
  same budget, only the data distribution changes: macro-F1 +0.21 and **bird recall
  0.2204 -> 0.8381**. A1 also reproduces the deployed model's failure mode from scratch
  (bird recall 0.22 vs the real v1's 0.2593 on the full combined split), which is good
  evidence that the cause was the data and not an accident of the v1 run.
- **The stronger recipe is the second biggest win**: +0.19 macro-F1 over the v1 recipe on the
  same data. This bundle was not decomposed further (budget); it is one cell, not five.
- **The silhouette augmentation did not help on validation**: -0.023 macro-F1 against A2,
  with identical bird recall and clearly worse helicopter precision (0.834 vs 0.898). Its
  target was the *video* domain gap, which validation cannot measure - see §6 for what it
  did there. On validation alone it is a negative result.
- **The balanced sampler did not help either**: -0.001 against inverse-frequency class
  weights, i.e. a wash. T-6-20's warning that "volume alone will not fix the helicopter
  bias" is confirmed in the sense that *balance* was not the lever; the lever was the
  *distribution* of the crops (A1 -> A0) and the augmentation strength (A0 -> A2).

### 4.3 Ablation cells that were NOT run, and why

| cell | not run because |
|---|---|
| A5 no class balancing at all | CPU budget; A4 already shows the balance knob is worth ~0.001, so the third variant was the least informative cell. |
| A6 input 128 px instead of 96 px | TBD-A6 |
| A7 `resnet18` instead of `mobilenet_v2` | TBD-A7 |
| A8 AOD-4 only (+ Halmstad background) | CPU budget; A1/A0 already bracket the data question from the other side. |
| a deliberately contaminated run (`families=ALL_FAMILIES`) | Would cost a full run and could not enter any headline figure; the guards are instead asserted by unit tests (§1.1). |

## 5. The new model

Recipe chosen **on validation** from §4.2 (cell A2), trained on the **full** 31,450 training
crops. Config hash **`e182343cd785`**, experiment ID `E-visual-v2`, run id `final_seed42`.

```
backbone mobilenet_v2 | input 96 px | batch 32 | AdamW lr 3e-4, weight decay 1e-4
augmentation "strong" | balance "class_weights" (inverse frequency, cap 10x)
schedule cosine with 1 head-only warm-up epoch | label smoothing 0.05
epochs 6 (patience 6) | select on val macro-F1 -> best epoch 5 | seed 42 | CPU only
```

Training cost 6,969 s (1 h 56 min) on 4 CPU threads. Per-epoch validation macro-F1:
0.6440, 0.8559, 0.8667, 0.8894, **0.9126**, 0.9013 (epoch 6 was worse, so epoch 5's weights
are the ones shipped).

### 5.1 Old vs new, per class, on the full combined validation split (7,444 crops)

| | v1 (`E-visual-v1`) | v2 (`E-visual-v2`) | change |
|---|---|---|---|
| accuracy | 0.5740 | **0.9138** | +0.3398 |
| balanced accuracy | 0.5656 | **0.9123** | +0.3467 |
| macro-F1 | 0.5413 | **0.9126** | +0.3713 |

| class | v1 P | v1 R | v1 F1 | v2 P | v2 R | v2 F1 | support |
|---|---|---|---|---|---|---|---|
| airplane | 0.4946 | 0.5294 | 0.5114 | 0.8730 | 0.9005 | 0.8866 | 1,649 |
| background | 0.6474 | 0.9849 | 0.7812 | 0.9908 | 0.9921 | 0.9915 | 1,521 |
| bird | 0.7461 | **0.2593** | 0.3848 | 0.8868 | **0.9232** | 0.9047 | 1,485 |
| drone | 0.4812 | 0.3550 | 0.4086 | 0.8659 | 0.8618 | 0.8639 | 1,259 |
| helicopter | 0.5573 | 0.6993 | 0.6203 | 0.9514 | 0.8837 | 0.9163 | 1,530 |

v2 confusion matrix, rows = true, columns = predicted:

| true \ pred | airplane | background | bird | drone | helicopter |
|---|---|---|---|---|---|
| airplane | 1485 | 0 | 75 | 30 | 59 |
| background | 4 | 1509 | 5 | 3 | 0 |
| bird | 11 | 1 | **1371** | 95 | 7 |
| drone | 90 | 8 | 73 | 1085 | 3 |
| helicopter | 111 | 5 | 22 | 40 | 1352 |

(v1's matrix is in §3. The row to compare is `bird`: 385/1485 correct for v1, 1371/1485 for
v2, and v1's 212 birds-called-helicopter drop to 7.)

### 5.2 Per source, so the Halmstad side is not hidden by the AOD-4 side

| subset | metric | v1 | v2 |
|---|---|---|---|
| Halmstad val (3,163) | macro-F1 | 0.7719 | **0.8943** |
| Halmstad val | balanced accuracy | 0.7602 | **0.8920** |
| Halmstad val | **bird recall** | **0.7009** | **0.7799** |
| Halmstad val | helicopter precision | 0.9289 | 0.9649 |
| AOD-4 val (4,281) | macro-F1 over the 4 present classes | 0.2989 | **0.9027** |
| AOD-4 val | **bird recall** | **0.0560** | **0.9892** |

The task card asked for bird recall next to v1's 0.705: on the **Halmstad** validation
videos, the directly comparable subset, it rises **0.7009 -> 0.7799**. v2 is therefore not a
trade of Halmstad accuracy for AOD-4 accuracy: it is better on both halves. (The AOD-4 rows
quote a 4-class macro-F1 because that split has no `background` crops at all, so a 5-class
macro average would divide by a class with zero support; the 5-class figures are 0.2391 and
0.7221 and are not comparable to anything else in this report.)

### 5.3 CPU latency per crop

Measured on an otherwise idle machine, batch size 1, 10 warm-up + 50 timed forwards, the same
way for both models (`visual_trainer.measure_cpu_latency`):

TBD-LATENCY

### 5.4 Seeds

TBD-SEEDS

## 6. Dev-clip check (qualitative -- NOT an accuracy claim)

Only the three **dev** clips of `docs/data_cards/video_set.md` were used; the script refuses
any other clip id. The SC8 test clips and instructor videos were not opened.

Method: the front end ran **once per clip** with the visual classifier and the ADR-007
appearance detector both switched off, so the detection boxes do not depend on any model
under test. Every detection crop was taken with the production geometry
(`crop_context=1.5`, `crop_min_side_px=32`) and stored; both checkpoints were then run over
that one crop set with the production decision rule (top class; `background` or
confidence < 0.5 -> rejected). `frame_stride=5`, at most 400 processed frames per clip.

### 6.1 What the detector actually boxes on these clips

This matters, because it bounds what the class distribution can mean. Montages of the
collected crops were inspected:

- **`4457089` (bird, 2,975 crops from 124 frames)**: dusk cityscape. The real birds are
  large, dark, backlit silhouettes - exactly the target case. But a large share of the crops
  are **wind-moving tree foliage, rooflines and branches**, not birds. A *correct* classifier
  would therefore not return 100% bird; it would return a mix of bird and rejected.
- **`4446375` (drone, 239 crops from 32 frames)**: clean blue sky. Only roughly 40% of the
  crops contain the drone; the rest are empty sky and cloud patches.
- **`9623271` (passenger, 141 crops from 38 frames)**: bright sky with a dark airliner
  silhouette, plus many crops of **thin dark power lines / cables** crossing the frame.

### 6.2 Class distribution, old vs new, over identical crops

Share of all detection crops (counts in the JSON, `devclip_check.json`):

| clip (expected target) | model | airplane | bird | drone | helicopter | rejected |
|---|---|---|---|---|---|---|
| `4457089` bird, 2,975 crops | v1 | 0.066 | **0.026** | 0.046 | 0.178 | 0.685 |
| | **v2** | 0.074 | **0.329** | 0.142 | 0.060 | 0.396 |
| `4446375` drone, 239 crops | v1 | 0.180 | 0.000 | **0.021** | 0.096 | 0.703 |
| | **v2** | 0.013 | 0.172 | **0.025** | 0.034 | 0.757 |
| `9623271` passenger, 141 crops | v1 | **0.362** | 0.000 | 0.000 | 0.000 | 0.638 |
| | **v2** | **0.206** | 0.305 | 0.000 | 0.000 | 0.489 |

Read honestly, this is **one clear win and two regressions**:

- **Bird clip: the reported failure is fixed.** The bird share goes 2.6% -> 32.9%
  (76 -> 978 crops) and the "everything is a helicopter" share falls 17.8% -> 6.0%
  (530 -> 179 crops). That is the specific symptom T-6-21 was dispatched for.
- **Drone clip: no improvement.** The drone share moves 2.1% -> 2.5% (5 -> 6 crops), i.e.
  nothing. v2 merely swaps v1's "airplane" error (43 crops) for a "bird" error (41 crops).
  Neither model recognises this drone from these crops.
- **Passenger clip: a regression.** v1 called 36% of the crops `airplane` and nothing `bird`;
  v2 calls only 21% `airplane` and **31% `bird`**. Given §6.1, the most likely explanation is
  that v2, now trained on thousands of dark bird silhouettes, maps **thin dark structures on
  bright sky** (the power lines) to `bird`. v2 has traded one bias for another, narrower one.

The common root cause of all three rows is visible in the "rejected" column: between 40% and
76% of what the motion detector boxes on real video is **clutter the `background` class was
never trained on** - foliage, rooftops, cables, empty cloud. Our `background` crops come only
from cloud clips and box-free Halmstad sky. Fixing that needs hard negatives from real video
clutter, which is new data work, not a training-recipe change (see the handoff).

No accuracy, precision or recall is claimed for any of this: these clips have no hand labels.

## 7. Controls

| control | requirement | v1 | v2 | verdict |
|---|---|---|---|---|
| label shuffle (§4.2 cell A9) | balanced accuracy at chance (0.2000) | - | 0.2328 | pass |
| pure uniform noise, 200 crops | not a confident target class | 100% `background`, 0% confident target | 100% `background`, 0% confident target | pass |
| flat grey, 200 crops | as above | 100% `background` | 100% `background` | pass |
| bright-sky gradient, 200 crops | as above | 100% `background` | 100% `background` | pass |
| split audit | no source group in two splits | pass | pass | pass |
| contamination guards | no Halmstad val/test frame in training | n/a (v1 never saw AOD-4) | all three guards on, asserted | pass |

The noise controls are in `noise_check.json`; mean top-class confidence for v2 is 0.92-0.94,
i.e. it is *confidently* background, which is the desired behaviour for the ADR-005 §3
rejection role.

TBD-VERDICT
