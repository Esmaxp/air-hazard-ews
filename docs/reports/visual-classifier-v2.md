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

TBD-ABLATION

TBD-FINAL

TBD-DEVCLIP

TBD-CONTROLS

TBD-VERDICT
