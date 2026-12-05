# E-radar-class-heli — results: four classes, and the fourth one is mostly misnamed drones

Run 3 of `../E-radar-class-v1`'s pre-registration, on the four-class generator (ADR-011). The
generator change and both re-runs were pre-registered in `../E1-radar-heli/PREREGISTRATION.md`
before either ran. Raw: `final.json`, unedited.

**One sentence:** the fourth class is separable *in principle* — the learned arm gets helicopter
precision and recall of **1.000** — but the arm the pre-registered rule ships, the rule-based
baseline, reads **helicopter precision 0.100**: nine out of ten tracks it calls a helicopter are
something else, almost all of them drones whose speed the tracker over-estimates.

## 1. What the rule shipped

| | validation macro-F1 | CI95 over scenarios |
|---|---:|---|
| `KinematicBaseline` (shipped) | **0.7148** | [0.4615, 0.8058] |
| Logistic regression | **0.9323** | [0.6464, 0.9760] |

Margin **+0.2175**, far above the +0.03 bar — and the learned arm **still does not ship**,
because the rule's second leg requires its CI lower bound (0.6464) to exceed the baseline's
point estimate (0.7148). It does not. This is the **second** time that leg has decided a run,
and §4 says why it cannot decide one honestly on this split.

**One frozen test run** of the shipped arm: **0.7079** [0.5998, 0.8250], and **0.7066**
excluding the scenarios a diagnostic had seen (2 tracks removed).

## 2. Per class, validation — the whole story is in one row

| class | baseline P | baseline R | baseline F1 | n | learned P | learned R | learned F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| drone | 1.000 | **0.658** | 0.794 | 79 | 1.000 | 0.937 | 0.967 |
| bird | 1.000 | 1.000 | 1.000 | 8 | 0.615 | 1.000 | 0.762 |
| fixed-wing | 0.800 | 1.000 | 0.889 | 4 | 1.000 | 1.000 | 1.000 |
| **helicopter** | **0.100** | 0.750 | **0.176** | **4** | 1.000 | 1.000 | 1.000 |

The baseline's helicopter column contains **4 real helicopters and about 30 impostors**. Drone
recall fell from **0.792** (three classes) to **0.658**, and the tracks it lost are exactly the
ones the helicopter column gained: a drone whose mean speed reads 25–75 m/s is, by the
generator's own table, a helicopter.

**This was predicted before the run** (`../E1-radar-heli/PREREGISTRATION.md`, prediction 6):
41.7% of drone tracks were already measured carrying a mean speed outside the whole 4–16 m/s
range the generator gives a drone, and 16–60 m/s stopped being an empty band the moment a
helicopter class occupied it. The classifier is doing exactly what its table says; **the broken
quantity is the tracker's velocity**, and it has now cost a visible class instead of a hidden
one.

## 3. Dataset

711 tracks over 200 scenarios, **602 trainable** (25 impure, 108 ambiguous, excluded and
counted). Trainable labels: drone 464, bird 56, fixed-wing 54, **helicopter 28**. Split by
`scenario_id`, seed 20261205: **419 train / 95 val / 88 test**.

Note the support: validation holds **8 bird, 4 fixed-wing and 4 helicopter tracks**. Every
per-class number above rests on single digits, and §4 is the consequence.

## 4. The decision rule's second leg cannot work on this split, and that is now measured twice

With four classes and a class living in a handful of scenarios, a bootstrap **over scenarios**
regularly draws a resample containing none of some class. `macro_f1` scores a class with no true
positives as 0.0, so a *perfect* classifier scores 3/4 = 0.75 on such a resample, and lower when
two classes are missing. That is why the learned arm's CI runs down to 0.6464 while its point
estimate is 0.9323 — the lower bound describes the **metric's behaviour on rare classes**, not
the model.

The same mechanism was measured directly on the previous run: `manned_aircraft` lived in 3 of 30
validation scenarios and **4.1% of 2,000 resamples contained none of it**
(`../E-radar-class-v1/RESULTS.md` §1c).

**The decision is not revisited.** Changing a pre-registered rule after seeing how it fired is
what pre-registration exists to prevent, and the rule's *intent* — do not ship a learned model
whose uncertainty overlaps the baseline — is sound. What is broken is the measurement it reads.
The fix needs its own pre-registration and is stated here so it cannot be quietly skipped:

1. score macro-F1 **only over the classes a resample actually contains**, or
2. stratify the split so every class holds enough scenarios to resample, or both.

Until that runs, **"the learned model is better" remains unestablished** — note that on the
*default* scenario set it lost on the margin leg (−0.018), which is no artefact at all.

## 5. The predictions, scored

| Prediction (written before the run) | Outcome |
|---|---|
| 4. Four-class macro-F1 lands 0.60–0.75 | **Right.** 0.7148. |
| 5. Helicopter F1 lands 0.70–0.90 "on RCS alone, by analogy with drone-vs-bird" | **Badly wrong: 0.176.** The analogy ignored that drone-vs-bird is a split between two classes with *correct* speed features, while helicopter sits in the band the tracker's broken speeds land in. |
| 6. Helicopter precision below 0.60; drone recall about 0.79 | **Right about the direction and too optimistic about the size:** precision 0.100, drone recall 0.658. |
| 7. The abstention arm's premise is void | **Right**, and recorded in that experiment's results. |

Predictions 1–3 belong to the E1 run and are scored in `../E1-radar-heli/`.

## 6. What this means for the demo, in one paragraph

The radar tab now shows four names, as the owner asked. Three of them are trustworthy on this
generator (drone P 1.000, bird P/R 1.000, fixed-wing P 0.800/R 1.000) and **the fourth is not**:
if the tab says `helikopter`, the measured probability that it really is one is about **1 in 10**
on validation. That is printed with the model's measured macro-F1 beside the target list, and
ADR-011's "Reverse if" clause names this exact outcome as a reason the owner may prefer to go
back to one honest `manned` class. The alternative that does **not** require reverting is the
v2 of §4: on this evidence the learned arm reads helicopter 1.000/1.000, so the fourth class is
separable by a model this chain can carry — the project simply has not yet earned the right to
ship it.
