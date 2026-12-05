# E-radar-class-abstain-v1 — results: the abstention does NOT ship

> **Superseded 2026-12-05 by ADR-011.** This arm withheld a name when a track's mean speed fell
> in **16–60 m/s**, and its whole justification was that *the generator produces no class
> there*. The owner then asked for a helicopter class, and the generator now puts one at
> **25–75 m/s**, so the band is no longer empty and the rule's premise is false. The arm did not
> ship, so nothing downstream rests on it; it is **not re-run**. What survives is the
> measurement it produced, which ADR-011 and the four-class pre-registration both cite: 41.7%
> of drone tracks carry a mean speed outside the whole range the generator gives a drone.

Pre-registration: `PREREGISTRATION.md` in this folder, written before the arm was scored on
anything. Raw: `final.json`. The dataset rows are saved as `dataset_rows.json.gz` so the next
question about this split costs no 10-minute rebuild. **The test split was not scored here at
all**; the arm was judged on validation, which is what validation is for.

**One sentence:** withholding the name when a track's mean speed lands in the generator's empty
16–60 m/s band improves the names it still gives (**macro-F1 0.7888 → 0.8316, +0.0428**) but
refuses **a third of all targets and 41.7% of drone tracks**, so by the rule fixed in advance it
does not ship — and the coverage it had to pay is a bigger finding than the gain.

## The decision, by the rule fixed in advance

> ships if macro-F1 over NAMED tracks rises by >= 0.03 **and** coverage stays >= 0.70

| quantity | value | leg |
|---|---:|---|
| macro-F1, all 93 validation tracks | 0.7888 | — |
| macro-F1, the 62 named tracks | **0.8316** | gain **+0.0428** >= 0.03 ✔ |
| coverage | **0.667** (62/93) | 0.667 < 0.70 ✘ |

**Does not ship.** `configs/radar/demo_class_model.json` is unchanged and the demo keeps naming
every track that has 4 observations, with its confidence shown.

## What is withheld, by class

| class | withheld |
|---|---:|
| drone | **41.7%** |
| manned_aircraft | 14.3% |
| bird | **0.0%** |

## The four predictions, and the three that were wrong

| Prediction | Outcome |
|---|---|
| 1. Coverage will be 0.80–0.95 | **Wrong.** 0.667 — below even the floor the same document set for shipping. The band catches far more than "a minority of unsettled tracks". |
| 2. macro-F1 over named tracks will rise above 0.90 | **Wrong.** 0.8316. The confusion removed is real but it is not the only one. |
| 3. Drone loses the most coverage, bird almost none | **Right**, and more sharply than expected: drone 41.7%, bird exactly 0.0%. |
| 4. It will not fix the live demo completely | Untested here (this arm scores whole tracks, not the prefixes the demo names from). |

## Why the negative result is the useful part

The coverage figure is a measurement of **the tracker**, not of the classifier: **41.7% of drone
tracks in this validation split carry a mean speed estimate outside the whole range the
generator ever gives a drone** (4–16 m/s). The 12-scenario diagnostic in the pre-registration saw
7 of 18 (39%) above the 34.1 m/s line; this is the same effect on a 93-track split, and it means
the speed feature is unreliable for roughly two drone tracks in five.

Three consequences, stated with their status:

1. **For the classifier** — the `manned` confusion is not a threshold problem and cannot be
   fixed by abstention without refusing a third of the targets. The repair belongs in the
   tracker, or in a longer evidence requirement before naming.
2. **For SC2 — a hypothesis, still unmeasured.** The same tracker velocity feeds the CV
   forecaster, so if two drone tracks in five carry a speed that is wrong by a factor of 2–6,
   the forecast cone those tracks produce is wrong too. That is a plausible contributor to the
   lead-time leg of SC2 failing, and **nothing in this project has measured it**. The clean
   experiment is to compare forecast error on tracks inside and outside the band.
3. **For `min_observations`** — the obvious lever (require more than 4 observations before
   naming) is **deliberately not pulled here**, because any value would be chosen from the
   diagnostic above rather than pre-registered. It is the first candidate for a v2 with its own
   pre-registration and its own validation split.

## Owner decision available

The rule's two legs disagree, and the disagreement is a preference, not a fact: better names for
two thirds of targets, or a name for every target with one drone in five called `manned`. The
pre-registered answer is the second (the demo exists to put a name on screen). Flipping it is one
field in the frozen file plus the gate in `airews.classify.radar_online`; it needs no re-run,
because the measurement above is exactly the trade it buys.

## Appendix: the learned arm on this split, and why its CI is wide

For the record, the pre-registration asked for it: the logistic regression scores **1.0000** on
all 93 validation tracks and **1.0000** on the 62 named ones, with a CI of **[0.6667, 1.000]**
in both cases.

That lower bound is a metric artefact, measured rather than assumed: `manned_aircraft` lives in
only **3 of the 30 validation scenarios**, the bootstrap resamples *scenarios*, and over 2,000
resamples **4.1% contain no manned track at all**. `macro_f1` scores a class with no true
positives as 0.0, so a perfect classifier scores exactly 2/3 on those resamples — which is the
2.5th percentile the CI reports.

This is also the leg that stopped the learned arm shipping in `E-radar-class-v1-demoset`, where
its margin was +0.2112. The decision there is not revisited; the defect in the rule is recorded
in that experiment's `RESULTS.md` §1c and is a v2 item with its own pre-registration.

**The abstention does not rescue the baseline's confusion either.** Even over the 62 named
tracks the baseline still reads drone recall **0.810** and `manned` precision **0.429**, so the
band removes part of one confusion, not the confusion.
