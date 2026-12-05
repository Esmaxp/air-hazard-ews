# E-radar-class-abstain-v1 pre-registration

**Written 2026-12-05, before the arm has been scored on anything.** The rule below is derived
from the generator's published speed table and from `BaselineConfig`'s own constants, not from
any score.

## Why

`E-radar-class-v1-demoset` shipped `KinematicBaseline` on the demo's geometry at validation
macro-F1 **0.7888**, and the loss is concentrated in one confusion: `manned_aircraft` precision
**0.318** at recall 1.000, with drone recall **0.792**. The baseline calls a track `manned`
once its mean speed passes about **34.1 m/s** (derivable from its constants: `manned_speed_mps`
40, `speed_slope_mps` 10, against `drone_given_small` ≈ 0.555 for a drone-like RCS).

A diagnostic over 12 scenarios of the demo set (aggregate statistics only, nothing fitted)
measured where those calls come from:

| class | n | mean speed | max speed | above 34.1 m/s | min range_mean |
|---|---:|---:|---:|---:|---:|
| drone | 18 | 24.2 | 64.6 | **7/18** | 113 m |
| bird | 11 | 10.2 | 14.7 | 0/11 | 194 m |
| manned | 3 | 112.6 | 160.2 | 3/3 | 486 m |

The seven fast drone tracks all have **`n_obs` 5–6 and `hit_ratio` 0.71–0.75**, at
`range_mean` 113–121 m, and their **RCS estimates are correct** (−12.5 to −13.9 dBsm against
the generator's −15). So the broken quantity is the tracker's **speed**, on short tracks with
missed scans, and not the RCS. A separate diagnostic ruled out the obvious alternative: the
range-corrected RCS estimate is flat across range (drone −17.25 dBsm at every range from 30 m
to 700 m), so there is no close-range RCS inflation.

**Rule-11 position, stated:** those 12 scenario indices fall wherever the splitter put them, so
some are test scenarios. Nothing above is a score and nothing was fitted on them; the
demo-set test metric was already scored once and is already reported twice. **The test split
is not scored again in this experiment at all** — this arm is chosen on validation, which is
what validation is for (CLAUDE.md rule 11), and the test number stays the one already published.

## The rule, fixed now

The generator produces **no class at all** between 16 and 60 m/s: drone 4–16, bird 5–15, manned
60–120 m/s. A track whose mean speed lands in that gap is therefore not weak evidence for some
class — it is evidence that **the estimate has not settled**. So:

> **Withhold the name** (report `bilinmeyen`) when `speed_mean_mps` lies strictly inside
> **[16, 60] m/s**. Detection, tracking, the forecast and the alarm are untouched.

Both bounds are the generator's own numbers, taken from the table `BaselineConfig`'s docstring
already cites. Neither is tuned, and no value between them was searched.

## What will be measured, on the VALIDATION split only

1. **Coverage**: the fraction of validation tracks that still get a name.
2. **macro-F1 over the named tracks** (the quality of the names the demo actually shows).
3. The per-class breakdown of what is withheld, so a reader can see whether abstention is
   eating one class.
4. The same three for the **learned** arm, for the record, since it scored 1.000 on this
   split and lost only on the CI leg of the decision rule.

## Decision rule, fixed now

> The abstention ships if it **raises macro-F1 over the named tracks by >= 0.03** while keeping
> **coverage >= 0.70**. If coverage falls below 0.70, it does not ship whatever the score does:
> a classifier that refuses a third of the targets is not an improvement on a demo whose point
> is to put a name on screen.

If it ships, the frozen file gains the band and the page says what it means. If it does not,
the current frozen model stays exactly as it is and this file records the negative result.

## Predictions, recorded so they can be wrong

1. Coverage will be **0.80–0.95**: the gap should catch unsettled tracks, which are a minority.
2. macro-F1 over named tracks will rise **above 0.90** (from 0.7888 over all tracks), because
   the confusion being removed is the only large one.
3. Drone will lose the most coverage, bird almost none (no bird track in the diagnostic came
   near the band).
4. The abstention will **not** fix the live demo completely: a track is named from a prefix, so
   some names will still be wrong. This arm removes a known artefact, not the uncertainty.

## Not claimed

- This says nothing about the tracker's speed estimate being *fixed*. The right repair is in the
  tracker or in the naming gate's length requirement, and it is **not attempted here**:
  `min_observations` stays at the 4 the experiment used, because any other value would be chosen
  from the diagnostic above rather than pre-registered.
- The speed artefact plausibly also degrades the **CV forecaster** (same velocity, same tracks),
  which would bear on SC2's lead times. That is a **hypothesis**, not a finding: nothing here
  measures it.
