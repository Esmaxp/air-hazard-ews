# E1-radar-heli pre-registration

**Written 2026-12-05, before the run and before any number from the four-class generator
exists.** No threshold, no class model and no report may cite this file as a result.

## Why this run exists

The owner asked (2026-12-05) for the radar tab to name four classes — drone, bird, helicopter,
fixed-wing — and chose that over the alternative of leaving helicopter and aeroplane as one
`manned` class. ADR-011 records the decision and its cost. Adding a class to
`scenario.generate._CLASS_KINEMATICS` **changes every generated scenario**, so two frozen
artefacts stop describing the running system and both must be re-measured:

1. `configs/radar/demo_operating_point.json` — the alarm threshold, frozen from
   `E1-radar-5hz-fine` on the three-class generator. Its measured 0.00 false alerts/h was
   measured on benign traffic that contained no helicopters.
2. `configs/radar/demo_class_model.json` — the classifier, which now has a fourth class.

`ScenarioSetConfig.config_hash()` **cannot see this change** (it hashes the config dataclass,
not the kinematics table), so the guard that would otherwise catch it is the
`generator_physics_hash` added earlier today. This run is launched with that guard about to be
extended to the operating-point file as well, which means **the demo's live radar mode is
refused until this run finishes and is frozen** — the scripted fallback (`source="scenario"`)
and replay keep working. That is the intended behaviour: a threshold that no longer describes
the generator must not be printed next to an alarm.

## What is fixed before the run

- **Generator**: `helicopter` = speed 25–75 m/s, altitude 80–300 m, start range 350–560 m, max
  accel 3.0 m/s², max turn rate 25 °/s; RCS **+5 dBsm**, i.e. 5 dB below fixed-wing, the same
  gap that separates drone from bird. Every number is an `[A]` assumption from published civil
  rotorcraft figures. The speed range **deliberately overlaps** fixed-wing's 60–120 at the top.
- **Where it appears**: the S1 transit pool (now four classes). S2/S3/S4 are unchanged, so H1
  events still come only from drones and the event count per family is unchanged by design.
- **E1 command**: `python -m airews.eval.e1 --scan-hz 5 --exp-id E1-radar-heli --set-id
  P2-radar-centre-v1 --volume-center 0 0`, i.e. identical to the run that produced the current
  frozen point except for the generator.
- **Freezing rule**: unchanged and not re-derived here — among the operating points at ≤ 1.0
  false alert/h, take the one with the largest median lead; if none reaches that rate, take the
  lowest-rate point and record that SC2's rate leg is met nowhere on the grid.
- **Classifier**: `KinematicBaseline` gains a fourth class from the generator's own table and
  nothing is fitted: powered-vs-slow at 20 m/s (the centre of the 16–25 m/s band the generator
  leaves empty) with a slope of 2.5 m/s derived from that band's width; within the powered pair,
  RCS at +7.5 dBsm (the midpoint of +5 and +10) or "faster than 75 m/s" (above which only
  fixed-wing exists), combined with `max()` because either cue alone suffices.
- **The class experiment** re-runs as `E-radar-class-heli` under the *same* pre-registration as
  `E-radar-class-v1` (same seed, same 0.7/0.15/0.15 split in the same key order, same +0.03
  decision bar, same once-only test scoring, same twice-reported test metric).

## Predictions, recorded so they can be wrong

1. **SC7 is unchanged**: the noise-only arm never sees an entity, so Pfa stays within sampling
   noise of 1.0e-4.
2. **The false-alert rate rises.** Benign traffic now contains helicopters: strong targets
   (+5 dBsm) at 25–75 m/s, which the tracker will hold easily and the CV forecaster will throw
   long cones from. I expect the frozen point to land at **0.4–2.0 false alerts/h** against the
   current 0.00, and `p_raise` to be selected **higher** than 0.025.
3. **H1 recall and median lead move little** (±0.05 and ±1.5 s): H1 comes from family S4, which
   is unchanged, and the threshold is re-chosen by the same rule.
4. **Four-class macro-F1 will be lower than the three-class 0.7888** — I predict **0.60–0.75**.
   A fourth class with a 5 dB RCS gap and an overlapping speed range cannot be free.
5. **`helicopter` F1 lands 0.70–0.90** on RCS alone, by analogy with drone-vs-bird (the same
   5 dB gap scored 0.88–1.00 over tracks).
6. **The tracker's broken speed now says "helicopter" instead of "manned".** 41.7% of drone
   tracks were measured carrying a mean speed outside 4–16 m/s, and 16–60 m/s is now
   *helicopter* territory rather than an empty band, so those tracks will be named helicopter
   with high confidence: I predict **helicopter precision below 0.60** and drone recall
   unchanged at about 0.79. If that happens, the honest conclusion is that the fourth class is
   limited by the tracker, not by the classifier.
7. **The abstention arm's premise is now void**: `E-radar-class-abstain-v1` withheld names in
   16–60 m/s *because no class lived there*. One does now. That experiment is not re-run; its
   result is marked superseded.

## Decision rules fixed now

- If SC7's Pfa leaves the CI of nominal, the run is reported as a **failure of the sensor model
  change**, not patched.
- If the four-class macro-F1 falls **below 0.50**, the fourth class is reported as **not
  separable by this chain** and the owner is asked whether to revert to the collapsed `manned`
  class (ADR-011 names reverting as one line in the generator plus a re-freeze).
- The class model ships from the **validation** split as before; the test split is scored once.

## Not claimed

- No micro-Doppler. The helicopter/fixed-wing split rests on speed and a 5 dB RCS constant the
  simulator assigns per class; real rotorcraft RCS fluctuates and overlaps fixed-wing. This
  remains a **method demonstration**, and separating a helicopter from an aeroplane on a real
  radar is a rotor-modulation problem this project has not built.
- Families S5–S8 still do not exist, so the benign traffic is straight-line passes.

---

## Amendment, written after the coarse-grid run and BEFORE the fine-grid one

The run above used `E1Config.p_raise_grid`'s **default** (0.01, 0.015, 0.02, 0.03, 0.05, 0.08,
0.15, 0.3, 0.6). The operating point it currently defends was frozen from a **fine** grid
(0.021–0.029, `E1-radar-5hz-fine`), so the two are not directly comparable: the rule picked
`p_raise` **0.030** here, with median lead **8.6 s** and recall **0.619**, against the
incumbent's 0.025 / 10.7 s / 0.714. **That difference is the grid, not the generator** — at
comparable thresholds the two curves are identical to every printed digit (0.020 vs 0.021:
recall 0.841, lead 12.5 s, 1.75 fa/h in both; 0.030 vs 0.029: 0.619, 8.6 s, 0.00 in both).

So a second run follows with the same fine grid, to put the four-class generator and the
incumbent on the same axis. `--p-raise-grid` already exists on the CLI (it is how the incumbent
got its grid), so nothing is added and the coarse run above stays reproducible by its own
command. **My own error, recorded:** the first run simply did not pass it, which is why the
comparison needed this second run at all.

**Prediction, recorded before it runs:** the fine grid will land on **p_raise 0.025**, with
**0.00 false alerts/h, recall ≈ 0.714 and median lead ≈ 10.7 s** — i.e. the incumbent's numbers,
because the curve is already measured to be the same where the grids overlap. If the four-class
numbers differ from the three-class ones by more than **0.03 recall or 1.0 s of lead** at the
same threshold, then the helicopter class *does* move the alarm and the claim "no measurable
change" in `RESULTS.md` is wrong and must be rewritten.

Nothing else changes: same selection rule, same frozen-file fields, same guard.
