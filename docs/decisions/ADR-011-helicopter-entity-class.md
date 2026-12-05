# ADR-011: A `helicopter` entity class in the radar simulator

- **Status**: Accepted (owner decision 2026-12-05)
- **Supersedes nothing.** Extends `contracts` to **0.4.0** and amends ADR-010's class wording.
- **Not** the micro-Doppler stage. CLAUDE.md reserves "ADR-011" for Stage 2's class decision;
  that work (micro-Doppler simulator, KTH classifier on radar tracks, class-aware risk) is
  still not built, and this ADR does not start it. If Stage 2 needs its own ADR it takes the
  next free number.

## Context

Until today the radar tab showed `bilinmeyen` for every target. On 2026-12-05 the owner asked
for four names — drone, bird, helicopter, aeroplane — and `experiments/E-radar-class-v1`
delivered three, because the generator has one `manned_aircraft` class and the radar chain has
no cue that separates a helicopter from a fixed-wing aircraft. The owner was offered that
trade-off explicitly, with its cost stated, and chose the fourth class.

## Decision

1. **`contracts._base.EntityClass` gains `"helicopter"`** and `CONTRACTS_VERSION` goes to
   **0.4.0** (CLAUDE.md rule 1: a contract change needs an ADR and a version bump). The value
   is additive; `manned_aircraft` now means **fixed-wing**.
2. **The generator gains a helicopter class** with `[A]` kinematics from published civil
   rotorcraft figures: speed **25–75 m/s**, altitude 80–300 m, start range 350–560 m, max
   acceleration 3.0 m/s², max turn rate 25 °/s. Its RCS is **+5 dBsm**, 5 dB below fixed-wing.
   It appears in the S1 transit pool; S2/S3/S4 are untouched, so **H1 events still come only
   from drones** and a helicopter never raises an H1 intrusion label.
3. **The speed ranges overlap on purpose.** Helicopter 25–75 against fixed-wing 60–120: the
   overlap is the real-world difficulty, and removing it in the generator would manufacture a
   separation the radar cannot make.
4. **`KinematicBaseline` becomes four-class**, with every constant still read off the
   generator's table and nothing fitted: powered-vs-slow at **20 m/s** (the centre of the
   16–25 m/s band the generator leaves empty) with a **2.5 m/s** slope *derived from that
   band's width* — the previous 10 m/s slope was chosen when the empty band ran 16–60 and left
   a 10 m/s drone reading 27% "powered"; then, within the powered pair, RCS at **+7.5 dBsm**
   (the midpoint of +5 and +10) **or** "faster than 75 m/s" (above which only fixed-wing
   exists), combined with `max()` because either cue alone is sufficient and neither is
   calibrated against the other.
5. **Two frozen artefacts are re-measured, not patched**: the alarm operating point and the
   class model. `experiments/E1-radar-heli/PREREGISTRATION.md` was written before either run.
6. **`VISUAL_TO_ENTITY_CLASS` stops collapsing** the visual `helicopter` class onto
   `manned_aircraft`. That collapse was recorded in the code as "a genuine information loss …
   for anything downstream that wants it (e.g. a future EntityClass extension)"; this is that
   extension.

## The honest cost, stated before any number existed

- **There is no rotor micro-Doppler in this chain.** The split rests on speed (overlapping
  ranges) and a 5 dB RCS constant the simulator assigns per class. Real rotorcraft RCS
  fluctuates and overlaps fixed-wing. A helicopter/aeroplane distinction on a real radar is a
  rotor-modulation measurement, and this is not it.
- **The tracker's speed defect is now a helicopter factory.** 41.7% of drone tracks were
  measured carrying a mean speed outside the whole 4–16 m/s range the generator gives a drone
  (`experiments/E-radar-class-abstain-v1`). 16–60 m/s used to be an empty band; it is
  *helicopter* territory now, so those tracks will be named `helicopter` with high confidence.
  The pre-registration predicts helicopter precision below 0.60 for exactly this reason.
- **`E-radar-class-abstain-v1`'s premise is void.** It withheld names in 16–60 m/s *because no
  class lived there*. It did not ship, and it is marked superseded rather than re-run.
- **The demo's live radar mode is refused until the re-measurement is frozen.** The guard that
  enforces this is `generator_physics_hash`, now **required** in the operating-point file:
  `ScenarioSetConfig.config_hash()` covers the config dataclass and not the kinematics table,
  so without it a false-alert rate measured on helicopter-free traffic would keep being printed
  beside an alarm raised over traffic with helicopters. The scripted fallback
  (`source="scenario"`, no alarms) and replay keep working.

## Reverse if

The measured four-class macro-F1 falls below 0.50, or the helicopter column turns out to be
mostly mislabelled drones and the owner prefers one honest `manned` class to two guessed ones.
Reverting is: delete the `helicopter` entry from `_CLASS_KINEMATICS` and from the S1 pool,
delete its RCS, re-run E1 and the class experiment, re-freeze both files. The contract value can
stay — an unused literal costs nothing and `video_adapter` now uses it for video-derived
entities regardless.

---

## Amendment, 2026-12-05 (same evening): the owner chose to repair the measurement

Measured outcome of the decision above, before this amendment: the shipped rule-based arm reads
four-class macro-F1 **0.7148** with **helicopter precision 0.100** — its column holds 4 real
helicopters and about 30 drones whose speed the tracker over-estimates
(`experiments/E-radar-class-heli/RESULTS.md`). The learned arm reads **0.9323** with helicopter
**1.000/1.000**, and the pre-registered rule refused it on its CI leg, which two separate
measurements show to be a **metric artefact** on rare classes rather than evidence.

The owner was given three options and chose the third:

1. keep it, with the measured 1-in-10 precision on screen;
2. revert to one honest `manned` class (this ADR's "Reverse if");
3. **repair the statistic the rule reads, and ship the learned arm if it then earns it.**

**Why 3 is not rule-shopping, and the record that shows it:** the repair — "score only the
classes present in a resample, or require a minimum per-class support, and stratify the split" —
was written in `experiments/E-radar-class-v1/RESULTS.md` §1c and committed in **`ace7625`**,
before the four-class numbers existed. `experiments/E-radar-class-v2/` implements the first
option, with its pre-registration and runner committed in **`6846835`**, before the corrected
statistic had been computed on anything. Both legs of the decision rule, the +0.03 bar, the
split, the features and the hyperparameters are unchanged, and the runner **asserts** that the
point estimates do not move (on the full split every class is present, so they cannot).

**Test discipline for the switch:** the baseline's single test score (0.7079) stands and is not
recomputed; the learned arm, never test-scored, gets exactly one evaluation and only if it
ships.

**What shipping a learned arm does not change:** the alarm stays class-agnostic and the test
that asserts it keeps passing; the tracker's speed defect is still there (41.7% of drone tracks),
so a model that classifies those tracks correctly is reading the other features around a broken
one; and there is still no rotor micro-Doppler in this chain, so the helicopter/fixed-wing split
remains a method demonstration on simulator constants.
