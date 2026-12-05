# E1-radar-centre results (run 2026-12-05, 1,927 s)

Pre-registration: `PREREGISTRATION.md`, written before the run. One command produced every
number in this file:

    python -m airews.eval.e1 --set-id P2-radar-centre-v1 --volume-center 0 0 \
        --out experiments/E1-radar-centre/final.json

Scenario set `P2-radar-centre-v1`, set hash `2169d3820c06e1fa…`, E1 config hash
`1246457194ea3355…`, git commit `5144e63`. 200 scenarios, 63 with an H1 event, 137 benign
(= 2.283 h of benign traffic). **Validation data: Track P has no test set.**

One field differs from `experiments/E1/`: `volume_center_en_m` (0, 150) -> (0, 0). Everything
else - seed, radar grid, chain, tracker, forecaster, estimator, `p_raise` grid - is identical,
so the comparison below is single-variable.

## 1. The operating curve, and the point that was frozen

| `p_raise` | H1 recall | CI95 over scenarios | recall @ lead >= 20 s | median lead | p25-p75 | false alerts/h |
|---|---|---|---|---|---|---|
| 0.010 | 0.984 | [0.952, 1.000] | 0.683 | 22.7 s | 17.6-28.0 | 113.87 |
| 0.015 | 0.952 | [0.889, 1.000] | 0.540 | 20.8 s | 16.4-23.7 | 42.04 |
| 0.020 | 0.873 | [0.794, 0.952] | 0.127 | 15.9 s | 13.5-18.4 | 3.50 |
| **0.030** | **0.794** | **[0.683, 0.889]** | **0.000** | **11.1 s** | **7.4-14.9** | **0.88** |
| 0.050 | 0.444 | [0.317, 0.556] | 0.000 | 4.9 s | 3.1-7.0 | 0.00 |
| 0.080 | 0.111 | [0.048, 0.190] | 0.000 | 1.7 s | 1.6-4.4 | 0.00 |
| 0.150 / 0.300 / 0.600 | 0.000 | [0, 0] | 0.000 | - | - | 0.00 |

Geometric ceiling: **0.8095** is the highest recall-at-lead->=-20 s any method could reach on
this set, because in 12 of 63 event scenarios the intrusion happens less than 20 s into the run.

**Frozen point: `p_raise` 0.030, `p_clear` 0.018** (`configs/radar/demo_operating_point.json`),
chosen by the pre-registered rule - largest median lead among the points at <= 1.0 false
alert/h - applied by `freeze_operating_point.py`, not by hand. Nothing else from this run is
frozen.

## 2. Is SC2 met? The rate leg yes, the lead leg no.

SC2 is a joint claim: **H1 recall at lead >= 20 s at <= 1 false alert/h**.

- Rate leg: met. Six of the nine points sit at or below 1 false alert/h, and the frozen point
  raises **2 false alerts in 2.283 h of benign traffic (0.88/h)**.
- Lead leg: **not met.** At that point recall at lead >= 20 s is **0.000**, with a median lead of
  11.1 s. 20 s of median lead costs 42 false alerts/h (`p_raise` 0.015), where recall at lead
  >= 20 s reaches 0.540 against the 0.8095 ceiling.

So the honest sentence is: *this chain detects 79% of intrusions about 11 s ahead at under one
false alert per hour, and cannot yet give 20 s of warning at that rate.* The frozen config file
records `sc2_met: false` with both legs separately, so the boolean cannot be quoted as "SC2 met".

The cause is the same structural one E1 measured and is not a threshold: a constant-velocity
forecast's position cloud grows as 0.5 * sigma_a * T^2, so at 30 s it is hundreds of metres wide
against a 60 m cylinder and the 60 s advisory tier cannot localise anything. Useful alerts come
from the 10 s warning tier, which is why the median lead sits near 11 s.

## 3. Moving the volume onto the radar bought about 8x in false alerts

Same `p_raise`, same everything else; only the volume centre moved.

| `p_raise` | E1 (volume 150 m north) | E1-radar-centre (volume on the radar) |
|---|---|---|
| 0.015 | 19.7 s lead @ 70.59 fa/h, recall@20s 0.469 | 20.8 s lead @ 42.04 fa/h, recall@20s 0.540 |
| 0.020 | 15.8 s lead @ 17.65 fa/h | 15.9 s lead @ 3.50 fa/h |
| 0.030 | 12.4 s lead @ 7.06 fa/h | 11.1 s lead @ **0.88** fa/h |
| 0.080 | 2.5 s lead @ 0.44 fa/h | 1.7 s lead @ 0.00 fa/h |

At a comparable lead the centred geometry costs roughly an eighth of the false alerts. H1 recall
is lower at every point (0.794 vs 0.969 at 0.030), so this is a trade, not a free gain.

**Why, as a hypothesis and not a finding:** with the volume on the radar, every non-intruding
entity is held clear of volume + margin measured from the origin, and a forecast cloud centred on
a track must cover a cylinder at range 0 rather than one 150 m to the north - the two cases put
different amounts of benign traffic inside the cloud's reach. Nothing in this run isolates that
mechanism; it would need a sweep over the centre offset, which was not run.

## 4. Detection (Pd by class and range bin, 24,000 scans)

| class | 0-150 m | 150-300 m | 300-450 m | 450-600 m | 600-1000 m |
|---|---|---|---|---|---|
| drone | 0.994 | 0.995 | 0.984 | 0.996 | 1.000 |
| bird | 0.991 | 0.969 | 0.990 | 0.984 | **0.752** |
| manned aircraft | - | 0.978 | 0.992 | 0.974 | 0.978 |

**False plots per frame: 0.000** over all 24,000 scenario frames. This reproduces E1 within
sampling noise (the radar config is unchanged), including the bird-RCS fade beyond 600 m
(0.752 here, 0.821 in E1). The "~450 m limit" is a property of `DEMO_RADAR_CONFIG`, not of the
chain, and does not appear here: E1's grid puts 20 dB at 1000 m.

## 5. SC7 in this file is a re-run, not new evidence

The SC7 arm reports **1.047e-4 against a nominal 1e-4, CI [1.005e-4, 1.091e-4], nominal outside
the CI**. That is bit-for-bit E1's 300-frame result, because the arm is noise-only and uses the
same seed and the same number of frames - the pre-registration said it would be re-run only so
one command reproduces the file, and it is not re-reported as a second measurement. SC7's actual
verdict stands on E1's 1,200-frame follow-up (`experiments/E1/sc7_followup.json`: whole frame
1.014e-4, CI [9.93e-5, 1.036e-4], **passes**; interior 1.001e-4; outermost 10 range cells
1.101e-4, 10% high and nominal outside the CI). 300 frames cannot resolve a 5% bias.

## 6. Not run, and not to be read as absent of effect

- **IMM** (ADR-006 Section 4c): SC2's baseline comparison arm still does not exist.
- **Plot-level shortcut** (`sensor/` is empty): the frame-vs-shortcut agreement question is
  still unanswered.
- **Families S5-S8**: no approach-and-abort hard negatives, no flocks, no degraded sensing. The
  0.88 false alerts/h above is measured against straight-line benign traffic, the easy case. It
  is the number the demo prints on screen, and it is a lower bound on what harder traffic costs.
- **Class-aware risk**: Track P is class-agnostic, so **every bird in these 137 benign scenarios
  was a candidate drone** and the 2 false alerts were raised without any class evidence. The
  class-aware arm is `E1-class-aware` (Stage 2, not built); CLAUDE.md's kill criterion applies
  to it, not to this run.
- **A sweep over the volume centre**: section 3's mechanism is a hypothesis.

## 7. What this run is used for

One thing only: the single operating point in `configs/radar/demo_operating_point.json`, which
the demo's live radar tab loads at every connection. `eval/radar_live_source.py` refuses to start
if that file is missing, incomplete, or carries a different `scenario_set_hash` than the geometry
it is running - a threshold does not transfer across geometries. No threshold is typed into any
source file, and a test greps for one.
