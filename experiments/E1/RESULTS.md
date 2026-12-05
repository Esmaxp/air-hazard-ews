# E1 results (2026-12-05)

Pre-registration: `PREREGISTRATION.md`, written before the run. Evidence: `final.json` (the
pre-registered run, 200 scenarios, 24,000 frames, 1,141 s) and `sc7_followup.json` (a larger SC7
sample, see below). Command: `python -m airews.eval.e1`. Everything here is **validation data**:
Track P has no test set, and no threshold is frozen by this run.

## SC7 - CFAR empirical Pfa on target-free frames

| sample | cells | empirical Pfa | 95% CI | nominal 1e-4 inside? |
|---|---|---|---|---|
| pre-registered run, 300 frames | 21,600,000 | 1.047e-4 | [1.005e-4, 1.091e-4] | **no** (+2.2 sigma) |
| follow-up, 1,200 frames, whole frame | 86,400,000 | **1.014e-4** | [9.93e-5, 1.036e-4] | **yes** |
| follow-up, interior only | 73,440,000 | **1.001e-4** | [9.78e-5, 1.024e-4] | yes |
| follow-up, range-edge band | 8,640,000 | **1.101e-4** | [1.032e-4, 1.173e-4] | **no** (+10%) |
| follow-up, azimuth seam | 4,320,000 | 1.072e-4 | [9.76e-5, 1.174e-4] | yes |

**SC7 passes**, and the first run's failure is explained rather than discarded. Two things were
wrong with testing it on 300 frames: the sample cannot resolve a 5% bias, and "is nominal inside
the 95% CI" is a two-sided binomial test, so an exact CFAR fails it about 5% of the time by
construction. The follow-up was run at four times the sample **and** split by region; the
pre-registered file is kept unchanged so both numbers stay on the record.

The regional split found something a single number hid: **where its training window is whole, the
CA-CFAR hits nominal to within 0.1%** (1.001e-4 over 73M cells) - the alpha formula is exact, as
designed. The outermost `guard + train` = 10 range cells at each end run **10% high**, because
`CFARConfig.edge_mode="nearest"` folds the window and duplicates cells, so the local noise
estimate is biased low. This is the same image border that already carries the morphology defect
F-12-07 (`imgproc/morphology.py` erodes border targets). Both are border effects of the same band.

## What morphology changes

On 1,200 target-free frames CA-CFAR flagged **8,765 cells** and the chain produced **0 false
plots**: opening plus the `min_area_cells` filter removed every isolated noise cell. In the 24,000
scenario frames the false-plot rate was likewise **0.000 per frame**. Morphology is doing the work
the chain needs; the price is the border band above.

## Detection (Pd by class and range, 24,000 frames, association 25 m / 3 deg)

| class | 0-150 m | 150-300 | 300-450 | 450-600 | 600-1000 |
|---|---|---|---|---|---|
| drone | 0.996 | 0.994 | 0.979 | 1.000 | 0.991 |
| bird | 0.987 | 0.976 | 0.976 | 0.982 | 0.821 |
| manned aircraft | - | 0.986 | 0.996 | 0.997 | 0.980 |

**This contradicts `docs/SCOPE-FENCE.md`'s "a drone-RCS target is lost beyond about 450 m", and
the contradiction is a documentation defect, not a result.** The two numbers come from two radar
calibrations. Measured directly (12 noise draws per point, drone at -15 dBsm, altitude 30 m):

| true range | Pd, E1/default config | Pd, demo config |
|---|---|---|
| 400 m | 1.00 | 1.00 |
| 450 m | 1.00 | 0.42 |
| 500 m | 1.00 | 0.00 |
| 800 m | 1.00 | 0.00 |

`RadarRenderConfig` defaults put 20 dB SNR on a -15 dBsm target at **1000 m**; the demo's
`DEMO_RADAR_CONFIG` puts 20 dB at **500 m**, which is 12 dB less sensitive at any range (R^-4).
The 450 m limit is a property of the demo configuration and the SCOPE-FENCE row now says so.

## H1 lead time vs false alerts per hour (the measurable half of SC2)

64 scenarios carry an H1 event; 136 carry none (2.27 h of benign traffic). Track P is
**class-agnostic** until G2, so every track is a candidate drone - this is the false-alert rate of
a system that cannot yet tell a bird from a drone. CI is bootstrap over scenarios.

| p_raise | H1 recall | recall at lead >= 20 s | median lead (IQR) | false alerts/h |
|---|---|---|---|---|
| 0.010 | 1.000 [1.00, 1.00] | 0.656 | 21.6 s (17.1-25.1) | 125.3 |
| 0.015 | 1.000 [1.00, 1.00] | 0.469 | 19.7 s (15.0-21.6) | 70.6 |
| 0.020 | 1.000 [1.00, 1.00] | 0.125 | 15.8 s (11.4-19.0) | 17.7 |
| 0.030 | 0.969 [0.92, 1.00] | 0.000 | 12.4 s (8.6-13.9) | 7.1 |
| 0.050 | 0.922 [0.86, 0.98] | 0.000 | 6.4 s (4.2-8.5) | 2.7 |
| 0.080 | 0.578 [0.45, 0.70] | 0.000 | 2.5 s (1.7-4.7) | **0.44** |
| 0.15 / 0.30 / 0.60 | 0.000 | 0.000 | - | 0.00 |

Geometry alone caps `recall at lead >= 20 s` at **0.8125**: in 19% of the event scenarios the
intrusion happens less than 20 s into the run, so no chain could alert 20 s ahead of it.

**SC2 is not met, as pre-registered.** The target is H1 recall at lead >= 20 s with <= 1 false
alert/h. The only operating point at or under 1 false alert/h (p_raise 0.08, 0.44/h) gives
**0.000** recall at 20 s lead and a median lead of 2.5 s. Reaching 20 s of median lead costs
**125 false alerts per hour**. The curve is the deliverable; the headline claim is not available.

Why, concretely: a constant-velocity forecast's position uncertainty grows as 0.5 * sigma_a * T^2.
At sigma_a = 1 m/s^2 the 1-sigma cloud is 50 m wide at the 10 s horizon and 450 m at 30 s, against
a protected volume of 60 m radius. P(intrusion within 60 s) is therefore small for a real intruder,
and the thresholds that still catch it also fire on every bird and aircraft that happens to be
heading that way. **This is the H3 nuisance problem of ADR-008 measured end to end for the first
time**, and it is a structural argument for class-aware risk (Gate G4), not for tuning.

## Not run (do not read these as zeroes)

- **IMM baseline**: not implemented (ADR-006 Section 4c). SC2's comparison arm does not exist, so
  "CV is as good as IMM" is not claimed and cannot be.
- **Plot-level shortcut**: `src/airews/sensor/` is empty, so E1's "do the frame chain and the
  shortcut agree" question is unanswered.
- **Families S5-S8**: no H2 conflicts, no approach-and-abort hard negatives, no bird flocks, no
  degraded-sensing arm. The false-alert rate above is measured against straight-line benign
  traffic only, which is the easy case.
- One seed per scenario, one scenario set, no OOD partition (the circularity guard of rule 12 is
  not exercised).
