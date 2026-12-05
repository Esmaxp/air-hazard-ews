# E1 pre-registration (written 2026-12-05, before the 200-scenario run)

**Question** (ROADMAP 10.4): does CA-CFAR on synthetic `RadarFrame`s meet its nominal Pfa (SC7),
what does morphology change, and what H1 lead time does the Track P chain buy at what false-alert
rate (the measurable half of SC2)?

**Chain under test.** `scenario.generate` (new, families S1-S4) -> `frames.render_radar_frame` ->
`imgproc` CA-CFAR + opening/closing + connected components -> `track.MultiTargetTracker` (GNN+EKF)
-> `forecast.forecast_cv` -> `risk.RiskEngine`. No learned component anywhere in it.

**Fixed before the run** (all in `eval.e1.E1Config`, hashed into the output):
200 scenarios, seed 20261205, 60 s each, truth at 10 Hz, scans at 2 Hz, radar grid 1000 m x 360
azimuth cells, protected volume a 60 m cylinder centred 150 m north, CFAR nominal Pfa 1e-4,
300 target-free frames for SC7, association gate 25 m and 3 deg, CV process noise
`sigma_a` 1 m/s^2, Monte-Carlo p_event with 256 samples on a 0.5 s grid.

**Chosen from debug runs on 6-10 scenarios, disclosed rather than hidden:**
1. `sigma_a` 1.0 m/s^2 instead of the demo's 5.0. At 5.0 the 10 s forecast cloud is ~250 m wide
   against a 60 m cylinder and EVERY Monte-Carlo p_event was 0, so no threshold could alert.
2. `method="monte_carlo"`, not `mean_path`. `mean_path` makes p_event binary, so all nine
   operating points returned the identical line (recall 1.00, 72 false alerts/h).
3. The `p_raise` grid is log-spaced from 0.01, not 0.1-0.9, for the same geometric reason.
These are estimator settings, not thresholds chosen against a target number, and **no Track P test
set exists**: every scenario here is validation data. Nothing is frozen by this run.

**Predictions (so that a miss is visible).**
- SC7 **passes**: the frame noise is i.i.d. per cell, so the CA-CFAR alpha formula should be exact
  and the empirical Pfa should bracket 1e-4. (A 20-frame debug run gave 1.000e-4, CI
  [8.4e-5, 1.2e-4].) If it fails, the renderer's noise is not what the CFAR assumes.
- Drone Pd stays above 0.9 out to about 450 m and falls beyond it (`docs/SCOPE-FENCE.md`).
- **SC2 is not expected to be met.** A CV forecaster's uncertainty grows as T^2, so a 60 s
  advisory cannot localise a drone inside a 60 m cylinder; useful alerts should come from the
  10 s tier, giving lead times near 10 s rather than the 20 s SC2 asks for. The debug run showed
  28 s median lead at 107 false alerts/h and 8 s lead at 6.7/h. The deliverable is the CURVE.

**Not run, and not to be reported as if it were.** The IMM arm does not exist (ADR-006 Section 4c),
so SC2's baseline comparison is absent. The plot-level shortcut does not exist (`sensor/` is
empty), so E1's frame-vs-shortcut agreement question is unanswered. Families S5-S8 are not built,
so there are no approach-and-abort hard negatives, no flocks and no degraded-sensing arm. Track P
is class-agnostic until G2, so every track is treated as a possible drone - the false-alert rate
below is the rate of a system that cannot yet tell a bird from a drone.
