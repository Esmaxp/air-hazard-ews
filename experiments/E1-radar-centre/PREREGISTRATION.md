# E1-radar-centre pre-registration (written 2026-12-05, before the run)

**Why this run exists.** The demo's Radar Simulation tab is becoming a 360 deg live PPI with the
radar in the middle of the display, and the owner asked for an alarm when a target closes on the
radar (owner decision 2026-12-05, point 1). An alarm needs an operating point, and CLAUDE.md
rule 10 plus SC5 forbid a threshold that was not measured. E1 measured the H1 curve for a
protected volume **150 m north** of the radar; the demo's volume sits **on** the radar. That is a
different geometry, so E1's numbers do not transfer and the curve is re-measured here.

**Question.** For a 60 m protected cylinder centred on the radar itself, what H1 lead time does
the Track P chain buy at what false-alert rate per hour of benign traffic, and which operating
point should the demo freeze?

**Chain under test.** Identical to E1, one variable changed: `scenario.generate` (families
S1-S4) -> `frames.render_radar_frame` -> `imgproc` CA-CFAR + opening/closing + connected
components -> `track.MultiTargetTracker` (GNN+EKF) -> `forecast.forecast_cv` -> `risk.RiskEngine`.
No learned component anywhere in it. Class-agnostic: every track is treated as a possible drone.

**Fixed before the run** (`eval.e1.E1Config` with
`ScenarioSetConfig(set_id="P2-radar-centre-v1", volume_center_en_m=(0.0, 0.0))`, hashed into the
output; scenario-set hash begins `2169d382`):

    python -m airews.eval.e1 --set-id P2-radar-centre-v1 --volume-center 0 0 \
        --out experiments/E1-radar-centre/final.json

200 scenarios, seed 20261205, 60 s each, truth at 10 Hz, scans at 2 Hz, radar grid 1000 m x 360
azimuth cells, protected volume a 60 m cylinder **centred on the radar** (z 0-150 m), CFAR nominal
Pfa 1e-4, 300 target-free frames for SC7, association gate 25 m and 3 deg, CV process noise
`sigma_a` 1 m/s^2, Monte-Carlo p_event with 256 samples on a 0.5 s grid, `p_raise` grid
(0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.15, 0.3, 0.6) with `p_clear = 0.6 * p_raise`.

**Nothing else changed.** `volume_center_en_m` is the only field that differs from the E1 set, so
the comparison with `experiments/E1/final.json` is single-variable. The SC7 arm is noise-only and
geometry-independent; it is re-run only so one command reproduces the whole file, and it is not
re-reported as new evidence.

**Checked before the run, and it is a structural check, not a result:** all 200 scenarios generate
without raising, and the family contract holds (S1 57 / S2 36 scenarios, none with an H1 event;
S4 61, all with one; S3 46, of which 2 intrude). The generator raises loudly if a family breaks
its contract, so a silent label error is impossible.

**What will be frozen from this run, and what will not.** The single operating point written to
`configs/radar/demo_operating_point.json` (its `p_raise`, `p_clear`, `k_raise`, measured false
alerts per hour with CI, median lead, experiment id, config hash, git commit). Nothing else.
Every scenario here is **validation** data: Track P has no test set, so this is a validation
sweep and the file records that.

**Selection rule, fixed now so it cannot be chosen after seeing the table.** Take the operating
point with the largest median lead time among those at **<= 1.0 false alert/h** (SC2's rate).
If no point reaches that rate, take the lowest-rate point in the grid and record in the demo
config, in the UI and in `docs/SCOPE-FENCE.md` that SC2's rate target is not met at any point of
the grid.

**Predictions, so that a miss is visible.**
- The curve will look like E1's, shifted *worse*: in E1 the volume sat 150 m north, so an approach
  from the far side had ~200 m of detectable run-in. With the volume on the radar every bearing is
  symmetric and the run-in is the full detectable range, which should help lead time, but a
  target's own range rate also passes through zero at closest approach, and clutter-free benign
  traffic now passes *over* the volume region at short range, where the chain detects best. Net
  direction is genuinely unknown; the prediction is therefore only that **SC2 stays unmet**
  (recall at lead >= 20 s at <= 1 false alert/h well below 0.5), for the structural reason E1
  measured: a CV forecast's position cloud grows as 0.5 * sigma_a * T^2, which at 30 s is ~450 m
  wide against a 60 m cylinder.
- SC7 reproduces E1 to within its CI (same noise model, same grid, different draws).
- Drone Pd by range bin reproduces E1 within sampling noise (the radar config is unchanged).

**Not run, and not to be reported as if it were.** IMM (ADR-006 Section 4c), so SC2's baseline
comparison arm still does not exist. The plot-level shortcut (`sensor/` is empty). Families
S5-S8, so there are still no approach-and-abort hard negatives, no flocks and no degraded-sensing
arm: the false-alert rate measured here is the rate against straight-line benign traffic, the
easy case. Class-aware risk is Stage 2 of this work and is a separate experiment
(`E1-class-aware`), so **the alarm this run calibrates can be raised by a bird**, and the UI must
say so.
