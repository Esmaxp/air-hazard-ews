# Pre-registration: E1-radar-5hz

**Written 2026-12-05, before the run. No number from this run existed when this file was
written.** Its predecessor `experiments/E1-radar-centre/` is the 2 Hz measurement this replaces.

## Why this run exists

The owner reported two things about the radar tab: the 360° sweep is too fast, and targets move
in frozen jumps instead of a flow. Measurement showed these are **one number**. `drawSweep`
(`apps/web/radar.js:82-90`) already completes exactly one revolution per the server's
`scan_period_s`, so at `scan_hz = 2.0` the line spins 2 rev/s (the "too fast") and the blips
update at that same 2 Hz (the "frozen jumps"). Lowering the rate fixes the line and worsens the
blips; raising it fixes the blips and makes the line absurd.

The owner's decision was to **decouple**: run the data at 5 Hz and draw the cosmetic sweep at a
fixed ~1 rev/s. Interpolating blips between scans was excluded — it would draw positions nothing
measured.

Raising the rate is not free, which is the whole reason for this run. **The hysteresis of this
pipeline is counted in scans, not seconds**, and nothing recorded that until today:

| parameter | where | baseline (2 Hz) | seconds |
|---|---|---:|---:|
| tier `k_raise` advisory / caution / warning | `eval/e1.py:_risk_config` | 2 / 2 / 1 | 1.0 / 1.0 / 0.5 |
| `RiskConfig.m_clean`, `min_hold_scans` | `risk/config.py:86-87` | 3, 3 | 1.5, 1.5 |
| `n_hits_to_confirm` | `track/management.py:49` | 3 | 1.5 |
| `n_consecutive_miss_tentative_drop` / `to_coast` / `to_drop` | same | 1 / 2 / 5 | 0.5 / 1.0 / 2.5 |

Keeping those counts at 5 Hz would shrink every window 2.5x in wall-clock terms, making this a
different alarm. A second defect made that invisible: **`scan_hz` is not part of
`ScenarioSetConfig.config_hash()`**, and `LiveRadarSource`'s guard compared only
`scenario_set_hash`, so a rate change used to pass silently. That guard is fixed in the same
change as this run, and a file frozen at one rate is now refused by a source at another.

## Question

At a 5 Hz scan rate, with every scan-counted window held at the same wall-clock duration as the
2 Hz baseline, what operating point does the pre-registered selection rule choose, and what are
its measured false-alert rate, H1 recall and lead-time distribution?

## Fixed before the run

- Chain, unchanged: `generate_scenario` → `render_radar_frame` → CA-CFAR → morphological
  opening/closing → connected-component labelling → GNN+EKF → CV forecast → `RiskEngine`.
- Scenario set: **identical** to E1-radar-centre — `set_id "P2-radar-centre-v1"`,
  `volume_center_en_m (0.0, 0.0)`, `volume_radius_m 60.0`, 200 scenarios × 60 s, families
  S1-S4. The set hash must come out as `2169d382…`, which is the single-variable guarantee:
  **only the scan rate moves.**
- `scan_hz = 5.0` (was 2.0) → `dt = 0.2 s`, **300 scans per scenario, 60,000 frames**
  (2.5x E1-radar-centre's 24,000). Benign hours are unchanged at ~2.283 h, because hours are
  hours; what multiplies by 2.5 is the number of alarm *opportunities* inside them.
- `range_max_m` 1000, `sigma_a_mps2` 1.0, `mc_samples` 256, `mc_time_step_s` 0.5,
  `horizons_s` (10, 30, 60), `p_raise_grid` (0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.15, 0.3,
  0.6), `p_clear = 0.6 · p_raise`, `n_noise_frames` 300 — all as E1-radar-centre.
- **The rescaling decision, fixed here rather than after seeing a number:** every scan-counted
  window is rescaled to the same **seconds**, not kept at the same **scans**
  (`src/airews/eval/scan_rate.py`). Rounding is `ceil`, so no window is ever *shorter* than the
  measured baseline — the conservative direction, costing slightly later alarms rather than
  more false ones. At 2 Hz the function is the identity, so E1 and E1-radar-centre are
  reproducible bit for bit. Resulting counts at 5 Hz: `k_raise` 5 / 5 / 3, `m_clean` 8,
  `min_hold_scans` 8, `n_hits_to_confirm` 8, miss counts 3 / 5 / 13 — i.e. 1.0 / 1.0 / 0.6 s
  and 1.6 s, against 1.0 / 1.0 / 0.5 s and 1.5 s at 2 Hz.
  - The alternative (same scan counts) was rejected **before** the run, because it would make
    the alarm arm in 0.4 s where the owner saw 1.0 s measured, and the comparison with
    E1-radar-centre would then confound two changes.

## Selection rule, fixed before the run

Identical to E1-radar-centre's, so the two runs are comparable:

> Among the operating points at **≤ 1.0 false alert/h**, take the one with the largest median
> lead time. If no point reaches that rate, take the lowest-rate point and record that SC2's
> rate target is met at no point of the grid.

Implemented literally in `experiments/E1-radar-5hz/freeze_operating_point.py`. Nothing is
chosen by hand; no threshold is typed into any source file. `k_raise`, `m_clean` and
`min_hold_scans` are **derived in the freeze script from the run's own recorded `scan_hz`**, not
typed in, so the frozen file cannot disagree with what was measured. The frozen file will also
record `scan_hz` itself, which the previous one did not.

## Predictions, recorded so they can be wrong

1. **Detection is unchanged.** Pd per class and per range bin should match E1-radar-centre
   within sampling noise: the radar config and the frame chain do not know the scan rate.
   Drone Pd ≥ 0.98 to 1000 m; bird 0.75-0.99; false plots per frame 0.000.
2. **SC7 is a re-run, not new evidence.** The noise-only arm uses the same seed and frames as
   E1-radar-centre, which itself reproduced E1's 300-frame figure bit for bit (1.047e-4,
   nominal outside the CI). It will be reported as a re-run, and SC7's verdict continues to
   rest on E1's 1,200-frame follow-up.
3. **The false-alert rate will rise at a fixed `p_raise`**, even with the seconds held constant,
   because 2.5x more assessments per hour each give the hysteresis a chance to arm. I expect the
   selected point to move to a *higher* `p_raise` than 0.030 to stay under 1.0/h. If instead it
   stays at 0.030 with a similar rate, that is evidence the seconds-rescaling fully absorbed the
   rate change, and that is worth stating.
4. **Lead time should improve slightly** (a few tenths of a second), because confirmation and
   arming now quantise on a 0.2 s grid instead of 0.5 s.
5. **SC2 will still not be met.** Recall at lead ≥ 20 s should stay 0.000 at any affordable
   rate: the cause is structural — a CV forecast's cloud grows as 0.5·σ_a·T², so the 60 s tier
   cannot localise inside a 60 m cylinder — and sampling faster does not change geometry.

If prediction 3 is wrong in the other direction (the rate *falls*), that is interesting and must
be explained, not quietly accepted.

## Not run, and not claimed

- No IMM arm (ADR-006 §4c), so SC2's baseline comparison remains absent.
- Families S5-S8 are not built: benign traffic is S1-S3 straight-line passes only, so the
  false-alert rate is a **lower bound** on harder traffic.
- Class-agnostic throughout: a bird can raise this alarm. The classifier is item D of the
  2026-12-05 plan and does not exist yet.
- No sweep over the scan rate. This measures 5 Hz against the existing 2 Hz point; it does not
  establish that 5 Hz is optimal.
- Validation data only — Track P has no test set, so this cannot be a test claim.

## What this run is used for

Exactly one thing: re-freezing `configs/radar/demo_operating_point.json` so the alarm shown
beside the 5 Hz display is the alarm that was measured at 5 Hz. The numbers printed in the UI
come from that file and from nowhere else.
