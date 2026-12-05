# E1-radar-5hz-fine results

Run 2026-12-05, 2,283 s. Identical to `E1-radar-5hz` in every respect except the operating-point
grid, which was fixed in `PREREGISTRATION.md` before the run. `scenario_set_hash` is
`2169d382…`, the same 200 scenarios as both earlier runs.

## The curve

| `p_raise` | H1 recall | CI over scenarios | recall @ lead ≥ 20 s | median lead | false alerts/h |
|---|---:|---|---:|---:|---:|
| 0.021 | 0.841 | [0.75, 0.92] | 0.048 | 12.5 s | 1.75 |
| 0.023 | 0.841 | [0.75, 0.92] | 0.048 | 12.5 s | 1.75 |
| **0.025** | **0.714** | **[0.60, 0.83]** | 0.016 | **10.7 s** | **0.00** |
| 0.027 | 0.714 | [0.60, 0.83] | 0.016 | 10.7 s | 0.00 |
| 0.029 | 0.619 | [0.49, 0.73] | 0.016 | 8.6 s | 0.00 |

Three points clear the 1.0 fa/h bar, and the pre-registered rule — largest median lead among
them — selects **`p_raise` 0.025, `p_clear` 0.015**.

## It beats the incumbent, so it is now frozen

| | 2 Hz (E1-radar-centre) | 5 Hz coarse (E1-radar-5hz) | **5 Hz fine (this run)** |
|---|---:|---:|---:|
| `p_raise` | 0.030 | 0.030 | **0.025** |
| false alerts/h | 0.88 | 0.00 | **0.00** |
| H1 recall | 0.794 | 0.619 | **0.714** |
| median lead | 11.1 s | 8.6 s | **10.7 s** |

The coarse grid was indeed costing recall and lead for nothing: at the same measured 0.00 false
alerts/h, recall goes 0.619 → **0.714** and median lead 8.6 → **10.7 s**. Against the original
2 Hz point the demo now has essentially the same lead (10.7 against 11.1 s) and 0.08 less
recall, for **0.88 → 0.00** measured false alerts per hour.

Frozen into `configs/radar/demo_operating_point.json`. The freeze was done by **reusing
`experiments/E1-radar-5hz/freeze_operating_point.py` with `--final`**, not by copying it, so the
selection rule is provably the same code for both runs.

## Prediction 2 FAILED, and it was the whole premise

> "At least one point will be ≤ 1.0 fa/h with recall ≥ 0.75 — i.e. better than the incumbent
> 0.619 on recall and lead while still clearing the bar. This is the whole premise; if it fails,
> the coarse grid was not the problem and the report must say so."

The best qualifying point reaches **0.714**, not ≥ 0.75. So the premise was **half right**: the
grid *was* costing real recall and lead, and recovering it was worth the run — but not as much
as predicted, and **0.75 at ≤ 1 fa/h does not exist at this scan rate on this grid.** The
remaining gap to the 2 Hz point's 0.794 is not a gridding artefact; it is the cost of requiring
five consecutive samples instead of two, which is the mechanism `E1-radar-5hz` identified.

## The grid is now finer than the data can resolve, and that is where to stop

Look at the ties: 0.021 and 0.023 produce **identical** numbers in every column, and so do 0.025
and 0.027. Neighbouring thresholds flip no decisions at all, because there are only **63 event
scenarios and 2.283 benign hours** in the set. The curve is a staircase, not a curve.

So the honest reading of the frozen value is **not** "0.025 is optimal" but *"the best point lies
somewhere in the plateau that 0.025 and 0.027 both sit on, and this set cannot distinguish
within it."* Refining the grid further would measure sampling noise. **This is recorded as the
reason no third grid will be run**, rather than left as an invitation to keep refining until a
nicer number appears.

## The other predictions

1. **Monotone rate — correct**, with ties: 1.75, 1.75, 0.00, 0.00, 0.00. The pre-registration
   said a non-monotonicity would mean too few benign hours to resolve the differences; the
   **ties say the same thing more weakly** and are reported as such.
3. **Selected point at 0.025 ± 0.002 — correct** (0.025), though the plateau above means this
   was easier to hit than it looks.
4. **SC2 still not met — correct.** Recall at lead ≥ 20 s is 0.016 at the frozen point, against
   the 0.40 floor. `sc2_met: false`, `sc2_rate_target_met: true`. The cause is structural (a CV
   forecast's cloud grows as 0.5·σ_a·T², so the 60 s tier cannot localise inside a 60 m
   cylinder) and no grid changes geometry.
5. **Detection and SC7 bit-identical re-runs — correct, and verified rather than assumed.** The
   `sc7` and `detection` objects of this run and of `E1-radar-5hz` compare **equal as dicts**.
   SC7: 1.047e-4, CI [1.005e-4, 1.091e-4], nominal outside the CI — SC7's verdict still rests on
   E1's 1,200-frame follow-up, which passes. Detection: 1 false plot in 60,000 scenario frames.
   The two runs' `config_hash` values **differ**, which is correct — the grid is part of the
   config, so SC5's mechanism works.

## Not run, and not claimed

- No IMM arm (ADR-006 §4c): SC2's comparison baseline still does not exist.
- Families S5–S8 are not built, so benign traffic is straight-line passes only and the
  false-alert rate is a **lower bound** on harder traffic. "0.00 false alerts/h" means **zero
  false alerts in 2.283 hours of easy benign traffic** — it is not a claim that the system never
  false-alarms, and the one-sided 95% bound from zero events in 2.283 h is about 1.3/h.
- Class-agnostic throughout: **a bird can raise this alarm.**
- Validation data only — Track P has no test set.
- This does not establish that 5 Hz is the optimal scan rate; no rate sweep was run.
