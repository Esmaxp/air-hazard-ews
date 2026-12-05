# Pre-registration: E1-radar-5hz-fine

**Written 2026-12-05, before the run.** This is a **new** experiment, not a re-read of
`E1-radar-5hz`'s curve. Choosing a threshold after seeing a result is exactly what a
pre-registration prevents, so the only legitimate way to act on that run's coarse-grid finding
is to fix a finer grid in advance and measure it.

## Why

`E1-radar-5hz` selected `p_raise` 0.030 by its pre-registered rule and landed at **0.00 false
alerts/h against a bar of 1.0**, with H1 recall 0.619 and 8.6 s of median lead. The neighbouring
grid point, 0.020, gives recall 0.841 and 12.5 s of lead at 1.75 fa/h — just over the bar.

Nothing exists between them, so the rule had no choice and the demo is leaving recall and lead
on the table for nothing. That is a property of the **grid**, not of the system.

What is already known and may not be re-litigated here:

| `p_raise` | recall | median lead | false alerts/h |
|---|---:|---:|---:|
| 0.020 | 0.841 | 12.5 s | 1.75 |
| 0.030 | 0.619 | 8.6 s | 0.00 |

## Question

Within the open interval between those two measured points, which operating point does the same
rule select, and what are its measured false-alert rate, H1 recall and lead distribution?

## Fixed before the run

- **Everything** is identical to `E1-radar-5hz` except the grid: same scenario set
  (`P2-radar-centre-v1`, 200 scenarios, `volume_center` (0, 0), set hash must come out
  `2169d382…`), same `scan_hz` 5.0, same seed, same scan-counted rescaling, same
  `p_clear = 0.6 · p_raise`, same chain.
- **The grid, fixed now:** `0.021, 0.023, 0.025, 0.027, 0.029`. Five points, evenly spaced
  strictly inside (0.020, 0.030). The endpoints are excluded because they are already measured
  and re-measuring them would only invite picking the better of two runs of the same point.
- **The selection rule is unchanged**, word for word:

  > Among the operating points at ≤ 1.0 false alert/h, take the one with the largest median
  > lead time. If no point reaches that rate, take the lowest-rate point and record that SC2's
  > rate target is met at no point of the grid.

- **The candidate set for the freeze is this run's five points only.** If none of them beats
  the incumbent 0.030 on median lead while staying ≤ 1.0 fa/h, **the incumbent stays frozen**
  and this run is reported as a negative result. Mixing the two runs' grids and taking the best
  of eleven points is explicitly forbidden here, because that is selection on a result.

## Predictions, recorded so they can be wrong

1. The rate will be monotone-decreasing in `p_raise` across the five points, as it was across
   the coarse grid. A non-monotonicity would mean the 2.283 benign hours are too few to resolve
   the differences, and would have to be said.
2. **At least one point will be ≤ 1.0 fa/h with recall ≥ 0.75** — i.e. better than the
   incumbent 0.619 on recall and lead while still clearing the bar. This is the whole premise;
   if it fails, the coarse grid was not the problem and the report must say so.
3. The selected point will be at `p_raise` 0.025 ± 0.002.
4. **SC2 will still not be met.** Recall at lead ≥ 20 s will stay far below the 0.40 floor at
   any rate ≤ 1.0/h: the cause is structural (a CV forecast's cloud grows as 0.5·σ_a·T², so the
   60 s tier cannot localise inside a 60 m cylinder) and a finer grid does not change geometry.
5. Detection and SC7 will be **bit-identical re-runs** of E1-radar-5hz — same seed, same
   frames, and neither knows about the risk grid. They are reported as re-runs and are not new
   evidence.

## Not run, and not claimed

- No IMM arm; no families S5-S8; class-agnostic throughout, so a bird can raise this alarm.
- Validation data only — Track P has no test set.
- This does not establish that 5 Hz is the optimal rate, only the best point of this grid at
  that rate.

## Status

**Run 2026-12-05.** Results in `RESULTS.md` and `final.json`; the frozen point is
`configs/radar/demo_operating_point.json`. Nothing in *this* file may be cited as a result — it
records only what was decided in advance, including **prediction 2, which failed.**
