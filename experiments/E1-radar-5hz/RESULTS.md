# E1-radar-5hz results

Run 2026-12-05, 3,519 s, 200 scenarios × 60 s at **5 Hz** = 60,000 frames (2.5× E1-radar-centre's
24,000). Pre-registration: `PREREGISTRATION.md` in this directory, written before the run.

**Single-variable guarantee held.** `scenario_set_hash` is `2169d382…`, bit-identical to
E1-radar-centre's. Same 200 scenarios, same geometry, same volume. Only the scan rate moved, and
with it the scan-counted windows, rescaled to the same wall-clock duration by
`airews.eval.scan_rate` exactly as pre-registered.

## The headline: a prediction was wrong, and wrong in the good direction

Prediction 3 said *"the false-alert rate will rise at a fixed `p_raise`, because 2.5× more
assessments per hour each give the hysteresis a chance to arm."* The pre-registration added:
*"If prediction 3 is wrong in the other direction (the rate falls), that is interesting and must
be explained, not quietly accepted."*

**It fell, at every single operating point, by a factor of 2 to 6.**

| `p_raise` | 2 Hz recall / lead / fa·h⁻¹ | 5 Hz recall / lead / fa·h⁻¹ | rate ratio |
|---|---|---|---:|
| 0.010 | 0.984 / 22.7 s / **113.87** | 0.984 / 23.4 s / **19.27** | 5.9× |
| 0.015 | 0.952 / 20.8 s / **42.04** | 0.968 / 19.9 s / **8.76** | 4.8× |
| 0.020 | 0.873 / 15.9 s / **3.50** | 0.841 / 12.5 s / **1.75** | 2.0× |
| 0.030 | 0.794 / 11.1 s / **0.88** | 0.619 / 8.6 s / **0.00** | — |
| 0.050 | 0.444 / 4.9 s / 0.00 | 0.349 / 2.5 s / 0.00 | — |
| 0.080 | 0.111 / 1.7 s / 0.00 | 0.048 / 1.7 s / 0.00 | — |

### Why it fell

The hysteresis is **k consecutive samples above threshold**, and rescaling preserved the
*duration* of that window, not the number of samples in it. The advisory tier went from
**2 consecutive samples in 1.0 s** to **5 consecutive samples in 1.0 s**.

Five consecutive noise excursions are far less likely than two, even over the same second,
because consecutive samples are not perfectly correlated. So **the same wall-clock window
becomes a much stronger filter at a higher sample rate.** My prediction assumed the opportunity
count dominated; the consecutiveness requirement dominates instead.

The same mechanism explains the losses: a *genuine but marginal* event also has to sustain five
consecutive samples, which is why recall and lead fall at the conservative end (0.794 → 0.619 at
`p_raise` 0.030) while they are unchanged or better at the aggressive end (0.984 → 0.984 with
lead 22.7 → 23.4 s at 0.010).

### What that is worth, stated in the project's own terms

- **20 s of median lead cost 42.04 false alerts/h at 2 Hz and 8.76/h at 5 Hz** — 4.8× fewer for
  the same lead.
- **Recall at lead ≥ 20 s of ~0.67 cost 113.87 fa/h at 2 Hz and 19.27/h at 5 Hz** — 5.9× fewer
  for the same recall (0.683 against 0.667, within noise of each other).

## The frozen point, by the pre-registered rule

> Among the operating points at ≤ 1.0 false alert/h, take the one with the largest median lead.

Six of the nine grid points qualify; the rule selects **`p_raise` 0.030, `p_clear` 0.018**:

| | value |
|---|---|
| false alerts | **0 in 2.283 h = 0.00/h** |
| H1 recall | **0.619** [0.49, 0.73] over 63 event scenarios |
| median lead | **8.6 s** |
| recall at lead ≥ 20 s | 0.016 (1 of 63) |
| `k_raise` adv/caut/warn | 5 / 5 / 3 scans (1.0 / 1.0 / 0.6 s) |
| `m_clean`, `min_hold_scans` | 8, 8 (1.6 s) |

Frozen into `configs/radar/demo_operating_point.json` by
`experiments/E1-radar-5hz/freeze_operating_point.py`. No threshold was typed into any source
file; a test greps the live source for `p_raise=` literals.

### **The grid is too coarse here, and that is the main caveat**

At 5 Hz nothing lies between `p_raise` 0.020 (1.75 fa/h, recall 0.841, lead 12.5 s) and 0.030
(0.00 fa/h, recall 0.619, lead 8.6 s). The rule had to take 0.030, so the demo ships at
**0.00 false alerts/h** when the bar is 1.0 — it is leaving recall and lead on the table for
nothing. A point near 0.023–0.025 would very likely give ≈0.8 recall at well under 1 fa/h,
beating the 2 Hz point on **every** axis.

**That point will not be read off this curve.** Choosing a threshold after seeing a result is
precisely what a pre-registration prevents. Refining it requires a **new** experiment with a
finer grid and its own pre-registration written first.

## SC2

**Not met**, and the frozen file now says so correctly in two booleans plus the raw number.

- Rate leg: **met** (0.00/h ≤ 1.0).
- Recall-at-lead-≥-20 s leg: **not met** — 0.016 against a floor of 0.40 (half the 0.8095
  geometric ceiling, an `[A]` recorded in the freeze script).

**A bug was found and fixed while freezing this.** Both freeze scripts tested the recall leg as
`recall_at_lead_ge_20s > 0.0`. That is not a success test; it passed silently only because the
2 Hz run measured exactly 0.000, and this run's 0.016 — **one event scenario out of 63** —
flipped `sc2_met` to `True`, claiming SC2's hardest leg was met. Both scripts now compare
against an explicit, stated floor. The 2 Hz verdict is unchanged (0.000 < 0.40).

## The other predictions

1. **Detection unchanged — correct.** Drone Pd 0.984–1.000 in every bin to 1000 m, manned
   0.978–0.992.

   **Corrected 2026-12-05:** this line first said "0.000 false plots/frame", which is a rounded
   `1.667e-5` and therefore reports a real event as none. The true figure is **exactly 1 false
   plot in 60,000 scenario frames**, against **0 in 24,000** for both E1 and E1-radar-centre.
   One against zero over 2.5× the frames is not a difference the run can resolve — the extra
   frames are fresh noise realisations — but "0.000" was wrong and the project forbids rounded
   results.
2. **SC7 is a re-run — correct, and reported as one.** 1.047e-4, CI [1.005e-4, 1.091e-4],
   nominal outside the CI — bit-for-bit E1's and E1-radar-centre's 300-frame figure, same seed
   and same noise-only arm. **SC7's verdict still rests on E1's 1,200-frame follow-up**, which
   passes; nothing here is new SC7 evidence.
3. **Rate rises — WRONG**, see above.
4. **Lead improves slightly — wrong at the frozen point** (11.1 → 8.6 s), right at the
   aggressive end (22.7 → 23.4 s at `p_raise` 0.010). Same mechanism as (3).
5. **SC2 still not met — correct.**

## Live cost

Measured on this machine at the shipped configuration: **27.9 ms median per scan** (p95 33.7,
max 59.1) against a 200 ms budget. The developer heatmap payload is throttled to ~2.5 Hz by
`app.radar_dev_every`, so raising the data rate does not multiply the wire traffic.

## Not run, and not claimed

- No IMM arm (ADR-006 §4c): SC2's baseline comparison still does not exist.
- Families S5–S8 are not built, so benign traffic is straight-line passes only and the
  false-alert rate is a **lower bound** on harder traffic.
- Class-agnostic throughout: **a bird can raise this alarm.**
- No sweep over the scan rate. This measures 5 Hz against the existing 2 Hz point; it does not
  establish that 5 Hz is optimal, and the coarse-grid caveat above means it does not even
  establish the best 5 Hz point.
- Validation data only — Track P has no test set.
