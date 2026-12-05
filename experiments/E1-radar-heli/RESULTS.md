# E1-radar-heli — results: a fourth class changed the alarm by nothing measurable

The E1 chain measurement on the **four-class** generator (ADR-011). Pre-registration in this
folder, written before the run. Raw: `final.json`, unedited. The classifier half of the same
change is `../E-radar-class-heli/`.

**One sentence:** adding a helicopter class to the benign traffic moved the H1 alarm curve **not
at all** at the resolution the data can resolve — at comparable thresholds the four-class and
three-class curves agree to every printed digit — so the demo's alarm is the same system it was,
and the only thing that moved is an artefact of which thresholds this run happened to sample.

## 1. The curve, and the frozen point

| `p_raise` | H1 recall | recall @ lead ≥ 20 s | median lead (s) | false alerts/h |
|---:|---:|---:|---:|---:|
| 0.010 | 0.984 | 0.667 | 23.4 | 15.33 |
| 0.015 | 0.968 | 0.476 | 19.9 | 6.13 |
| 0.020 | 0.841 | 0.048 | 12.5 | 1.75 |
| **0.030** | **0.619** | 0.016 | **8.6** | **0.00** |
| 0.050 | 0.349 | 0.000 | 2.5 | 0.00 |
| 0.080 | 0.048 | 0.000 | 1.7 | 0.00 |

The pre-registered rule — largest median lead among the points at ≤ 1.0 false alerts/h — picked
**0.030**, and that is what `configs/radar/demo_operating_point.json` now holds. 63 event
scenarios, 2.283 benign hours, as before.

**SC2 stands exactly where it did:** the rate leg is met (0.00/h) and the lead leg is not
(recall at lead ≥ 20 s is 0.016 against a 0.40 floor). Buying 20 s of lead still costs 6.13
false alerts/h.

## 2. Like for like against the three-class run

| | H1 recall | recall @ 20 s | median lead | false alerts/h | events |
|---|---:|---:|---:|---:|---:|
| 4 classes, `p_raise` 0.020 | 0.841 | 0.048 | 12.5 | 1.75 | 63 |
| 3 classes, `p_raise` 0.021 | 0.841 | 0.048 | 12.5 | 1.75 | 63 |
| 4 classes, `p_raise` 0.030 | 0.619 | 0.016 | 8.6 | 0.00 | 63 |
| 3 classes, `p_raise` 0.029 | 0.619 | 0.016 | 8.6 | 0.00 | 63 |

Identical, digit for digit. Two reasons, one by construction and one measured:

- **By construction**: H1 events come from family S4, which is drone-only and untouched, and the
  family is drawn *before* the class pool, so every S4 scenario is bit-identical to the
  three-class set. The event count (**63**) and the geometric ceiling for recall at 20 s
  (**0.8095**) were checked directly from the generator and are unchanged.
- **Measured**: helicopters enter only the S1 transit pool, where every entity must clear the
  protected volume by `volume_margin_m`. A fast target that clears does not hold a high `p_event`
  for the `k_raise` consecutive scans the engine needs, so it never raises one.

**The honest limit on "identical":** `E1-radar-5hz-fine` already measured this region as a
**plateau** — neighbouring thresholds flip no decisions with 63 events and 2.283 benign hours.
So the claim this table supports is "**no measurable change**", not "provably zero change". A
helicopter effect smaller than one flipped alarm is invisible here.

## 3. Detection: the new class is seen, and false plots went up eightfold from a tiny base

| class | Pd by range |
|---|---|
| helicopter | 0.995 (150–300 m), 0.982, 0.984, **0.972** (600–1000 m) |
| fixed-wing | 0.990, 0.992, 0.978, 0.982 |
| drone | 0.994, 0.994, 0.981, 0.995, 1.000 |
| bird | 0.992, 0.972, 0.990, 0.979, **0.790** (600–1000 m) |

A +5 dBsm target is detected reliably to 1000 m, as expected. Unchanged for the other three.

**False plots per scenario frame rose from 1.667e-5 to 1.333e-4** — that is **8 false plots in
60,000 frames against 1 before**. Reported because an earlier draft of a different run rounded a
figure like this to "0.000" and the correction had to be issued afterwards. The absolute number
is still negligible for the alarm (a false plot has to survive morphology, be associated, confirm
a track and then hold a tier), but it is an eightfold rise and it is not hidden.

**SC7 is bit-identical** to the three-class run: Pfa **1.0472e-4**, CI [1.005e-4, 1.091e-4], the
same numbers to the last digit — the noise-only arm renders no entities, so a new entity class
cannot touch it. This is the 300-frame arm that fails its binary test; SC7's verdict still rests
on E1's 1,200-frame follow-up, which passes.

## 4. The predictions, scored

| Prediction (written before the run) | Outcome |
|---|---|
| 1. SC7 unchanged within sampling noise | **Right, and stronger than predicted**: bit-identical. |
| 2. The false-alert rate rises; the frozen point lands at 0.4–2.0 fa/h and `p_raise` is selected **higher** than 0.025 | **Wrong on the substance.** The rate did not rise at all: 1.75 fa/h at 0.020 against 1.75 at 0.021 before. `p_raise` *was* selected higher (0.030), but only because this run sampled a coarser grid — §5. The reasoning behind the prediction ("strong fast targets will throw long forecast cones") ignored that S1 entities must clear the volume. |
| 3. H1 recall and median lead move little (±0.05, ±1.5 s) | **Right, and for a reason stronger than the prediction gave**: identical, because S4 is bit-identical. |

## 5. The frozen point got worse, and the generator is not why

The demo's frozen point moved from **0.025 / 10.7 s / recall 0.714** to **0.030 / 8.6 s /
recall 0.619**. That is **the grid, not the physics**: this run used `E1Config.p_raise_grid`'s
coarse default, and the incumbent was frozen from a fine grid (0.021–0.029) that the CLI already
supports through `--p-raise-grid`. **I simply did not pass it**, which is recorded in the
pre-registration's amendment rather than quietly corrected.

`E1-radar-heli-fine` re-runs the same measurement on that fine grid, with a falsifiable
prediction fixed in advance: p_raise 0.025, 0.00 fa/h, recall ≈ 0.714, median lead ≈ 10.7 s. If
the four-class numbers differ from the three-class ones by more than 0.03 recall or 1.0 s at the
same threshold, §2's "no measurable change" is wrong and must be rewritten.

## 6. Not claimed

- **No micro-Doppler.** The helicopter class exists in the generator and in the classifier; the
  cue that separates a rotorcraft from a fixed wing on a real radar does not exist in this chain.
- **The alarm is still class-agnostic.** A bird, a helicopter and a drone raise it alike; the
  class is a display (`tests/unit/test_radar_class_wiring.py::test_naming_targets_changes_no_alarm`).
- Families **S5–S8** still do not exist, so this benign traffic is straight-line passes.

---

## 7. The fine-grid follow-up: the prediction held on all four numbers

`E1-radar-heli-fine` ran the same measurement on the grid the incumbent had used
(0.021–0.029), because §5's frozen point was worse only for want of passing
`--p-raise-grid`. The prediction fixed in the pre-registration's amendment was **p_raise 0.025,
0.00 false alerts/h, recall ≈ 0.714, median lead ≈ 10.7 s**:

| `p_raise` | H1 recall | recall @ 20 s | median lead | false alerts/h |
|---:|---:|---:|---:|---:|
| 0.021 | 0.841 | 0.048 | 12.5 | 1.75 |
| 0.023 | 0.841 | 0.048 | 12.5 | 1.75 |
| **0.025** | **0.714** | 0.016 | **10.7** | **0.00** |
| 0.027 | 0.714 | 0.016 | 10.7 | 0.00 |
| 0.029 | 0.619 | 0.016 | 8.6 | 0.00 |

**Right on all four.** The rule picked 0.025 and `configs/radar/demo_operating_point.json` now
holds it, so the demo is back to **median lead 10.7 s at 0.00 false alerts/h with recall 0.714**
— the incumbent's numbers, on a generator that now has a fourth class.

**And this settles §2 rather than merely agreeing with it.** The amendment set a falsification
threshold: if the four-class numbers differed from the three-class ones by more than **0.03
recall or 1.0 s of lead** at the same threshold, "no measurable change" would be wrong and would
have to be rewritten. Measured difference at every one of the five thresholds: **0.000 recall,
0.0 s of lead, 0.00 false alerts/h**. The curve is the same curve.

So the only cost of adding a helicopter class to this chain is the one the classifier paid
(`../E-radar-class-heli/`, then repaired in `../E-radar-class-v2/`). The alarm paid nothing, and
the 2.1 s of lead that §5 reported lost was mine, not the generator's.
