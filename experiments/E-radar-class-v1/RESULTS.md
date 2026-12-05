# E-radar-class-v1 — results

Pre-registration: `PREREGISTRATION.md` in this folder, written before any model was fitted, plus
its amendment of 2026-12-05 written before the second run. Raw: `final.json` (run 1, the default
`P1-v1` scenario set) and `../E-radar-class-v1-demoset/final.json` (run 2, the demo's
`P2-radar-centre-v1` geometry). Neither file has been hand-edited.

**One sentence:** on tracker output alone the three generator classes are separable well enough
to put a name on the radar tab — validation macro-F1 **0.9649** on the default scenario set and
**0.7888** on the geometry the demo actually shows — and the learned arm lost its pre-registered
decision rule on both, so the rule-based baseline ships and the learned arm is a reported
negative result. The gap between those two numbers, and the reason the second is lower, are the
findings worth keeping (§1b, §1c).

## 1. What was decided, by the rule fixed in advance

| | validation macro-F1 | CI95 over scenarios |
|---|---|---|
| `KinematicBaseline` (rule-based, nothing fitted) | **0.9649** | [0.8834, 1.000] |
| Multinomial logistic regression on the same 13 features | 0.9466 | [0.8479, 1.000] |

Margin **−0.0183** against a bar of **+0.03**, so `learned_ships = false` and the shipped arm is
the baseline. Rule 9 is satisfied in the direction the project prefers: the advanced model had to
beat the classical one and did not, which is a documented outcome rather than a failure.

Per class, validation, baseline: drone P 1.000 / R 0.971 / F1 0.986 (n 35), bird P 1.000 / R
1.000 / F1 1.000 (n 12), manned P 0.833 / R 1.000 / F1 0.909 (n 5).

## 1b. The second run, on the geometry the demo actually shows

The first run used `ScenarioSetConfig()` defaults. **The demo does not run that set**, and the
live source's own guard refused the frozen model for it (see the amendment in
`PREREGISTRATION.md`). Re-run verbatim on `P2-radar-centre-v1`:

| | validation macro-F1 | CI95 over scenarios | test (scored once) |
|---|---|---|---|
| `KinematicBaseline` | **0.7888** | [0.6204, 1.000] | **0.8219** [0.679, 0.982]; 0.8948 excluding the diagnostic scenarios |
| Logistic regression | **1.0000** | [0.6667, 1.000] | not scored (did not ship) |

Per class, validation, baseline: drone P 1.000 / R **0.792** / F1 0.884 (n 72), bird P 1.000 /
R 1.000 / F1 1.000 (n 14), manned P **0.318** / R 1.000 / F1 0.483 (n 7).

**The same code and split rule score 0.9649 and 0.7888 on two sets that differ only in where the
protected volume sits.** A classifier does not transfer between scenario sets, because the
generator places intruders to enter the volume and everything else to clear it — so moving the
volume changes the trajectories, and `range_mean_m` is one of the 13 features.

### 1c. The learned arm lost on a measurement artefact here, and that is recorded rather than used

On this set the margin is **+0.2112**, far above the +0.03 bar, so the decision came down to the
rule's second leg: the learned arm's bootstrap CI lower bound (**0.6667**) must exceed the
baseline's point estimate (0.7888). It does not, so the baseline ships.

**But that 0.6667 is an artefact, and it was measured as one.** `manned_aircraft` lives in only
**3 of the 30 validation scenarios**, and the bootstrap resamples *scenarios*; measured over
2,000 resamples, **4.1% contain no manned track at all**. `macro_f1` scores a class with no true
positives as 0.0, so a *perfect* classifier scores exactly 2/3 on those resamples — which is
precisely the 2.5th percentile the CI reports. The lower bound is therefore a property of the
metric on a rare class, not a statement about the model.

What follows, and what does not:

- **The decision is not revisited.** Changing a pre-registered rule after seeing which way it
  fired is exactly what pre-registration exists to prevent. The baseline ships.
- **The learned arm has still never cleanly won.** On the default set it lost on the *margin*
  (−0.018), which is no artefact. Only on the demo set did it win the margin and lose on this
  leg. So "the learned model is better" remains unestablished, not suppressed.
- **The rule is defective for a 3-class metric with a rare class**, and a v2 must fix the
  measurement before it can decide: score only the classes present in a resample, or require a
  minimum per-class support, and stratify the split so `manned` is not confined to 3 scenarios.
  That is a new pre-registration, not an edit to this one.

## 2. Dataset

448 tracks over 200 scenarios; **354 trainable** after the pre-registered purity filter (20
impure, 93 ambiguous, excluded and counted, not deleted). Trainable labels: drone 219, bird 74,
manned 61. Split by `scenario_id`, seed 20261205: **259 train / 52 val / 43 test**.

`n_unmatched_track_scans = 764`: track-scans the association could not tie to any entity. They
are counted rather than silently dropped.

## 3. The test split, scored exactly once

**macro-F1 1.000** over 43 tracks in 29 scenarios, every class perfect (drone n 26, bird n 8,
manned n 9). Reported twice per the pre-registration: excluding the 10 scenarios the feature
diagnostics saw, 1.000 over 42 tracks.

**This number is weaker than it looks, and the reason is arithmetic, not modesty.** Zero errors
in 43 tracks bounds the true error rate at roughly **7%** by the rule of three — the same
correction this project applied to "0.00 false alerts/h". The bootstrap CI of [1.000, 1.000] is
an artefact of there being no errors to resample, **not** a statement that the uncertainty is
zero. Read it as "no error was observed in 43 tracks", nothing more.

## 4. The four predictions, and the two that were wrong

| Prediction (written before the run) | Outcome |
|---|---|
| 1. `manned_aircraft` F1 > 0.95 for both arms — "speed alone separates it" | **Wrong.** F1 **0.909** for both arms: recall 1.000 but precision 0.833, i.e. something else is being called manned. n = 5 in validation, so one error moves it a lot. |
| 2. Drone-vs-bird F1 between 0.70 and 0.85 | **Wrong, and wrong optimistically for the project's comfort:** drone F1 0.986, bird F1 1.000. The d′ = 1.73 single-look estimate badly underrates a track, which averages many looks. |
| 3. The learned model will NOT clear the +0.03 bar | **Right** (−0.0183). The stated reason also held: the baseline already uses the only two cues that survive. |
| 4. The shuffle control will sit near 0.33 | **Not run** — see the deviation below. |

Prediction 2 being wrong is the interesting one: it means the pessimism in the pre-registration
came from reasoning about a single look when the unit of decision is a track.

## 5. Deviation from the pre-registration, recorded rather than quietly dropped

The pre-registration required a **20-permutation shuffle control** and said "if it does not
[beat all 20], nothing ships". The runner **skipped it**, recording
`"skipped": "the baseline ships and is not fitted, so there is nothing to shuffle"`.

That reasoning is sound for the shipped arm — permuting training labels cannot change a
predictor that never reads them, so the control carries no information about `KinematicBaseline`
— but two things follow and are stated plainly:

1. The pre-registered condition was written unconditionally, so this is a **deviation**, not an
   exemption that the document granted in advance.
2. The arm the control *would* have informed, the fitted logistic regression, therefore has
   **no shuffle control**. It did not ship, so nothing downstream rests on it; if a learned arm
   ever does ship, the control runs first.

## 6. What this does and does not say

- **It is a method demonstration** (rule 12 at its sharpest). The classifier and the scene come
  from the same simulator, and the 5 dB drone/bird RCS gap is a **constant the generator assigns
  per class**. Real RCS fluctuates and overlaps. Nothing here is a claim about real drones and
  birds, and the demo says so on screen.
- **Three classes, not four.** The radar frame has no elevation, so altitude — the generator's
  cleanest separator — is unobservable and three features were deleted before fitting. There is
  no rotor micro-Doppler either, so a helicopter and an aeroplane are one class, reported as
  `manned`. Naming one of the two would be a coin flip.
- **Turn rate is uninformative here**: families S1–S4 are straight-line passes, so every class
  measures ≈1 °/s and the generator's 40-vs-90 °/s separator never appears. S5–S8 do not exist.
- **No OOD arm.** No family is held out in v1, which is the obvious v2.
- **The class never reaches the risk engine.** `tests/unit/test_radar_class_wiring.py::
  test_naming_targets_changes_no_alarm` runs the live chain twice over 24 scans, with and
  without the classifier, and asserts the alarm stream is identical. The frozen false-alert rate
  was measured on a class-agnostic chain, so this is what keeps the number on screen true.
- **A live name rests on a prefix of a track**, while every figure above is over whole tracks. A
  track is not named before it has the 4 observations a training row needed, and the page prints
  how many scans each name was computed from.
