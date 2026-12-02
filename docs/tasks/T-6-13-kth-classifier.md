# T-6-13: real-trained KTH classifier -- handcrafted baseline (CNN is a gated stretch)

| Field | Value |
|---|---|
| TASK-ID | T-6-13 |
| Agent | classifier-ml |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006 as amended 2026-12-02) |
| Depends on | T-6-11 (frozen split) and T-6-12 (spectrograms + features). Do not start before both handoffs exist. |

## Objective

Train and report a **drone vs bird** classifier on the **real** KTH recordings, with a
recording-level split, so that SC3's real-trained arm exists and is honest.

## Scope decision you must respect (ADR-006 Section 4a, owner decision 2026-12-02)

**The handcrafted-feature baseline is the deliverable. The CNN is a gated stretch.**

Start the CNN only when all of these are true:

1. the handcrafted baseline is trained, evaluated on validation, and written up;
2. the label-shuffle control has been run and sits at chance;
3. `python -m pytest tests -q` is green;
4. there is still time in the same working day.

If any is false, **stop and report the baseline alone.** That is a complete, acceptable outcome, not a
shortfall: CLAUDE.md rule 9 makes the classical baseline the bar a learned model must clear, and
ADR-005 Section 6's kill criterion names "handcrafted features go into the surrogate" as a successful
documented result. Do not spend the baseline's time on the CNN.

## Inputs

- `docs/knowledge/classifier-ml.md`, `docs/LESSONS.md` (read the 2026-12-02 entries),
  `docs/handoffs/T-6-21.md` (the recipe lessons from the visual classifier, especially what did **not**
  help), `docs/handoffs/T-6-11.md` and `T-6-12.md`.
- `src/airews/eval/kth_split.py` -- the **only** way to obtain split membership.
- `src/airews/dsp/`, `src/airews/imgproc/tdoppler.py` -- spectrograms and features (read-only).
- ADR-002: the label map, the excluded classes, and the required controls.
- `src/airews/eval/metrics.py` -- use it rather than writing new metric code.

## Outputs

1. `src/airews/classify/kth_features.py` (if any glue is needed) and `src/airews/classify/kth_baseline.py`:
   a classical classifier (SVM and/or random forest) over T-6-12's handcrafted features. Report which
   you chose and why, on validation.
2. **Trivial baselines first**, in the same table: majority class, and a single best feature with a
   threshold. A model that does not beat these is reported as such.
3. **Controls, all three, and all reported even when they are unflattering:**
   - **label shuffle** -- retrain on shuffled labels; accuracy must sit at chance. A shuffle control
     above chance means leakage, and then the result is void: say so and find the leak;
   - **leave-one-drone-type-out** -- hold out D1..D6 one at a time, derived from the raw labels in
     T-6-11's manifest (no new split);
   - **mixed-gull sensitivity** -- metrics with and without the `mixed_species=true` recordings
     (ADR-002 Section 2a).
4. Calibration: reliability curve and **ECE** on validation (SC4's target is 0.05; report the number
   whether or not it is met).
5. `docs/reports/kth-step1k-classifier.md`: per-class precision/recall/F1, the confusion matrix, the
   baseline table, the three controls, ECE, CPU latency per sample, the experiment ID, config hash, git
   commit and seed(s). State how many seeds were run.
6. `docs/handoffs/T-6-13.md`, and an experiment record under `experiments/`.
7. **If and only if the gate in the scope section opened:** a small CNN on the spectrogram images, same
   split, same controls, compared against the baseline on validation. If it does not beat the baseline,
   the kill criterion fires: keep the baseline, report the negative result, do not retry with a bigger
   model.

## Constraints

- **Validation only.** Nothing in this task touches the test recordings; the one-time test evaluation is
  T-6-14's, after configs are frozen (CLAUDE.md rule 11). Choose every threshold on validation, then
  freeze it and say so in the handoff.
- **Exclude edge-flagged segments from training** (ADR-002 Section 3), and exclude human and CR
  recordings from train/val/test entirely.
- Segments are **not** independent samples: many come from one pass of one target. Aggregate per
  recording when you report, and say explicitly whether a metric is per segment or per recording. A
  per-segment accuracy presented as if it were per target would be the easiest way to overstate this
  result.
- Pass a `numpy.random.Generator` / explicit torch seed; no global seeds (`tests/planted_bugs/`
  enforces it on main, and the accepted exception list is not to be extended -- see the T-6-21 handoff).
- No Ultralytics. CPU-only is fine; report training time.
- **The KTH classifier is never applied to video** (ADR-003 Section 4). Do not import anything from
  `src/airews/video/` and do not add a video path.
- You own `src/airews/classify/`. Do not edit `dsp/`, `imgproc/`, `eval/` or `data/`.
- Do not commit weights or data.

## Acceptance

- `python -m pytest tests -q` green (baseline: 372 passed, 3 xfailed).
- The baseline beats both trivial baselines on validation, or the negative result is reported.
- The label-shuffle control is at chance, with the number shown.
- Every number in the report carries its experiment ID and config hash; no number is rounded in our
  favour, and no number from the KTH paper is presented as ours.
- The handoff names the test recordings as still untouched.

## Do not

- Do not start the CNN before the gate above opens.
- Do not touch the test split, in any dataset.
- Do not use the paper split (column 5) for training or validation.
- Do not report a number you did not measure.
