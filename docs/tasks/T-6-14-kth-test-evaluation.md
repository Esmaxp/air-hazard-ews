# T-6-14: the one-time KTH test evaluation (SC3's real-trained arm)

| Field | Value |
|---|---|
| TASK-ID | T-6-14 |
| Agent | eval-bench |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006) |
| Depends on | T-6-13's handoff **and** its explicit statement that every threshold and config is frozen. Do not start before both exist. |

## Objective

Evaluate the frozen KTH classifier on the 14 **test** recordings **once**, and report the result
with its uncertainty and its limits. This is the only task in the project allowed to read those
recordings' data.

**This task cannot be dropped** (lead note, 2026-12-02): SC3's honesty rests on this single run.
If Phase B runs out of time, T-6-15 (the demo panel) is sacrificed, not this.

## Why "once" is a hard rule, not a style preference

A test set read twice is a validation set. If you run the evaluation, see a disappointing number
and change anything upstream, the number stops meaning what the report will claim it means. So:

1. Confirm, before you read any test data, that `docs/handoffs/T-6-13.md` states the configs are
   frozen, and record the config hash and git commit you are evaluating.
2. Run the evaluation. Write the numbers down **before** interpreting them.
3. If something is wrong with the *code* (a crash, a shape error, an obvious bug), fix the code and
   re-run — and say in the report that you re-ran, why, and that no model or threshold changed.
   If something is wrong with the *result*, that is the result.

## Inputs

- `docs/knowledge/eval-bench.md`, `docs/LESSONS.md` (the 2026-12-02 entries).
- `docs/handoffs/T-6-13.md` and `docs/reports/kth-step1k-classifier.md` — the frozen model, its
  thresholds, its feature set and its validation numbers.
- `src/airews/eval/kth_split.py` — `load_kth_split("test")`. This task is the reason that function
  exists; nothing else calls it.
- `src/airews/eval/metrics.py` — use it, do not write new metric code.
- `src/airews/data/manifests/kth_split_v1.json` — raw labels, segment and edge counts per recording.
- `docs/handoffs/T-6-11.md` and `T-6-12.md` for the limitations you must carry into the report.

## Outputs

1. An experiment record under `experiments/<EXPERIMENT-ID>/` (JSON, machine paths redacted):
   per-segment and per-recording confusion matrices, per-class precision/recall/F1, macro-F1,
   balanced accuracy, ECE, the bootstrap distribution, the config hash, git commit and seed.
2. `docs/reports/kth-step1k-test.md`, structured so the course report can quote it directly.
3. `docs/handoffs/T-6-14.md`.

## What the report must contain

- **Per-segment and per-recording metrics, each labelled as such.** Test is 5,617 drone against
  **395 bird segments from 8 independent passes**; a per-segment number presented as if it were
  per target would overstate the result several-fold. Macro-F1 and balanced accuracy are the
  headline; plain accuracy alone is not acceptable at a 14:1 imbalance.
- **Bootstrap confidence intervals resampled over recordings, not segments** (T-6-11, open issue 3).
  Say how many resamples and with which seed. With 14 recordings the CI will be wide; a wide
  honest CI is the deliverable, not a problem to hide.
- **The metric reported twice: over all 14 test recordings, and over the 13 excluding recording 3.**
  Recording 3 was read during T-6-12's development, before the split existed (aggregate statistics
  only, no parameter fitted on it; see `experiments/E-tdoppler-v1/dev_summary.json`'s
  `test_split_check`). If the two numbers agree, say so with both figures — that is what closes the
  incident. If they differ materially, the 13-recording number is the one the report leads with.
- **What this test set cannot answer**, stated plainly: **D3, D4, D5 and black-headed gull have no
  test recordings at all**, so there is no per-type test claim for them; pigeon and raven are in
  train only; the mixed-gull recordings' effect is a validation-only result (T-6-13's control).
- **SC3 is only partially met, and the report says which part is missing.** SC3 asks for
  real-trained, synthetic-only and mixed arms side by side. Only the **real-trained** arm exists,
  because Step 2 (the micro-Doppler simulator) was cut from the sprint (ADR-005). Report the
  real-trained arm as measured and the other two as **"not run — Step 2 cut"**, with no estimate
  substituted for them. Do not quote the KTH paper's numbers as a stand-in.
- Calibration on test (ECE) next to the validation ECE, with SC4's 0.05 target named and the
  measured number given whether or not it is met.
- CPU latency per sample and the total evaluation time.

## Constraints

- **Score the test data exactly once**, through `iter_segments(rid, cache_dir, include_edge=False)`.
  Exclude edge-flagged segments, as training did.
- **The segment-overlap audit is not a second evaluation, and it is required** (lead ruling,
  2026-12-02, resolving the conflict T-6-13's handoff raised against the first wording of this
  card, which said "read test data exactly once"). Hashing a segment produces no score, no
  threshold and no model decision, so it cannot leak a result back into a choice — the thing the
  once-only rule exists to prevent. Run
  `python -m scripts.audit_kth_segment_overlap --include-test --i-am-eval-bench-after-freeze`
  **before** the scoring run (~10 s), and report what it found whether or not it found anything.
  Prefer hashing inside the same pass if that is cheap; do not skip the audit on the grounds that
  this card appeared to forbid it. **Reason it cannot wait:** two bit-identical collisions already
  exist among the 86 train+val recordings — recordings 88 and 98 are the same 33 segments under two
  different species labels, and recording 105's segments 114-119 are recording 104's 300-305 — both
  verified independently by the lead. A test-side collision is therefore likely, and discovering one
  after the single scoring run is spent is the expensive order. If the audit finds a test/train
  collision, report the metric with and without the affected segments, the way recording 3 is
  already handled.
- **Re-fit the frozen configuration unchanged; do not re-select, re-tune or re-threshold.** (Reworded
  2026-12-02 after qa-reviewer T-6-13: the earlier "do not re-fit" forbade the only available path,
  because **no model artefact was ever exported** - fitting the frozen configuration from scratch
  takes about 21 s and is the intended route.) If you believe the model should change, write it in
  the handoff for the owner; do not change it.
- **The frozen config hash is NOT a configuration check, so do not use it as one** (qa-reviewer
  T-6-13, F-13-03). It covers only the human-readable `FROZEN` dict: it does **not** pin
  `max_iter=200`, the spectrogram / t-Doppler configuration, or the calibration splitter. Two of the
  ten baseline evidence JSONs carry no hash at all, and `overlap_impact.json` carries a *different*
  hash over `{model, seed, cap}` - so the handoff's "printed in every `*.json`" is false. Instead:
  assert the frozen table **item by item**, and record the git commits of `src/airews/classify/`,
  `src/airews/imgproc/features.py` and `src/airews/dsp/spectrogram.py`. Note also that
  `FROZEN["calibration"]`'s `GroupKFold(5)` string **is wrong** - the code uses
  `StratifiedGroupKFold` (`kth_baseline.py:502-506`). Trust the code, not the string; the owner has
  decided not to re-freeze over it.
- **Pass `--results-dir` (your own experiment directory) and `--model hist_gb` explicitly on every
  invocation.** `scripts/train_kth_baseline.py:731-732` defaults `--results-dir` to
  `experiments/E4-kth-baseline-v1` and `--model` to `random_forest`, so a bare `… final --work-dir
  <w>` silently overwrites the committed `final.json` with a different model, in place, under the
  frozen experiment id (qa-reviewer T-6-13, F-13-13).
- **Three facts you are owed before you start**, so you do not spend the scoring run discovering them:
  (a) the test recordings' **raw labels, segment counts and edge counts are already committed** in
  `src/airews/data/manifests/kth_split_v1.json`, so this run is not blind and the report must not
  imply it is; (b) **test recording 92 is the mixed-gull recording**, which closes the gap report
  Section 8.3 flags; (c) qa-reviewer T-6-10/T-6-11 hashed every non-edge segment of all 130
  recordings and found that **no test recording shares a single segment with any other recording**,
  so your mandatory pre-scoring audit should find **zero** collisions - if it finds one, something
  has changed since 2026-12-02 and you should stop and hand back rather than score.
- **Carry two upstream findings into the test report**, not as pointers but as stated results:
  report Section 9.2 (the baseline calls 91% of target-free noise `drone` at mean confidence 0.83,
  so **detection must gate classification**) and Section 11 (the content-level duplicates). The test
  report is what a reader will quote.
- Do not touch `src/airews/classify/`, `dsp/`, `imgproc/` or `data/`. You own `eval/`,
  `experiments/` and `docs/reports/`.
- Pass a `numpy.random.Generator` explicitly; no global seeds.
- `python -m <tool>`, never a venv `.exe` shim. Set `PYTHONPATH` to your own worktree
  (`<worktree>/src;<worktree>`) and `AIREWS_DATA_ROOT` to the main checkout's `data/`, or you will
  silently evaluate main's code instead of the merged model.
- Do not commit data, cache files or weights.

## Acceptance

- `python -m pytest tests -q` green (baseline at dispatch: 543 passed, 3 xfailed — check it, it moves).
- The report contains both the all-14 and the without-recording-3 figures.
- The segment-overlap audit ran with `--include-test` and its result is in the report, including
  the case where it found nothing.
- Every CI says what it resampled over.
- The handoff states that the test recordings were read once, by this task, after configs froze,
  and names the config hash evaluated.
- No number in the report is rounded in our favour, and no number from the KTH paper appears as ours.

## Do not

- Do not run the evaluation more than once per frozen config, and do not "peek" before T-6-13 is done.
- Do not tune anything, including a decision threshold, on these recordings.
- Do not report a synthetic-only or mixed arm you did not train.
- Do not claim field performance. Every result in this project is a simulation-validated method, and
  this one is a measurement on 14 recordings of one radar on a few days of weather.
