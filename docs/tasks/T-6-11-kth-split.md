# T-6-11: freeze the KTH recording-level split manifest

| Field | Value |
|---|---|
| TASK-ID | T-6-11 |
| Agent | eval-bench |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006) |
| Depends on | T-6-10. Do not start before `docs/handoffs/T-6-10.md` exists and the KTH data card says `verified`. |

## Objective

Produce **one frozen, reproducible split** of the 130 KTH recordings that every later task reads,
so that no one ever re-splits and no one ever sees the test recordings before configs are frozen.

This task is deliberately small, because most of it already exists.

## What already exists (use it, do not rewrite it)

`src/airews/eval/splits.py` (recovered onto main 2026-12-02, 45 tests green) provides:

- `split_kth_recordings(recording_ids, rng, label_of_recording, fractions=None)` -- recording-level,
  class-balanced via `stratified_split`, default 0.7/0.15/0.15, raises if a `recording_id` is
  outside `[0, 130)` or repeats;
- `assert_no_overlap(splits)` and `SplitOverlapError`;
- `KTH_N_RECORDINGS`.

Your job is the **manifest and the discipline around it**, not the algorithm. If you believe the
algorithm is wrong, say so in the handoff and stop; do not silently change a function that other
tests depend on.

## Outputs

1. `src/airews/eval/kth_split.py`: a thin, well-documented module that
   - builds `label_of_recording` from T-6-10's loader (project class per recording),
   - calls `split_kth_recordings` with an **explicit seed**,
   - writes and re-reads the manifest,
   - exposes `load_kth_split(split: Literal["train","val","test"]) -> tuple[int, ...]` as the single
     entry point the rest of the project uses.
2. `src/airews/data/manifests/kth_split_v1.json`. **Ownership note:** that directory belongs to
   `data-curator`; the lead grants you this one file so all split manifests stay discoverable in
   one place. Touch nothing else in it. Follow the existing shape of
   `visual_extra_aod4_split_v1.json`: `manifest_version`, `task`, `source` (name, DOI, version,
   licence, file name, size in bytes, md5 `5d4f212f27811a0b86049701894e1d46`, card path), `seed`,
   `split_fractions`, `split_unit: "recording_id"`, then the per-split recording id lists.
   Add per-split, per-class **recording** counts and per-split **segment** counts.
3. `docs/handoffs/T-6-11.md`.

## Rules this split must obey (ADR-002 Section 3 and CLAUDE.md rules 6 and 11)

- **Split unit is the recording** (`recording_id`, row index 0-129). Never by segment: the 75,868
  segments of one recording are ~15 ms slices of the same pass of the same target, so a
  segment-level split leaks almost perfectly. Assert no `recording_id` spans two splits.
- **Human and CR recordings stay outside train, validation and test.** List them separately in the
  manifest as `excluded_recordings` with the reason per ADR-002 (CR is the amplitude calibration
  target, not a classifier class).
- **Class balance at recording level.** If a project class or a raw label has too few recordings to
  appear in every split, the manifest and the handoff must **say which class is absent from which
  split**. ADR-002 allows merging; it does not allow silence.
- **The paper split (column 5) is not our split.** It may be recorded in the manifest for later
  comparison, clearly keyed as `paper_split_reference`, together with the result of the overlap
  test ADR-002 requires before it may be used even for comparison.
- **Support the controls T-6-13 will run:** keep each recording's raw label in the manifest so a
  **leave-one-drone-type-out** split (hold out D1..D6 one at a time) can be derived from it without
  a new split, and so the label-shuffle control can be run on the same recordings.
- Pass a `numpy.random.Generator` built from the manifest's own seed; no global seeds.
- The manifest is **frozen** once written. A later change means a new file (`_v2`) plus a line in
  the handoff saying why; it never means editing `_v1` in place.

## Acceptance

- `python -m pytest tests -q` green (baseline: 372 passed, 3 xfailed).
- A test asserts no recording appears in two splits, and a test asserts the loader refuses an
  unknown split name.
- A test asserts the manifest round-trips: re-running the split with the recorded seed reproduces
  the recorded lists exactly (SC1/SC5).
- The handoff states the test-set recording ids **and that nothing has read their data yet**.

## Do not

- Do not compute any accuracy, feature or spectrogram. This task produces lists, nothing else.
- Do not read the test recordings' data at all, not even to count segments, unless the count comes
  from T-6-10's metadata table rather than from the signal.
- Do not edit `src/airews/data/*.py`, `src/airews/dsp/` or `src/airews/classify/`.
- Do not tune anything. There is nothing here to tune (rule 11).
