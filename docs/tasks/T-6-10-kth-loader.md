# T-6-10: KTH 77 GHz loader, label map and per-recording cache

| Field | Value |
|---|---|
| TASK-ID | T-6-10 |
| Agent | data-curator |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006). First task of the KTH branch; T-6-11..T-6-15 depend on it. |

## Objective

Make the real KTH recordings loadable as `contracts.RawSegment`s, with the ADR-002 label map
applied, cheaply enough that later tasks can iterate without re-reading 1.5 GB each time.

## What the lead has already verified (do not redo, do record in the data card)

- `data/kth/data_SAAB_SIRS_77GHz_FMCW.mat`, **1,500,217,675 bytes**.
- **md5 measured locally 2026-12-02: `5d4f212f27811a0b86049701894e1d46` — matches the record page
  value [V].** The data card's `Status: pending download test` and its "md5 (local, measured):
  _to fill after download_" line are now answerable; update both.
- The file header reads `MATLAB 5.0 MAT-file, Platform: PCWIN64, Created on: Thu Sep 16 09:43:03
  2021`. So it is **not** v7.3/HDF5: `scipy.io.loadmat` reads it and `h5py` is not needed. The
  ROADMAP's open question about v7.3 is closed.

## The risk this task must solve, not just work around

A v5 `.mat` is read whole: `scipy.io.loadmat` has no lazy path for a cell array, so one call
materialises all 130x6 cells (75,868 complex segments) at once. Measured context: this machine ran
out of memory today and the OS reaper killed a background server. So:

1. **Measure peak RSS** of a single full `loadmat` and report the number. If it does not fit
   comfortably, say so plainly rather than assuming a bigger machine.
2. **Convert once, read many.** Write a one-time conversion that produces a per-recording cache
   under `data/kth/cache/` (gitignored), e.g. one `.npy` per recording for the complex segment
   block plus a single small metadata table (label, range-to-centre, time, paper-split column,
   edge flag) as `.parquet` or `.json`. Every later task reads the cache, never the `.mat`.
   Record the cache layout and its total size in the data card.
3. The loader API must work **per recording**, so T-6-12/T-6-13 can stream: do not offer a function
   whose only mode is "load everything".

A documented "it does not fit in RAM, here is the streaming conversion" is a successful outcome.
An undocumented 6 GB allocation that works on your machine is not.

## Inputs

- `docs/knowledge/data-curator.md`, `docs/LESSONS.md` (read the two 2026-12-02 entries on merge
  status and on unmerged tests), `docs/data_cards/kth_77ghz.md`, `docs/LICENSES.md`.
- `docs/decisions/ADR-002-kth-label-map-split-background.md` — the label map and split rules are
  decided there; implement them, do not re-decide them.
- `contracts/` (`RawSegment`), `src/airews/data/halmstad.py` and `visual_extra.py` as the house
  style for a loader (explicit `data_root`, skips cleanly when data is absent, no global state).
- CLAUDE.md "Real data: KTH 77 GHz FMCW" for the cell-matrix column meanings and radar parameters.

## Outputs

1. `src/airews/data/kth.py`:
   - open the `.mat` (or the cache), yield `RawSegment`s per recording;
   - `recording_id` = **row index 0-129** of the cell matrix (ADR-002; 0-based, per the T-0-02c
     F-07 correction);
   - apply the ADR-002 label map: `D1-D6 -> drone`; `seagull, black-headed gull, pigeon, raven,
     heron -> bird`; mixed gulls `-> bird` **with `mixed_species=true`**; `human_walk, human_run
     -> human`; `CR -> none` (calibration target, not a classifier class);
   - expose the **column 6 edge flag** per segment so T-6-13 can exclude edge-flagged segments
     from training (ADR-002 Section 3), and the **column 5 paper split**, labelled clearly as
     "paper split, comparison only, not our split";
   - take an explicit `data_root`; raise a clear error naming the missing path, never a bare
     `FileNotFoundError` on an internal path.
2. `docs/data_cards/kth_77ghz.md` updated: status **verified**, the measured md5 above, the MAT
   version finding, the cache layout and size, **recording counts per raw label and per project
   class**, the `mixed_species` recording count, and the peak-RSS measurement.
3. ADR-002 Section "Open question 1" (edge segment provenance): report what the paper text and the
   record page actually say about whether the column-6 noise fill was **measured or generated**.
   If the sources do not settle it, write "unresolved" — do not infer it from the data's statistics
   alone, and never call generated fill real background.
4. Unit tests that skip when `data/kth/` is absent, plus at least one test that runs without the
   dataset (the label map is a pure function: test it exhaustively against the ADR-002 table).
5. `docs/handoffs/T-6-10.md`.

## Constraints

- `python -m <tool>`, never a venv `.exe` shim (Windows Application Control).
- Do not commit data, the cache, or weights. `data/kth/cache/` must be gitignored.
- Only `data/`, `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md` are yours. The split
  itself is **not** yours: `src/airews/eval/splits.py` already provides
  `split_kth_recordings(recording_ids, rng, label_of_recording, fractions)` with a recording-range
  check and a no-overlap assert (recovered onto main 2026-12-02). Your job is to supply the
  `label_of_recording` mapping it needs; T-6-11 freezes the manifest.
- Pass a `numpy.random.Generator` explicitly if you need randomness at all; no global seeds
  (`tests/planted_bugs/` now enforces this on main).
- KTH is CC BY 4.0 and **requires attribution** (Karlsson, Jansson, Hamalainen, RadarConf 2022) —
  check that `docs/LICENSES.md` carries it.

## Acceptance

- `python -m pytest tests -q` green (372 passed, 3 xfailed is the current baseline).
- A recording can be loaded by `recording_id` without reading the whole `.mat`, demonstrated by
  the peak-RSS measurement.
- Every count in the data card was measured by your code, not copied from the paper or from
  CLAUDE.md. Where your count disagrees with CLAUDE.md's figures (130 recordings, 75,868 segments,
  67 edge segments), report both and say which you trust and why.
- Status in the data card is `verified`, with the date.

## Do not

- Do not use the paper split (column 5) as our split.
- Do not touch `src/airews/eval/`, `src/airews/dsp/` or `src/airews/classify/`.
- Do not train anything. Do not build spectrograms (that is T-6-12).
- Do not report a number you did not measure.
