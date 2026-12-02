# T-6-12: KTH spectrogram pipeline and time-Doppler image processing

| Field | Value |
|---|---|
| TASK-ID | T-6-12 |
| Agent | signal-processing |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006) |
| Depends on | T-6-10 (loader). T-6-11 may run in parallel; you need the split only to avoid reading test recordings. |

## Objective

Turn real KTH `RawSegment`s into `SpectrogramSample`s, then process those spectrograms **as images**
and extract handcrafted features from them.

This is one of the three image-processing contributions the course requires (CLAUDE.md, "Image-processing
contribution" item 2), so **every intermediate image must be returned, not just the final features** --
T-6-15 puts them on screen. Treat "the stages are visible" as a functional requirement, exactly as
`src/airews/video/stages.py` does for the video chain.

## Inputs

- `docs/knowledge/signal-processing.md`, `docs/LESSONS.md`.
- `contracts/signal.py`: `RawSegment` (complex `(5, 256)`, `range_m`, `t_s`, `edge_flag`, `raw_label`,
  `recording_id`, `segment_idx`, `paper_split`) and `SpectrogramSample`, whose fields fix what you
  must record: `range_cells`, `azimuth_index_range`, `stft_window`, `stft_nperseg`, `stft_hop`,
  `normalization`, `radar_params`, `source="real_kth"`.
- `src/airews/data/kth.py` (T-6-10) and `docs/handoffs/T-6-10.md`.
- CLAUDE.md "Real data: KTH 77 GHz FMCW" for the radar parameters that go into `radar_params`:
  77 GHz, 160 MHz bandwidth (~1 m range resolution), **17 kHz PRF**, mechanically scanning,
  18 deg in 70 ms, 10 Hz scan rate, ~1 deg beamwidth.
- `src/airews/imgproc/` (your own CFAR, morphology and CCL from T-1-01) as the house style and, where
  it fits, as reusable code.

## Outputs

1. `src/airews/dsp/spectrogram.py`
   - STFT of a segment's azimuth samples into a time-Doppler map, per range cell and/or over a
     chosen cell set; the KTH paper used **azimuth indices 54-203** -- use that as the default and
     record it in `azimuth_index_range`, marked `[A]` with the reason (it is the paper's choice, not
     a measurement of ours).
   - Window, `nperseg`, `hop` and normalization are **parameters with `[A]` defaults**, every one of
     them written into the returned `SpectrogramSample`. A number that is not in the contract object
     cannot be reproduced later; that is the point of those fields.
   - State in the docstring what the Doppler axis means physically at 17 kHz PRF, and **that rotor-tip
     Doppler can alias** at this PRF (CLAUDE.md). If the unambiguous velocity interval cuts off blade
     flashes, say so with the arithmetic; do not quietly plot it.
   - A `dataset_version`-carrying path from `RawSegment` to `SpectrogramSample` with no label logic
     in it: this module must work without ever reading `raw_label`.
2. `src/airews/imgproc/tdoppler.py` -- the image-processing chain on the spectrogram:
   - normalization -> thresholding (global/Otsu **and** a 2D CFAR variant in the time-Doppler plane)
     -> morphological opening/closing -> connected components;
   - a stages object (mirroring `video/stages.py`) returning every intermediate array;
   - **Scope note, from CLAUDE.md "Do NOT":** there is no CFAR *plot extraction* on KTH segments
     (they are target-centred, 5 range cells, no scene). 2D CFAR here is image processing on a
     spectrogram to isolate the micro-Doppler signature; say that in the module docstring so no
     later reader mistakes it for scene detection.
3. Handcrafted features, in the same file or a sibling `features.py`, each documented with what it
   is meant to capture and marked `[A]`. Reasonable candidates for drone vs bird: Doppler bandwidth
   and centroid, spectral entropy, body-to-micro-Doppler energy ratio, and a **cadence/periodicity**
   measure (rotor blade flash rate vs wingbeat rate) -- the physically motivated one, so do not skip
   it. These feed T-6-13's baseline, which must be beaten by any CNN (CLAUDE.md rule 9).
4. Unit tests that skip without `data/kth/`, plus tests on **synthetic inputs** that run anywhere:
   a pure tone must land in the right Doppler bin, a known chirp must produce the expected
   bandwidth, an all-noise input must produce no component after morphology. These are the tests
   that will still work when the dataset is absent.
5. `docs/handoffs/T-6-12.md`, naming the `[A]` defaults you chose and the ones you measured.

## Constraints

- **Do not read any test-split recording.** Get the split from `src/airews/eval/kth_split.py`
  (T-6-11) if it exists; if it does not exist yet, develop on **train recordings only** and say in
  the handoff which recording ids you touched (rule 11).
- Exclude **edge-flagged** segments (`RawSegment.edge_flag`) from anything you tune on: their
  content is noise fill whose provenance ADR-002 still lists as an open question.
- Choose every parameter on train/validation data. Nothing in this task is allowed to look at test.
- Pass `numpy.random.Generator` explicitly; no global seeds (`tests/planted_bugs/` enforces it).
- `python -m <tool>`, never a venv `.exe` shim.
- You own `src/airews/dsp/` and `src/airews/imgproc/`. Do not edit `src/airews/data/`,
  `src/airews/eval/`, `src/airews/classify/` or `src/airews/stream/`.
- Do not commit data or cache files.

## Acceptance

- `python -m pytest tests -q` green (baseline: 372 passed, 3 xfailed).
- A `SpectrogramSample` built from a real train recording validates against the contract with
  **every** STFT/normalization field populated -- no placeholder strings.
- The synthetic-input tests above pass, so the chain is verified independently of the dataset.
- The handoff shows one worked example end to end: recording id, segment index, the parameter set,
  and what the chain produced at each stage.

## Do not

- Do not classify anything (T-6-13) and do not touch the KTH classifier.
- Do not apply this chain, or anything derived from it, to video. The KTH micro-Doppler path never
  sees video (ADR-003 Section 4, unchanged).
- Do not report a number you did not measure, and do not present the paper's figures as ours.
