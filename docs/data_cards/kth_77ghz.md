# Data card: KTH 77 GHz FMCW radar measurements (drones, birds, humans)

Status: **verified** 2026-12-02 (file downloaded, md5 matched, every count below reproduced from the file by our own code; task T-6-10)
Owner: `data-curator`. Draft written by the lead from the record page and the reference paper; completed at T-6-10, where the whole file was read once and the per-recording cache was built.

Tags: `[V]` checked on the record page, `[P]` stated in the reference paper (not yet reproduced from the file), `[A]` assumption.

## Identity
| Field | Value |
|---|---|
| Title | Radar measurements on drones, birds and humans with a 77GHz FMCW sensor |
| Creator | Alexander Karlsson, KTH Royal Institute of Technology |
| Pinned version | **v1.0**, Zenodo DOI 10.5281/zenodo.5511912, published 2021-09-16, last modified 2022-05-10 [V] |
| File | `data_SAAB_SIRS_77GHz_FMCW.mat`, 1.5 GB [V] |
| md5 (record page) | `5d4f212f27811a0b86049701894e1d46` [V] |
| md5 (local, measured) | `5d4f212f27811a0b86049701894e1d46` — **matches the record page** [V 2026-12-02], 1,500,217,675 bytes |
| Download URL | https://zenodo.org/records/5511912/files/data_SAAB_SIRS_77GHz_FMCW.mat?download=1 |
| Download date | 2026-11-30 (local file mtime); md5 re-verified 2026-12-02 and again by `build_cache`, which records it in the cache index |
| Local path | `data/kth/data_SAAB_SIRS_77GHz_FMCW.mat` (git-ignored) |
| Licence | CC BY 4.0 [V]. Attribution required |
| Citation | A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE Radar Conference (RadarConf22), 2022 |

### Other DOIs seen (not pinned)
| DOI | What we know | Status |
|---|---|---|
| 10.5281/zenodo.5511911 | Concept DOI (all versions); listed as "is version of" by researchdata.se | [V] via catalogue |
| 10.5281/zenodo.5896641 | Version record on researchdata.se; description says v1.0 (`.mat`) and v2.0 (`.npy`) hold identical data | [V] via catalogue; files not checked |
| 10.5281/zenodo.5845259 | Cited as the data reference [12] in the paper | Not reachable from this session; not checked |

**Why v1.0 is pinned:** it is the only version whose file name, size and md5 were read on the record page. The `.npy` version is said to hold the same data, but its checksum is unverified.

## Sensor [P] unless marked
| Parameter | Value |
|---|---|
| Radar | SAAB SIRS 1600, FMCW, mechanically scanning |
| Carrier | 77 GHz [V] |
| Bandwidth | 160 MHz, range resolution about 1 m [V] |
| PRF | 17 kHz [V] |
| Scan | 18 deg in 70 ms, 10 Hz scan rate [V]; field of view ±9 deg |
| Azimuth beamwidth | 1 deg |
| Dwell time | 9 ms total, of which about 4 ms inside the 3 dB beamwidth |
| Output power | 10 mW |
| Segment | 256 azimuth samples = about 15 ms = about 3.9 deg [V] |

The paper's "about 4 ms in the 3 dB beam" agrees with our derived value (about 3.9 ms, about 66 of 256 samples).

## Structure [V]
- 130 x 6 cell matrix, `scipy.io.loadmat(path)['data']`. Each row is one measurement (= one recording, `recording_id` = row index 0-129).
- 75,868 segments in total.
- Columns:
  1. label
  2. complex data, 1280 x n (reshape each column to 5 range cells x 256 azimuth samples)
  3. range (m) to the centre range cell
  4. time (s) to the segment centre (azimuth index 128); about 100 ms between segments, with gaps
  5. paper split (1 train, 2 val, 3 test)
  6. edge flag (67 segments, noise-filled)
- Labels (15): D1 DJI Matrice 200 V2, D2 DJI Mavic 2 Pro, D3 DJI Phantom 3, D4 custom FPV, D5 custom Tarot 680 Pro frame, D6 Syma X23W, human_walk, human_run, seagull, pigeon, raven, black-headed gull, seagull + black-headed gull mixture, heron, CR (corner reflector, 100 m² RCS at 77 GHz).

## Measured counts [V 2026-12-02, T-6-10]

Every number here was produced by `airews.data.kth` from the pinned file, not copied from the
paper. They are asserted in `tests/unit/test_data_kth.py` (`MEASURED_SEGMENTS_PER_RAW_LABEL`,
`MEASURED_RECORDINGS_PER_RAW_LABEL`), so a cache rebuilt from a different file fails the suite.

| Raw label | Recordings | Segments |
|---|---|---|
| D1 | 8 | 6,921 |
| D2 | 9 | 9,555 |
| D3 | 4 | 10,212 |
| D4 | 4 | 8,735 |
| D5 | 4 | 12,093 |
| D6 | 15 | 11,252 |
| human_walk | 7 | 4,529 |
| human_run | 4 | 1,499 |
| seagull | 34 | 2,550 |
| black-headed gull | 11 | 4,364 |
| seagull and black-headed gull | 4 | 440 |
| heron | 5 | 387 |
| pigeon | 1 | 32 |
| raven | 1 | 19 |
| CR | 19 | 3,280 |
| **Total** | **130** | **75,868** |

By ADR-002 split group:

| Group | Recordings | Segments | Role |
|---|---|---|---|
| drone | 44 | 58,768 | classifier class `drone` |
| bird | 56 | 7,792 | classifier class `bird` |
| human | 11 | 6,028 | not a classifier class; frozen OOD |
| reflector | 19 | 3,280 | not a classifier class; calibration |

- **The file reproduces the paper's Table I exactly** (per drone type and per group), so the
  paper's segment counts are now `[V]`, not `[P]`.
- Edge-flagged segments: **67** in total, matching the record page.
- Class imbalance: drones are 77% of all segments, and at **recording** level the extremes are
  1 pigeon and 1 raven recording against 34 seagull recordings. Splitting is therefore by
  recording and class-balanced (CLAUDE.md rule 6); a class with one recording cannot appear in
  more than one split, which is what ADR-002 Section 3 has to resolve (T-6-11).
- **Column 5 (the paper's split) mixes every single recording across its three splits**:
  all **130** recordings span more than one split value, with 57,868 / 9,000 / 9,000 segments in
  values 1 / 2 / 3. It is therefore unusable as our split - a segment-level split leaks the same
  target, the same pass and the same aspect angle between train and test - and it is kept only
  to reproduce the paper's own numbers for comparison (ROADMAP 5.6 rule 4, ADR-002 Section 3).
  `paper_split_spans_recordings()` returns this report; it is a test, not a claim.

## Access and memory [V 2026-12-02, T-6-10]

The single variable `data` is stored as **one zlib-compressed element** (1,500,217,539 bytes
inflating to 1,555,188,824), so **no reader can seek to one recording**: the bytes of recording
42 only exist after everything before them has been inflated.

| Access path | Time | Peak working set |
|---|---|---|
| `scipy.io.loadmat` of the whole file | 13.3 s | **1,564 MB** (commit peak 1,760 MB) |
| `kth_matfile.iter_cell_array` streaming pass | ~18 s | ~120 MB |
| `open_recording(rid)` from the cache (`np.load(mmap_mode="r")`) | milliseconds | one recording's pages |

So a full `loadmat` **does** fit on the project machine (16 GB, typically 3-6 GB free): the
pre-T-6-10 worry that it would need several GB was an overestimate, and that is now measured
rather than assumed. The cache still earns its place, because without it every task would pay
13 s and 1.5 GB per pass, and the segment loop would hold the whole dataset resident.

**Cache layout** (`data/kth/cache/v1/`, git-ignored, built once by
`python -m airews.data.kth build --data-root data`):

- `rec_000.npy` ... `rec_129.npy`: one recording each, `complex128`, shape
  `(n_segments, 5, 256)`, C-order, so a segment slice is contiguous and memory-mappable.
- `index.json`: cache and dataset version, source filename, size, md5 **and whether it was
  verified**, creation time, licence line, and per recording: `recording_id`, raw label, ADR-002
  group and classifier class, mixed-species flag, role, segment count, sha256 of the `.npy`,
  per-segment range / time / paper-split / edge-flag vectors.
- Total size **1.5 GB** (the same payload as the `.mat`, uncompressed and unpacked).

**Verified against the source, not just self-consistent:** for recordings 0 (`D1`), 67
(`pigeon`) and 129 (`CR`) the cached array is **bit-identical** to what `scipy.io.loadmat`
returns for the same recording, including dtype (`complex128`) and segment count.

**The `reshape(5, 256)` assumption is tested, not assumed** [A -> V]: under this layout the
mean power across the five range cells peaks at the **centre** cell (index 2, 0-based) for
target recordings, about 10 dB above the outer cells, which is what a target-centred dataset
must look like; under the interleaved alternative the five cells are indistinguishable.

## Paper processing (for comparison, not a requirement) [P]
- 150 of 256 azimuth samples (indices 54-203 per the record page [V]), about 2.3 deg.
- DFT per range row; steering vector moves the bulk Doppler to zero; power spectrum; log normalization by the global mean (removes RCS).
- SNR normalization: complex Gaussian noise added to obtain a uniform 3-30 dB SNR distribution.
- CNN: 3 conv layers (10 filters, ReLU), FC 32, softmax; Adam lr 0.001, batch 128, 25 epochs; best of 10 runs on validation.
- Results: out-of-distribution drones mean 78% -> 86% with a synthetic drone class; 90% mean when all drone types are in training; >= 95% above 17.5 dB SNR. These are the paper's numbers, not ours; they use the paper's split, not a recording-level split.

## Known issues
- Edge-flagged segments (67) are excluded from training by default.
- Pigeon and raven have very few samples; merged into "bird" (ADR-002).
- The paper's split (column 5) may mix segments of one recording across train and test; not used until tested.
- No target-free segments exist; the background-injection method is defined in ADR-002.
- Memory: measured, see "Access and memory" above. A full `loadmat` costs 13.3 s and 1,564 MB
  peak; nothing downstream of `airews.data.kth` opens the `.mat` at all.
- The cache is **not** in git (1.5 GB). Rebuild it with
  `python -m airews.data.kth build --data-root data`; it hashes the source first and **raises**
  on a mismatch with the pinned md5 rather than writing a cache from an unknown file
  (`--no-md5` skips the check and then records `source_md5_verified: false` in the index).
  `python -m airews.data.kth summary --data-root data` prints the counts above from the index.

## Corrections to the external summary of 2026-11-30
An external research summary contained errors. The correct values are:
- The 130 x 6 matrix in the pinned version is a `.mat` file. The `.npy` format belongs to the newer version.
- The CNN has 3 convolutional layers, not 5.
- The dwell time of 9 ms is the total dwell. The time inside the 3 dB beam is about 4 ms.
- "KTH Action" is an unrelated video dataset. It is not used.
