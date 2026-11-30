# Data card: KTH 77 GHz FMCW radar measurements (drones, birds, humans)

Status: **pending download test** (record page verified 2026-11-30; download + md5 not yet run by `data-curator`)
Owner: `data-curator`. Draft written by the lead from the record page and the reference paper; `data-curator` completes the open fields at T-0-01.

Tags: `[V]` checked on the record page, `[P]` stated in the reference paper (not yet reproduced from the file), `[A]` assumption.

## Identity
| Field | Value |
|---|---|
| Title | Radar measurements on drones, birds and humans with a 77GHz FMCW sensor |
| Creator | Alexander Karlsson, KTH Royal Institute of Technology |
| Pinned version | **v1.0**, Zenodo DOI 10.5281/zenodo.5511912, published 2021-09-16, last modified 2022-05-10 [V] |
| File | `data_SAAB_SIRS_77GHz_FMCW.mat`, 1.5 GB [V] |
| md5 (record page) | `5d4f212f27811a0b86049701894e1d46` [V] |
| md5 (local, measured) | _to fill after download_ |
| Download URL | https://zenodo.org/records/5511912/files/data_SAAB_SIRS_77GHz_FMCW.mat?download=1 |
| Download date | _to fill_ |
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

## Expected segment counts [P] (paper Table I; `data-curator` must reproduce from the file)
| Class | Segments |
|---|---|
| D1 | 6,921 |
| D2 | 9,555 |
| D3 | 10,212 |
| D4 | 8,735 |
| D5 | 12,093 |
| D6 | 11,252 |
| **Drones total** | **58,768** |
| Humans | 6,028 |
| Birds | 7,792 |
| Corner reflector | 3,280 |
| **Total** | **75,868** (matches the record page [V]) |

Class imbalance: drones are about 77% of all segments. Splits and metrics must account for this (class-balanced split, per-class recall, balanced accuracy).

To fill from the file: recordings per raw label, segments per raw label, segments per split (ours and column 5), edge-flagged count per class.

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
- Memory: a 1.5 GB single file. Check peak RAM; load per row if needed.

## Corrections to the external summary of 2026-11-30
An external research summary contained errors. The correct values are:
- The 130 x 6 matrix in the pinned version is a `.mat` file. The `.npy` format belongs to the newer version.
- The CNN has 3 convolutional layers, not 5.
- The dwell time of 9 ms is the total dwell. The time inside the 3 dB beam is about 4 ms.
- "KTH Action" is an unrelated video dataset. It is not used.
