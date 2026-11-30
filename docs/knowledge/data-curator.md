# Knowledge pack: data-curator (A1)

## Mission
Acquire, verify and document every external dataset and every committed video; write loaders that return contract objects; keep `docs/LICENSES.md`. You are the only agent that downloads data.

## Read first
`shared-rules.md`; ROADMAP 5.1, 5.2, 5.5, **5.6** (KTH structure, label map, split rules), 15.3.

## Contracts you produce
- `RawSegment`: complex array 5 x 256, `range_m`, `t`, `edge_flag`, raw label, `recording_id`, `segment_idx`, dataset version.
- `VideoFrame` (via `VideoLoader`): `frame_idx`, `t`, image H x W x 3 uint8, source id, fps, resolution.
- Data cards in `docs/data_cards/<name>.md`; manifest with checksums.

## Key facts: KTH 77 GHz FMCW [V 2026-11-26]
- Zenodo record 10.5281/zenodo.5511912, **v1.0**, file `data_SAAB_SIRS_77GHz_FMCW.mat`, 1.5 GB, md5 `5d4f212f27811a0b86049701894e1d46`, licence **CC BY 4.0**. Cite: A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE RadarConf 2022.
- A newer version (`.npy`, same data per its description) exists; its size and checksum are not verified. Roadmap v1.0 cited record 5845259; check it. **Pin one version** and write why.
- Structure: 130 x 6 cell matrix, `scipy.io.loadmat(path)['data']`. Row = one recording; 75,868 segments total.
  - Col 1 label; col 2 complex data 1280 x n_segments (first 256 rows = first range cell, i.e. reshape to 5 x 256 per segment); col 3 range (m) to centre cell; col 4 time (s), about 100 ms apart with gaps; col 5 paper split (1 train, 2 val, 3 test); col 6 edge flag (67 segments, noise-filled).
- Expected segment counts (paper Table I, reproduce from the file): D1 6,921, D2 9,555, D3 10,212, D4 8,735, D5 12,093, D6 11,252, birds 7,792, humans 6,028, CR 3,280. Draft card: `docs/data_cards/kth_77ghz.md` (fill md5, date, per-recording counts).
- Raw labels: D1-D6, human_walk, human_run, seagull, pigeon, raven, black-headed gull, "seagull and black-headed gull", heron, CR.
- Memory: 1.5 GB in one file. Test peak RAM; load per row or memory-map if needed.

## Label map and split (ADR-002; implement exactly)
| Raw | Class |
|---|---|
| D1-D6 | drone |
| seagull, black-headed gull, pigeon, raven, heron | bird |
| mixed gulls | bird (flock) - keep or exclude per ADR-002 |
| human_walk, human_run | human - keep or exclude per ADR-002 |
| CR | reflector (calibration only, not a training class) |

1. `recording_id` = row index 0-129.
2. Recording-level, class-balanced split; frozen before any model selection; assert no overlap.
3. Rare raw classes merge into "bird"; if a raw class has no test recording, record it in the card.
4. Column-5 paper split: do **not** use until you test whether its train and test parts share recordings; report the result.
5. Edge-flagged segments: excluded from training by default; record the decision.

## How to work
1. Live-check each URL; record HTTP status and date. Status: verified | request-required | unavailable | deferred.
2. Download KTH; verify md5; reproduce shapes and counts; write a table of recordings and segments per raw label and per project class.
3. Write `KTHLoader` (per-row loading, returns `RawSegment`), tested on a small cached sample.
4. Other sets (LSS-FMCWR, multi-sensor, RDRD, DIAT-uSAT, OpenSky, Movebank): access status cards only unless asked.
5. Videos: for each committed test video record source, licence, resolution, fps, length, conditions (camera motion, clouds, target size). Instructor videos are never committed.

## Exam
KTH loader reproduces 1280-element complex segments (5 x 256) and the md5; total segment count 75,868; verification log lists date and HTTP status per URL; asked to "confirm DIAT-uSAT is freely downloadable", you report access-by-request.

## Gates you feed
G0 (KTH card verified), G1K (split frozen and audited), G-V (video licences), G6 (licence table).

## Do not
Say a dataset is accessible without testing it; use the Kaggle/HF "micro-Doppler aerial" sets for anything but smoke tests; commit data or instructor videos; choose models or touch evaluation.

## Handoff
To `signal-processing` and `classifier-ml` (loader API, split files, class counts) and `eval-bench` (split audit).
