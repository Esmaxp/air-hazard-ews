# Data card: Halmstad drone-detection dataset (visible video subset)

Task: T-5-03 (data-curator), 2026-12-01. Use: training/validation/test data for the RGB visual classifier of the video front end (ADR-005 s3, s5). Never used by the KTH micro-Doppler classifier.

**Status: verified** (2026-12-01): the archive was downloaded before this task (2026-12-01 00:43 local, by the lead session); in this task its md5 and byte size were checked against the Zenodo API record and match exactly; all 285 visible-video label files were decoded and checked against the decoded videos. Not re-downloaded.

Tags: [V] checked in this task, [R] stated elsewhere and not checked here, [A] assumption.

## Identity and access

| Field | Value |
|---|---|
| Name | Drone-detection-dataset (Svanström, Englund, Alonso-Fernández; Halmstad University) |
| Zenodo | record 5500576, DOI 10.5281/zenodo.5500576 (concept record 5500575). `https://doi.org/10.5281/zenodo.5500576` -> HTTP 200, `https://zenodo.org/records/5500576` [V 2026-12-01] |
| Zenodo title / version | "DroneDetectionThesis/Drone-detection-dataset: First release", **v1.0.0**, published 2020-05-16 [V, Zenodo API] |
| Latest version | `/api/records/5500576/versions/latest` resolves to 5500576 itself, so v1.0.0 is the latest Zenodo version [V 2026-12-01] |
| GitHub | `https://github.com/DroneDetectionThesis/Drone-detection-dataset` -> HTTP 200 [V]. Tag `v1.0.0` = commit `e7a6eaf9760fa3f9ecc37d09cd11a8cd20be90dd` [V, GitHub API], which matches the top folder of the zip (`...-e7a6eaf`). The repository's default branch was last pushed 2026-04-26 [V], so `master` may differ from v1.0.0; **we pin v1.0.0 (the Zenodo zip)**. |
| File | `Drone-detection-dataset-v1.0.0.zip` (Zenodo key `DroneDetectionThesis/Drone-detection-dataset-v1.0.0.zip`) |
| Size | **311,348,350 bytes** (311.3 MB) local; Zenodo API lists the same size [V] |
| md5 | `5d9b891a87857b3d9ee8872e8a1f0f0f` local; Zenodo API checksum `md5:5d9b891a87857b3d9ee8872e8a1f0f0f` -> **match** [V] |
| sha256 | `53deda08127dc7896e96454cf35e866e8d6bee336f25d290b26e1f5324e23c81` (local, computed in this task) [V] |
| Local path (not in git) | `data/halmstad_drone/Drone-detection-dataset-v1.0.0.zip` and `data/halmstad_drone/extracted/DroneDetectionThesis-Drone-detection-dataset-e7a6eaf/` (main checkout: `C:/Users/esma nur/Desktop/PROJELER/air-hazard-ews/data/`) |
| Access | Open, direct download, no account or request [V: API and record page answer without login; the zip itself was not re-fetched in this task] |
| "2 TB" figure | The Zenodo page's Details section shows "Total data volume 2.0 TB" for this version and all versions [V]. The only file is 311.3 MB, so this figure is not the dataset size; it is most likely Zenodo's usage statistic (downloaded volume) [A]. The v1.0.0 archive is the whole labelled release. |

## Licence

| Source | What it says |
|---|---|
| `LICENSE` file inside the v1.0.0 zip | "Creative Commons Legal Code / CC0 1.0 Universal" [V] |
| GitHub API, repository licence | `cc0-1.0` (Creative Commons Zero v1.0 Universal) [V 2026-12-01] |
| Zenodo record licence field | **"Other (Open)"**, API id `other-open`, "No further description." [V 2026-12-01] |
| README in the zip | "Free to download, use and edit." and "Please cite" (thesis or ICPR 2020 paper, below) [V] |

**Discrepancy recorded:** Zenodo says only "Other (Open)", the repository and the archive's own `LICENSE` say CC0-1.0. Both are open; we treat the dataset as **CC0-1.0 per the `LICENSE` shipped inside the pinned archive** [A], and cite the authors anyway (README request; good practice).

**Third-party content (open issue):** `Video_dataset_description.xlsx` marks **49 visible videos** (11 airplane, 38 helicopter) with the source `https://www.youtube.com/user/SK678387` [V]. The CC0 dedication is made by the dataset authors; whether they held the rights to re-license footage from that YouTube channel cannot be verified here. These videos are flagged per video in the manifest (`internet_source`) and can be excluded with `include_internet_sourced=False`. Owner decision needed (see Open issues). None of the Halmstad videos are committed to this repository.

Citation (from the README) [V]: F. Svanström, "Drone Detection and Classification using Machine Learning and Sensor Fusion", MSc thesis, Halmstad University, 2020; or F. Svanström, C. Englund, F. Alonso-Fernandez, "Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors", ICPR 2020 (arXiv:2007.07396). Journal description cited in ADR-005: *Data in Brief* 39, 107521 (2021) [R, not checked here].

## Content [V, inspected 2026-12-01]

- 1,396 files: `Data/Video_V` (285 `.mp4` + 285 `_LABELS.mat`), `Data/Video_IR` (365 + 365), `Data/Audio` (90 `.wav`), `Data/Video_dataset_description.xlsx`, `Data/Create_a_dataset_from_videos_and_labels.m`, two demo `.mp4`, `README.md`, `LICENSE`. README: 650 videos (365 IR, 285 visible), 203,328 annotated images when all frames are extracted [R for the image total; IR not counted here].
- **Only the visible subset (`Video_V`) is used** (the classifier is RGB). IR and audio were not inspected beyond file counts.
- Visible videos: all **640 x 512 px, 30.0 fps** (OpenCV), file names `V_<CLASS>_<NNN>.mp4`, class in {AIRPLANE, BIRD, DRONE, HELICOPTER}.
- `Video_dataset_description.xlsx` (one sheet, 650 rows): SENSOR, CLASS, NUMBER, DISTANCE BIN (CLOSE/MEDIUM/DISTANT), INTER BIN NUMBER, DRONE TYPE / INTERNET SOURCE. Drone types in V: F450, Hubsan H107D+, Phantom 4 Pro, and a few videos with two types.

### Label format
- One MATLAB v5 MAT file per video holding a Computer Vision Toolbox `groundTruth` object (R2019b, "Computer Vision Toolbox 9.1"). `scipy.io.loadmat` returns it as an opaque MCOS object; the property data sit in the file's `__function_workspace__` subsystem, which `airews.data.halmstad.read_labels` decodes with SciPy only (no MATLAB) [V].
- `LabelData` = one struct row per frame, fields `Time` + `AIRPLANE`/`BIRD`/`DRONE`/`HELICOPTER`, each a (k, 4) MATLAB `[x y w h]` box array (1-based, top-left). Some files store the class field as a struct with `Position` (boxes) and `LabelUIDs` (newer labeller); both layouts are handled [V].
- Checks on all 285 visible videos [V]: label rows == decoded frames for **every** video (0 mismatches); no video contains boxes of a class other than its file-name class; 82 frames have no box (81 bird, 1 helicopter); 4,383 frames have more than one box (mostly bird flocks).
- [A] row i of `LabelData` = decoded frame i. Supported by the exact count match; the per-row `Time` values are not decoded.

### Counts (visible subset, all frames, frame_step 1) [V]

| Class | Videos | Frames | Frames with a box | Boxes (= crops) | Per-video median box max-side (px): min / median / max |
|---|---|---|---|---|---|
| airplane | 59 | 18,585 | 18,585 | 18,586 | 20.0 / 41.1 / 271.9 |
| bird | 51 | 16,118 | 16,037 | 21,775 | 24.0 / 28.4 / 38.0 |
| drone | 114 | 35,496 | 35,496 | 36,316 | 16.9 / 33.0 / 75.0 |
| helicopter | 61 | 19,034 | 19,033 | 19,568 | 21.8 / 79.7 / 334.5 |
| **total** | **285** | **89,233** | 89,151 | 96,245 | |

Targets are small: in most videos the median box side is 20-80 px on a 640 x 512 frame. Distance bins (videos): airplane 17 close / 17 medium / 25 distant; bird 10 / 21 / 20; drone 21 / 68 / 25; helicopter 27 / 24 / 10.

## Background (cloud) class: `video_set` clips

From `docs/data_cards/video_set.md` rows 17-20 (Pexels License). SHA256 of all four local files re-checked 2026-12-01 and equal to that card [V]. Decoded frame counts (OpenCV 5.0.0) [V]:

| Row | File | Resolution | fps | Frames | Manifest split |
|---|---|---|---|---|---|
| 17 | 6772135-uhd_3840_2160_30fps.mp4 | 3840 x 2160 | 29.97 | 454 | train (card: dev) |
| 18 | 9011099-hd_1080_1920_30fps.mp4 | 1080 x 1920 | 30.0 | 456 | val (card: dev) |
| 19 | 4562019-hd_1080_1920_30fps.mp4 | 1080 x 1920 | 30.0 | 395 | test (card: test) |
| 20 | 15322657-hd_1080_1920_30fps.mp4 | 1080 x 1920 | 29.97 | 1,766 | test (card: test) |

Background crops: random squares (side 32-160 px after scaling the frame's short side to 512 px), drawn with the caller's `numpy.random.Generator` [A]. Optional extra background: box-free crops of Halmstad frames (`halmstad_negatives_per_frame`, default off).

## Split manifest (by video, never by frame)

File: `src/airews/data/manifests/visual_split_v1.json` (committed; built by `python -m airews.data.visual_manifest --data-root <data>`, seed 20261201). Halmstad: stratified by (class, distance bin), 70/15/15 per stratum, val and test get at least one video per stratum. Cloud clips: split from the video_set card's dev/test column. Invariant asserted on load: no video id twice, no file under two ids (`tests/unit/test_data_visual.py::test_manifest_no_video_in_two_splits`, `test_overlap_check_catches_leak`). Rebuilding from the local data reproduces the committed file exactly (`test_build_manifest_reproduces_committed`).

Per split, all frames (frame_step 1): videos / frames / boxes [V]:

| Label | train | val | test |
|---|---|---|---|
| airplane | 39 / 12,284 / 12,285 | 10 / 3,138 / 3,138 | 10 / 3,163 / 3,163 |
| bird | 35 / 11,104 / 12,900 | 8 / 2,508 / 4,575 | 8 / 2,506 / 4,300 |
| drone | 80 / 24,830 / 25,650 | 17 / 5,316 / 5,316 | 17 / 5,350 / 5,350 |
| helicopter | 41 / 12,798 / 13,333 | 10 / 3,093 / 3,092 | 10 / 3,143 / 3,143 |
| background (cloud) | 1 / 454 / - | 1 / 456 / - | 2 / 2,161 / - |

Crops yielded with the loader defaults (`frame_step=5`, 2 background crops per frame, no Halmstad negatives) [V, computed from the labels]: train airplane 2,474, bird 2,597, drone 5,167, helicopter 2,684, background 182; val 631 / 920 / 1,070 / 623 / 184; test 637 / 863 / 1,078 / 633 / 866.

Internet-sourced (YouTube) videos per split: train 7 airplane + 26 helicopter, val 3 + 7, test 1 + 5.

## Known limitations / open issues
1. **Background class is thin**: one cloud clip in train, one in val. Recommend T-5-04 also enable Halmstad negatives (sky without targets), and report cloud rejection on the two test clips separately.
2. **Session leakage risk**: the dataset has no session id; several videos of one class may come from the same flight/session (e.g. consecutive drone clip numbers), so a split by video can still be optimistic [A]. Not tested.
3. **YouTube-sourced videos** (49): rights unverifiable; owner decides whether to keep them (default: kept, flagged).
4. **Domain gap**: Halmstad visible frames are 640 x 512 from one camera setup; the Pexels clips and the instructor video are HD/4K with other optics. Not measured here.
5. Cloud clips 17-20 are also part of the hand-labelled SC8 video set (T-5-07): clips 17 and 18 are now training/validation data for the classifier, so any SC8 cloud-rejection result on them must be reported as "seen in training".
6. The MCOS decoding uses SciPy's private `scipy.io.matlab._mio5` reader (SciPy 1.18.0/1.18.1 tested); a SciPy change would raise `HalmstadFormatError`, not return wrong boxes.
7. Video decoding needs OpenCV; the project venv had no `cv2` at the time of this task (it is added by the video front-end branch T-5-00/T-5-02, `opencv-python-headless`).

## Verification log
| Date | URL / check | Result |
|---|---|---|
| 2026-12-01 | `https://doi.org/10.5281/zenodo.5500576` | HTTP 200 -> `https://zenodo.org/records/5500576` |
| 2026-12-01 | `https://zenodo.org/api/records/5500576` | v1.0.0, licence `other-open`, 1 file, 311,348,350 B, md5 5d9b891a87857b3d9ee8872e8a1f0f0f |
| 2026-12-01 | `https://zenodo.org/api/records/5500576/versions/latest` | HTTP 200, resolves to 5500576 |
| 2026-12-01 | `https://github.com/DroneDetectionThesis/Drone-detection-dataset` | HTTP 200; API licence cc0-1.0; tag v1.0.0 -> e7a6eaf |
| 2026-12-01 | local md5 / sha256 of the zip | md5 matches Zenodo; sha256 recorded above |
| 2026-12-01 | decode all 285 `Video_V` label files + videos | 0 row/frame mismatches, 0 foreign-class boxes |
