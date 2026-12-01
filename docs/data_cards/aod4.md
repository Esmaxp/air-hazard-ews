# Data card: AOD-4 (Dataset for Air Borne Object Detection)

Task: T-6-20 (data-curator), 2026-12-01. Use: **extra training/validation data for the RGB visual
classifier** of the video front end (ADR-005 s3, s5), next to the Halmstad set
(`docs/data_cards/halmstad_drone.md`). Never used by the KTH micro-Doppler classifier (ADR-003 s4).

**Status: verified** (download finished 2026-12-01 23:59, checks 2026-12-02): the single archive was
downloaded in full in this task and its size and sha256 match the values the Mendeley file API
reports; all 22,516 PASCAL VOC annotations were decoded, every one matched to its image member, and
every crop of all three splits was decoded once.

Tags: [V] checked in this task, [R] stated elsewhere and not checked here, [A] assumption.

## Identity and access

| Field | Value |
|---|---|
| Name | AOD 4: Dataset for Air Borne Object Detection |
| Authors | Vama Soni, Dhruval Shah, Jeel Joshi (record contributors) [V] |
| DOI / URL | `https://doi.org/10.17632/cd5z895tr2.1` -> HTTP 200 -> `https://data.mendeley.com/datasets/cd5z895tr2/1` [V 2026-12-01] |
| Version | **v1** (the only version), published 2024-06-11 [V, record page] |
| File | `AOD 4.zip` (saved locally as `AOD_4.zip`) |
| Size | **1,921,835,727 bytes** (1.92 GB); the Mendeley file API reports the same size [V] |
| sha256 | `fac56b9c0494312bcd4c63dfefcbcd8ed07ab55d4b00584131c0b55273d24518`; the API's `sha256_hash` for the file is identical -> **match** [V] |
| md5 | `92c382c22d0a071ad1c7a9a6e6f21e4a` (computed locally in this task; the API publishes only sha256) [V] |
| Download URL | `https://data.mendeley.com/public-files/datasets/cd5z895tr2/files/fb36418a-ca4d-4628-8e42-c6e5b2575ac2/file_downloaded` (no account, no request) [V] |
| Local path (not in git) | `data/visual_extra/aod4/AOD_4.zip` (main checkout: `C:/Users/esma nur/Desktop/PROJELER/air-hazard-ews/data/`) |
| Access | Open, direct download; tested in this task [V] |
| Companion paper | Soni, Shah, Joshi, Gite, Pradhan, Alamri, "Introducing AOD 4: A dataset for air borne object detection", *Data in Brief* 56:110801 (2024), open access CC BY; read on `https://pmc.ncbi.nlm.nih.gov/articles/PMC11372627/` [V] |

Citation to use (record page citation field) [V]: Soni, Vama; Shah, Dhruval; Joshi, Jeel (2024),
"AOD 4: Dataset for Air Borne Object Detection", Mendeley Data, v1,
`http://doi.org/10.17632/cd5z895tr2.1`. Attribution is **required** (CC BY 4.0).

## Licence

| Source | What it says |
|---|---|
| Record page, "Licence" panel | `CC BY 4.0` [V 2026-12-01] |
| Record page, embedded metadata (`licence` object) | `"short_name":"CC BY 4.0"`, `"full_name":"Creative Commons Attribution 4.0 International"`, `"url":"http://creativecommons.org/licenses/by/4.0"`, description: "You can share, copy and modify this dataset so long as you give appropriate credit, provide a link to the CC BY license, and indicate if changes were made, but you may not do so in a way that suggests the rights holder has endorsed you or your use of the dataset. **Note that further permission may be required for any content within the dataset that is identified as belonging to a third party.**" [V] |
| Record page, JSON-LD | `"license":{"@type":"CreativeWork","url":"http://creativecommons.org/licenses/by/4.0","text":"CC BY 4.0"}` [V] |
| Inside the archive | no LICENSE file [V] |

**Compiled from third-party sources; upstream rights unverified (open issue).** The companion paper
states: "Data were collected from three sources: YouTube-8 M, Anti-UAV, and Ahmed Mohsen's dataset",
the first two cut from video into frames, annotated on Roboflow [V]. It gives no licence for that
source material, and the archive contains no per-image provenance. The file names show more sources
than the paper names (see "Source families"): 1,009 images named `*-unsplash`, 1,085 named
`pexels-*` and 4,942 named with **Halmstad's** `V_<CLASS>_` scheme. So the CC BY 4.0 dedication is
made by the AOD-4 authors over material they did not all create - the same situation already
recorded for the 49 YouTube-sourced Halmstad videos. The CC BY text quoted above itself warns that
"further permission may be required for any content within the dataset that is identified as
belonging to a third party".

Consequences adopted here: the data is used **locally only** for course training, nothing from it is
committed to this repository, and the dataset is cited wherever a model trained on it is reported.
Owner decision needed before any public release of a model trained on it (open issue 1).

## Content [V, inspected 2026-12-01/02 from the complete archive]

Layout inside the zip:

```
AOD 4/Images/{train,valid,test}/<stem>.jpg                                     22,516 images
AOD 4/Annotations/PASCAL VOC Annotation format/{train,valid,test}/<stem>.xml   22,516 files
AOD 4/Annotations/YOLOv8 format/...                                            22,516 .txt
AOD 4/Annotations/YOLOv8 OBB format/...                                        22,516 .txt
AOD 4/Annotations/COCO Annotation format/{train,valid,test}/...                3 .json
AOD 4/Annotations/TF Record Annotation format/{train,valid,test}/...           3 .tfrecord + 3 .pbtxt
```
90,104 members in total; images per authors' folder: train 15,761, valid 4,514, test 2,241 [V].

- Annotations: PASCAL VOC XML, one per image, `<size>` 1024 x 1024 (all 21,920 annotated images are exactly 1024 x 1024 [V]), boxes as `xmin/xmax/ymin/ymax`; class names lower-case `airplane | bird | drone | helicopter`; `<source><database>roboflow.com</database>`. The YOLOv8 / COCO / TFRecord exports hold the same boxes and are not read by the loader.
- Images: 1024 x 1024 JPEG (the authors resized everything; the paper says 1024 x 1024, one table
  says 1024 x 1021) [V for the XML sizes].
- The authors' own folders: train 15,761, valid 4,514, test 2,241 annotations [V] - **not used as a
  split** (see below).
- **596** of the 22,516 annotations contain no object (the paper's "null" images) and are skipped by
  the loader, leaving **21,920** annotated images with **31,595** boxes [V].

### Source families (parsed from the file names) [V]

Counts are **annotated** images (the 596 null images are already out), 21,920 in total in
680 source groups [V]:

| Family | Images | Example stem | What it is |
|---|---|---|---|
| `youtube8m` | 9,588 | `yt-0BFf4YWpzHM-0357` | frames of 87 YouTube(-8M) videos (`yt-<video id>-<frame>`) |
| `antiuav` | 5,296 | `20190925_101846_1_1_000` | frames of 23 Anti-UAV sequences |
| `halmstad_like` | 4,942 | `V_DRONE_101211_151_png` | **re-exported Halmstad visible frames** (see below) |
| `stock_photo` | 2,087 | `pexels-brett-sayles-6850336`, `zach-key-8jGk4a0CrvM-unsplash` | single Pexels / Unsplash photos |
| `other` | 7 | `-` | stems that match no pattern |

### The `halmstad_like` family really is Halmstad [V]

All **4,942** `V_*` stems match the rule `V_<CLASS>_<AAA><G>_<FFF>` where `AAA` is the 3-digit
Halmstad visible-video number of that class and `G` is the 1-based index of the same video in the
concatenation airplane(59) + bird(51) + drone(114) + helicopter(61) = 285 videos, i.e.
`G = offset(class) + AAA` with offsets 0 / 59 / 110 / 224: **4,942 of 4,942 names satisfy it, 0
violations** [V]. The frame numbers run up to 327, which is consistent with Halmstad video lengths
(`V_AIRPLANE_001` has 327 labelled frames) [V]; the exact frame-to-frame mapping was not verified
pixel by pixel. The family references **185 distinct Halmstad visible videos** (30 airplane,
94 drone, all 61 helicopter; no bird).

Cross-checked against our frozen Halmstad split (`visual_split_v1`): those 185 videos are
**128 train / 28 val / 29 test** videos, i.e. **788 AOD-4 images come from Halmstad videos that are
in our test split** and 805 from val videos [V].

Three independent default filters follow from this (`visual_extra.is_excluded`):

1. `families=DEFAULT_FAMILIES` leaves the whole `halmstad_like` family out (all `4,942`
   images);
2. `exclude_halmstad_valtest=True` drops every image that traces to a Halmstad **val** or **test**
   video, or whose Halmstad video cannot be resolved (fail closed) - `1,593 (788 from test videos, 805 from val videos)` images -
   **even when the family is switched on**;
3. `exclude_video_set_clips=True` drops every image whose stem carries a clip id from
   `docs/data_cards/video_set.md` (dev or test). In the pinned archive there are
   **`0`** such images [V], i.e. no `pexels-*` image traces to one of our SC8
   clips; the filter stays on so a future archive version cannot slip one in.

Switching a filter off is allowed only for an experiment that reports no Halmstad and no SC8
validation/test number (CLAUDE.md rules 6 and 11). A unit test asserts that no crop of any split
comes from a Halmstad val/test video and that the filter is not vacuous
(`tests/unit/test_data_visual_extra.py::test_no_crop_comes_from_a_halmstad_valtest_video`).

### Counts [V, from the archive]

Boxes (= crops) per source family and class:

| family | airplane | bird | drone | helicopter | total |
|---|---|---|---|---|---|
| `antiuav` | 0 | 0 | 5,296 | 0 | 5,296 |
| `halmstad_like` | 974 | 0 | 1,735 | 2,374 | 5,083 |
| `other` | 0 | 7 | 0 | 0 | 7 |
| `stock_photo` | 0 | 5,722 | 0 | 0 | 5,722 |
| `youtube8m` | 6,926 | 2,168 | 867 | 5,526 | 15,487 |
| **total** | **7,900** | **7,897** | **7,898** | **7,900** | **31,595** |

Box size (max side, in the 1024 x 1024 images): min / p25 / median / p75 / max

| class | min | p25 | median | p75 | max | n |
|---|---|---|---|---|---|---|
| airplane | 8 | 75 | 152 | 356 | 1023 | 7,900 |
| bird | 5 | 63 | 112 | 236 | 980 | 7,897 |
| drone | 13 | 53 | 65 | 80 | 1023 | 7,898 |
| helicopter | 10 | 89 | 162 | 289 | 1023 | 7,900 |

Boxes per image: `1 box in 19,133 images, 2 in 926, 3 in 394, 4 in 526, 5 in 311, 6 in 235, more in 395`.

For comparison, Halmstad targets have a per-video median box max-side of 20-80 px in 640 x 512
frames; AOD-4's targets are a different, generally larger and far more varied population, which is
the point of adding it.

## Split (ours, by source group - never the publisher's)

- Split unit = **source group**: the file stem without Roboflow's `_jpg.rf.<hex>` suffix and without
  the trailing frame counter of the sequence families; a still photo is its own group (an
  augmentation-copy marker such as `-1-` is removed so copies of one photo stay in one group).
  Implementation: `airews.data.visual_extra.source_group` [A, verified on all stems].
- **The publisher's train/valid/test folders are not used.** They leak: **281 source images appear
  in more than one of them** (Roboflow augmentation produced up to 7 copies of one photo, spread
  over train/valid/test), and whole video sequences are cut into frames distributed across the
  folders [V]. They are kept only as provenance (`author_split`).
- Groups are stratified by (source family, dominant class) and split 70/15/15 with the same routine
  and seed as the Halmstad manifest (`assign_splits`, seed 20261201).
- Manifest: `src/airews/data/manifests/visual_extra_aod4_split_v1.json` (committed, 100 kB; per
  group: split, source family, image count, box counts; plus the provenance summary). Rebuild:
  `python -m airews.data.visual_extra --build-manifest --data-root <data>` - the rebuild reproduces
  the committed file byte for byte [V 2026-12-02, test
  `test_rebuilding_the_manifest_reproduces_the_committed_file`].
- Invariants asserted on load (`assert_no_group_overlap`): known split names, every indexed image's
  group present in the manifest, no image id twice, no zip member reachable under two groups, split
  group sets pairwise disjoint. Tests: `tests/unit/test_data_visual_extra.py`.

Groups / images / crops per split with the **loader defaults** (family `halmstad_like` off, Halmstad
val/test guard on, `video_set` guard on) - these are the numbers a trainer gets:

| split | groups | images | airplane | bird | drone | helicopter | crops total |
|---|---|---|---|---|---|---|---|
| train | 347 | 12,068 | 4,616 | 5,677 | 4,713 | 3,640 | 18,646 |
| val | 74 | 2,231 | 1,330 | 1,017 | 719 | 1,215 | 4,281 |
| test | 74 | 2,679 | 980 | 1,203 | 731 | 671 | 3,585 |

All families, all guards off (only for a deliberate experiment; contaminates the Halmstad val/test
split):

| split | groups | images | airplane | bird | drone | helicopter | crops total |
|---|---|---|---|---|---|---|---|
| train | 478 | 15,523 | 5,322 | 5,677 | 5,900 | 5,330 | 22,229 |
| val | 101 | 2,968 | 1,491 | 1,017 | 966 | 1,557 | 5,031 |
| test | 101 | 3,429 | 1,087 | 1,203 | 1,032 | 1,013 | 4,335 |

Halmstad training counts for comparison (from `halmstad_drone.md`, loader defaults): airplane 2,474,
bird 2,597, drone 5,167, helicopter 2,684, background 182.

## Loader

`src/airews/data/visual_extra.py`:

- `iter_split_samples(split, *, data_root=None, families=DEFAULT_FAMILIES,
  exclude_halmstad_valtest=True, exclude_video_set_clips=True, context=1.5, min_side_px=32,
  max_images_per_group=None)` yields `VisualSample` crops (RGB uint8) with the
  **same geometry** as `airews.data.visual_dataset.iter_split_samples`
  (`square_crop_window`, square side max(32, 1.5 x box)), `label` in
  airplane/helicopter/drone/bird, `video_id` = source group, `frame_idx` = index of the image in its
  group.
- The archive is read **in place** with `zipfile`; it is never extracted, so the checksum above keeps
  describing exactly what is loaded. Images are decoded with OpenCV (`cv2.imdecode`).
- `python -m airews.data.visual_extra --download` re-fetches and verifies the archive;
  `--check-sha256` verifies a local copy; `--build-manifest` rebuilds the split.
- Indexing the archive (22,516 XML members) takes about 5 s and is cached per process. Decoding
  every crop of a split takes about 164 s (train), 24 s (val), 27 s (test) on this machine, and the
  yielded crop counts equal the manifest counts exactly for all three splits [V 2026-12-02].
- Crop side (square, `max(32, 1.5 x box)`, clipped to the image): min 32 px, median 159 / 177 /
  170 px for train / val / test, max 1024 px [V].
- Run it from a worktree with `AIREWS_DATA_ROOT=<repo>/data` (the archive lives in the main
  checkout); otherwise pass `data_root=`.

## Known limitations / open issues

1. **Upstream rights unverified** (see Licence). Owner decides whether a model trained on AOD-4 may
   be published; using it for the course demo locally is the assumption here [A].
2. **`halmstad_like` overlaps our Halmstad val/test videos**: 1,593 of its 4,942 images come from
   Halmstad videos in our val (805) or test (788) split. Excluded twice over (family off and
   provenance guard); never switch either off for a run whose Halmstad val/test numbers are
   reported.
3. **Stock photos may be duplicated between sources**: a Pexels or Unsplash photo could in principle
   also appear inside a YouTube frame sequence; not checked. **None of the 20 `video_set` clip ids
   appears in any AOD-4 stem** (checked on all 21,920 stems, 0 matches [V]), so no SC8 clip is
   duplicated by name. A frame of one of our clips re-uploaded under a different id would not be
   caught by a name check.
4. **Label quality not audited.** Boxes were re-annotated by the AOD-4 authors on Roboflow; this
   task checked format, class names and geometry, not correctness. The paper's own counts are
   internally inconsistent (22,516 vs 22,508 images, 1024x1024 vs 1024x1021) [V].
5. **Class balance is not a given.** Per-class crop counts above must be read before retraining
   (the classifier currently over-predicts "helicopter"; AOD-4 adds many helicopter boxes too).
6. **Night / rain / snow images exist** (record description) but are not flagged in the archive, so
   they cannot be selected or excluded; no weather field is parsed.
7. The archive is 1.92 GB and is read from the zip on every pass; a training run that iterates many
   epochs should cache decoded crops (the trainer already loads crops into memory).
8. **Bird boxes come from `stock_photo` (5,722) and `youtube8m` (2,168) only** - `antiuav` is all
   drone and the Halmstad re-exports contain no bird. Dark bird silhouettes against bright sky were
   the motivation for this task; 7,897 bird boxes with a median size of 112 px are available, but
   their appearance was not audited image by image.

## Verification log

| Date | URL / check | Result |
|---|---|---|
| 2026-12-01 | `https://doi.org/10.17632/cd5z895tr2.1` | HTTP 200 -> `data.mendeley.com/datasets/cd5z895tr2/1` |
| 2026-12-01 | record page licence panel / embedded metadata / JSON-LD | CC BY 4.0 (three independent places on the page) |
| 2026-12-01 | `https://data.mendeley.com/public-api/datasets/cd5z895tr2/files?folder_id=root&version=1` | HTTP 200; `AOD 4.zip`, 1,921,835,727 B, sha256 fac56b9c...4518 |
| 2026-12-01 | download of the file to `data/visual_extra/aod4/AOD_4.zip` | HTTP 200, 1,921,835,727 B in 3,339 s |
| 2026-12-01 | `sha256sum` / `md5sum` of the local file | sha256 `fac56b9c...d24518` = API value (**match**); md5 `92c382c22d0a071ad1c7a9a6e6f21e4a` |
| 2026-12-02 | `python -m airews.data.visual_extra --check-sha256 --build-manifest` | sha256 ok; 21,920 annotated images, 680 groups, manifest written |
| 2026-12-02 | `zipfile` listing of the complete archive | 90,104 members, no BadZipFile; 22,516 images + 22,516 VOC XML + 45,032 YOLO txt |
| 2026-12-01 | `https://pmc.ncbi.nlm.nih.gov/articles/PMC11372627/` | HTTP 200; provenance sentence (YouTube-8M, Anti-UAV, Ahmed Mohsen's dataset) |
| 2026-12-01 | decode all 22,516 PASCAL VOC annotations | 0 unknown class names, 0 parse errors, every annotation matched to an image |
| 2026-12-01 | Halmstad naming rule on all 4,942 `V_*` stems | 4,942 match, 0 violations; 185 Halmstad videos (128 train / 28 val / 29 test of `visual_split_v1`); 1,593 images excluded by the val/test guard |
| 2026-12-02 | `video_set` clip id in any stem | 0 matches on all 21,920 stems |
| 2026-12-02 | loader run over all three splits (decode every crop) | counts equal the manifest; see the split table |
| 2026-12-01 | publisher split check | 281 source images appear in more than one of the authors' train/valid/test folders |
