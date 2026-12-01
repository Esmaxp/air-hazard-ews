# Candidate datasets: extra training data for the RGB visual classifier

Task: T-6-20 (data-curator), 2026-12-01. Purpose: the visual classifier (ADR-005 s3,
`models/visual_classifier.pth`) is trained only on the Halmstad visible videos (one camera, small
distant targets) and mislabels real birds as "helicopter" on dev clip 13. This card shortlists
openly licensed labelled data with airplanes / helicopters / drones / birds, each candidate's
licence read **on the page or in the archive** (not from a search snippet), and each candidate's
access **tested** (CLAUDE.md rule 8).

Tags: [V] verified in this task, [R] reported elsewhere and not checked here, [A] assumption.

## Summary

| # | Candidate | Licence (verified) | Access status | Size | Useful for us? |
|---|---|---|---|---|---|
| 1 | **AOD-4** (Mendeley 10.17632/cd5z895tr2.1) | CC BY 4.0 [V] | **verified**: downloaded in full (1,921,835,727 B), sha256 equals the API value | 1.92 GB zip | **Yes - chosen.** Exactly our 4 classes, many cameras/conditions; 21,920 annotated images, 31,595 boxes |
| 2 | **MBAOD / C-MBAOD** (Mendeley 10.17632/zfc8hndczp.1) | CC BY 4.0 [V] | **verified** (anonymous HTTP 206 range read of the archive) | 6.69 GB single `.rar` | Licence fine, but **deferred**: over the ~5 GB task budget and not subsettable |
| 3 | **Amazon Airborne Object Tracking (AOT)** | CDLA-Permissive-1.0 [V] | **verified** (anonymous S3 list + range read, no account) | ~13 TB total | **No** for classifier training: 8-bit **grayscale**, median target 16 px, no usable drone class |
| 4 | **Open Images V7** (Bird / Helicopter / Aircraft / Fixed-wing aircraft) | annotations CC BY 4.0, images "listed as" CC BY 2.0 with an explicit no-warranty caveat [V] | **verified** (class list + image bytes fetched anonymously) | per-class subset, GB-scale | Fallback only: **no drone class**, mostly ground-level photos, per-image licence check required |
| 5 | **Drone-vs-Bird / WOSDETC challenge** | no open licence; signed data-usage agreement, research use | **request-required** [V, repo text] | n/a | Not usable inside this deadline; would be the best bird-vs-drone source otherwise |
| 6 | **"Other flying objects" (Zenodo 18281801)**, AOD-4 derivative | CC BY 4.0 [V, Zenodo API] | **verified** (API record readable; file not downloaded) | 14.3 MB, 538 images | Redundant (subset of candidate 1, no birds); useful only as independent confirmation of AOD-4's provenance |

Excluded without a separate row: Roboflow Universe re-uploads of AOD-4 / Drone-vs-Bird (user
uploads whose relation to the original release and whose upstream rights cannot be verified);
WA-MBAOD and the four weather test sets (synthetically generated adverse-weather images -
smoke tests only, never training data, CLAUDE.md).

---

## 1. AOD-4 - Dataset for Air Borne Object Detection (chosen)

| Field | Value |
|---|---|
| URL | `https://doi.org/10.17632/cd5z895tr2.1` -> HTTP 200 -> `https://data.mendeley.com/datasets/cd5z895tr2/1` [V 2026-12-01] |
| Version | v1 (the only version), published 2024-06-11 [V, record page] |
| Authors | Vama Soni, Dhruval Shah, Jeel Joshi (record page contributors) [V] |
| Licence | **CC BY 4.0** [V] |
| Classes | airplane, helicopter, drone, bird (+ 596 "null" images without objects) |
| Counts [V] | 21,920 annotated 1024 x 1024 images, 31,595 boxes: airplane 7,900, bird 7,897, drone 7,898, helicopter 7,900 (the authors balanced the boxes, not the images) |
| Annotation | bounding boxes, PASCAL VOC + YOLOv8 + COCO + TFRecord exports of the same boxes |
| Size | one file `AOD 4.zip`, 1,921,835,727 bytes [V, Mendeley file API and the downloaded file] |
| Scenes | ground-to-air and air-to-air; sky, cloudy and terrestrial backgrounds, plus night, rain, snow (record description) |
| Access status | **verified**: downloaded in this task, sha256 equals the API value |
| Recommendation | **download and use** (details, counts and caveats: `docs/data_cards/aod4.md`) |

Licence wording, read in three places on the record page [V 2026-12-01]:
- Licence panel: `<h2>Licence</h2> ... <span>CC BY 4.0</span>`;
- the page's embedded metadata: `"licence":{"short_name":"CC BY 4.0","full_name":"Creative Commons
  Attribution 4.0 International","description":"You can share, copy and modify this dataset so long
  as you give appropriate credit, provide a link to the CC BY license, and indicate if changes were
  made, but you may not do so in a way that suggests the rights holder has endorsed you or your use
  of the dataset. Note that further permission may be required for any content within the dataset
  that is identified as belonging to a third party.","url":"http://creativecommons.org/licenses/by/4.0"}`;
- the JSON-LD block: `"license":{"@type":"CreativeWork","url":"http://creativecommons.org/licenses/by/4.0","text":"CC BY 4.0"}`.

**It re-exports our own Halmstad data (most important finding of T-6-20).** 4,942 of the 22,516
images carry Halmstad's visible-video naming scheme and all of them obey Halmstad's video-numbering
rule; they map to 185 of the 285 Halmstad visible videos, **29 of which are in our frozen test split
and 28 in val**. The loader therefore excludes them by default and a unit test asserts that no crop
of any split comes from a Halmstad val/test video (details in `docs/data_cards/aod4.md`).

**Compiled from third-party sources; upstream rights unclear.** The companion *Data in Brief*
article (Soni et al., "Introducing AOD 4: A dataset for air borne object detection", Data in Brief
56:110801, 2024; open access CC BY) states in its Data collection section: "Data were collected
from three sources: YouTube-8 M, Anti-UAV, and Ahmed Mohsen's dataset", the first two as videos cut
into frames [V, read on `https://pmc.ncbi.nlm.nih.gov/articles/PMC11372627/`]. The article gives no
licence for the source material. An independent derivative record (candidate 6) repeats the same
provenance. So the CC BY 4.0 dedication is made by the AOD-4 authors over material they did not all
create, exactly the situation already recorded for the 49 YouTube-sourced Halmstad videos
(`docs/data_cards/halmstad_drone.md`); the CC BY text quoted above itself warns that "further
permission may be required for any content within the dataset that is identified as belonging to a
third party". Nothing from this dataset is committed to the repository; it is used locally for
course training only. Owner decision noted as an open issue in the data card.

## 2. MBAOD - Multi-Background Airborne Object Detection (deferred, licence fine)

| Field | Value |
|---|---|
| URL | `https://doi.org/10.17632/zfc8hndczp.1` -> HTTP 200 -> `https://data.mendeley.com/datasets/zfc8hndczp/1` [V 2026-12-01] |
| Version | v1, file uploaded 2026-08-14 [V, file API] |
| Licence | **CC BY 4.0** [V]: licence panel `<span>CC BY 4.0</span>`; embedded metadata `"licence":{"short_name":"CC BY 4.0","full_name":"Creative Commons Attribution 4.0 International", ... "url":"http://creativecommons.org/licenses/by/4.0"}` (same wording as candidate 1, including the third-party-content warning) |
| Classes | six: airplane, bird, helicopter, kite, parachute, UAV (we would map four) |
| Counts | record description: C-MBAOD 35,106 clean images / 57,000 boxes; WA-MBAOD 59,612 images / 97,092 boxes **including synthetic adverse-weather samples** [V, description text] |
| Annotation | TXT, JSON, XML, CSV (record description) |
| Size | one file `MBAOD.rar`, 6,690,598,426 bytes, sha256 `01a7af9dcbcfac2c66a60691a76a4143b7a59b57019c28e4cb04854d077bf43f` [V, file API] |
| Scenes | sky, field, forest, desert, mountain, lake, urban, semi-urban (description) |
| Access status | **verified**: anonymous range request to the download URL returned HTTP 206 and the RAR5 signature `Rar!\x1a\x07\x01\x00` [V]. Not downloaded. |
| Provenance | "MBAOD was compiled from multiple sources. Video sequences were converted into individual frames ... organized, annotated, and reviewed using the Roboflow platform" [V, description]; the record links a Roboflow Universe project as "is derived from this dataset". Upstream rights of the source material are **not** stated - same caveat as candidate 1. |
| Recommendation | **Deferred**, not for licence reasons: 6.69 GB exceeds the ~5 GB download budget of this task and a single `.rar` cannot be fetched as a subset (and needs an unrar tool, which the project environment does not have). It is the strongest *second* source if the owner raises the budget; only the **clean** C-MBAOD part may be used, never WA-MBAOD or the weather test sets. |

## 3. Amazon Airborne Object Tracking (AOT) - not useful for our classifier

| Field | Value |
|---|---|
| URL | `https://registry.opendata.aws/airborne-object-tracking/` -> HTTP 200 [V 2026-12-01] |
| Licence | **"Community Data License Agreement - Permissive, Version 1.0"**, with the link `https://cdla.dev/permissive-1-0/`, read in the registry entry's "License" field [V] |
| Bucket | `s3://airborne-obj-detection-challenge-training` (us-east-1), prefixes `part1/ part2/ part3/` |
| Access status | **verified without an AWS account**: anonymous `GET https://airborne-obj-detection-challenge-training.s3.amazonaws.com/?list-type=2&delimiter=/` -> HTTP 200 listing; anonymous range read of `part1/ImageSets/groundtruth.csv` -> HTTP 206 [V] |
| Content | 4,943 flight sequences, 5.9M+ images, 3.3M+ 2D boxes; images **2448 x 2048, 8-bit grayscale PNG** (registry "Resources on AWS" description) [V] |
| Classes (sampled) | object ids in `part1/ImageSets/groundtruth.csv` carry the class in their name. Three 400 kB samples at byte offsets 50 M / 150 M / 250 M gave: Airplane 1,433, Helicopter 1,930, Airborne (unidentified) 514, Bird 191, and no Drone rows [V] |
| Target size (same samples) | box max side: 10th percentile 6 px, **median 16 px**, max 322 px [V] |
| Size | ~13 TB total [R, registry/challenge docs]; `part1/ImageSets/groundtruth.csv` alone is 311 MB [V] |
| Scenes | air-to-air (camera on an aircraft), sky and terrain below the horizon |
| Recommendation | **Do not use for the RGB classifier.** Grayscale breaks the colour cue the classifier needs, the median target is 16 px (smaller than Halmstad's already-small targets), the bird class is rare and there is effectively no drone class, and the "Airborne" class is unlabelled by type. It would only be interesting later as an OOD / hard-negative set for the *detector*, not as classifier training data. Licence and access are the cleanest of all candidates, so this stays on the list as a documented option. |

## 4. Open Images V7 - fallback

| Field | Value |
|---|---|
| URL | `https://storage.googleapis.com/openimages/web/factsfigures_v7.html` -> HTTP 200 [V 2026-12-01] |
| Licence | section "Licenses": "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license. Note: while we tried to identify images that are licensed under a Creative Commons Attribution license, we make no representations or warranties regarding the license status of each image and you should verify the license for each image yourself." [V, exact quote] |
| Classes available | from `oidv7-class-descriptions-boxable.csv` (fetched, HTTP 200, 602 boxable classes): `/m/015p6 Bird`, `/m/09csl Eagle`, `/m/09ct_ Helicopter`, `/m/0k5j Aircraft`, `/m/0cmf2 Fixed-wing aircraft`, `/m/02zt3 Kite`. **No drone/UAV class** [V] |
| Access status | **verified**: class-description CSV fetched anonymously; anonymous range read of `https://open-images-dataset.s3.amazonaws.com/validation/0001eeaf4aed83f9.jpg` -> HTTP 206 with a JPEG signature [V] |
| Annotation | human-verified bounding boxes (CSV per split) |
| Scenes | general web photos: many ground-level and close-up shots, not sky-dominated; also includes birds perched/on water, which is the wrong distribution for an air-hazard classifier |
| Recommendation | Fallback. It is the easiest legal source of **dark bird silhouettes against bright sky** if AOD-4 turns out to be thin there, but it needs per-image licence/attribution bookkeeping ("verify the license for each image yourself") and a manual sky filter, and it cannot contribute drones. Not pursued in T-6-20 because candidate 1 covers all four classes. |

## 5. Drone-vs-Bird (WOSDETC challenge) - request-required

| Field | Value |
|---|---|
| URL | `https://github.com/wosdetc/challenge` -> HTTP 200; challenge site `https://wosdetc2023.wordpress.com/drone-vs-bird-detection-challenge/` -> HTTP 200 [V 2026-12-01] |
| Licence / terms | repository section "Data Request": "Please send your request to wosdetc@googlegroups.com. You will be asked to sign a data usage agreement and can then use the data for research purposes." [V, exact quote]. The challenge page adds that the dataset "is continually increased over consecutive installments of the challenge and made available to the community afterwards"; no public licence text, no direct download link [V] |
| Content | video sequences of drones at long range with birds present in the same scenes; annotations in the GitHub repo |
| Access status | **request-required** (signed data-usage agreement; no request was sent in this task) |
| Recommendation | Topically the best match for the drone-vs-bird confusion we are fighting, but a DUA cannot be negotiated before 2026-12-08. If the owner wants it later, they must send the request themselves and record the agreement in `docs/LICENSES.md`. |

## 6. "Other flying objects" (Zenodo 18281801) - redundant

| Field | Value |
|---|---|
| URL | `https://zenodo.org/api/records/18281801` -> HTTP 200 [V 2026-12-01] |
| Title / version | "Dataset of images with single flying objects (excluding birds) derived from the AOD 4 Dataset for Air Borne Object Detection", v1.0.0, published 2026-01-17, creator Milica Ostojic [V, API] |
| Licence | Zenodo licence id `cc-by-4.0` [V, API] |
| Content | `Other flying objects.zip`, 14,283,150 bytes, md5 `6857fc2e2be02e49e2f1903a9aa51457`; 538 manually selected single-object images of aeroplanes, helicopters and drones from AOD-4, resized to 1024 x 1024 [V, API description] |
| Access status | **verified** for the metadata record (API readable, file listed with checksum); the file itself was **not** downloaded |
| Recommendation | Skip: a 538-image subset of candidate 1 with no birds. Its description independently confirms AOD-4's provenance ("collated from multiple sources (YouTube-8 M, Anti-UAV and a dataset by Ahmed Mohsen hosted on Roboflow)"), which is why it is recorded here. |

## Verification log

| Date | URL / check | Result |
|---|---|---|
| 2026-12-01 | `https://doi.org/10.17632/cd5z895tr2.1` | HTTP 200 -> `data.mendeley.com/datasets/cd5z895tr2/1`; licence CC BY 4.0 on the page |
| 2026-12-01 | `https://data.mendeley.com/public-api/datasets/cd5z895tr2/files?folder_id=root&version=1` | HTTP 200; `AOD 4.zip`, 1,921,835,727 B, sha256 fac56b9c...4518 |
| 2026-12-01 | AOD-4 download (see `docs/data_cards/aod4.md`) | completed, 1,921,835,727 B; local sha256 == API sha256; md5 `92c382c22d0a071ad1c7a9a6e6f21e4a` |
| 2026-12-01 | `https://pmc.ncbi.nlm.nih.gov/articles/PMC11372627/` | HTTP 200; provenance sentence quoted above |
| 2026-12-01 | `https://doi.org/10.17632/zfc8hndczp.1` | HTTP 200 -> `data.mendeley.com/datasets/zfc8hndczp/1`; licence CC BY 4.0 on the page |
| 2026-12-01 | `https://data.mendeley.com/public-api/datasets/zfc8hndczp/files?folder_id=root&version=1` | HTTP 200; `MBAOD.rar`, 6,690,598,426 B, sha256 01a7af9d...f43f |
| 2026-12-01 | range GET of the MBAOD download URL (bytes 0-1000) | HTTP 206, RAR5 signature; download not continued (over budget) |
| 2026-12-01 | `https://registry.opendata.aws/airborne-object-tracking/` | HTTP 200; licence CDLA-Permissive-1.0 |
| 2026-12-01 | anonymous S3 list of `airborne-obj-detection-challenge-training` | HTTP 200; `part1/ part2/ part3/` |
| 2026-12-01 | range GETs of `part1/ImageSets/groundtruth.csv` | HTTP 206; class/size statistics above |
| 2026-12-01 | `https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv` | HTTP 200, 602 classes; no drone class |
| 2026-12-01 | `https://open-images-dataset.s3.amazonaws.com/validation/0001eeaf4aed83f9.jpg` (range) | HTTP 206, JPEG |
| 2026-12-01 | `https://storage.googleapis.com/openimages/web/factsfigures_v7.html` | HTTP 200; licence quote above |
| 2026-12-01 | `https://github.com/wosdetc/challenge`, `https://wosdetc2023.wordpress.com/drone-vs-bird-detection-challenge/` | HTTP 200; access by signed DUA on request |
| 2026-12-01 | `https://zenodo.org/api/records/18281801` | HTTP 200; CC BY 4.0, 14.3 MB, 538 images |
