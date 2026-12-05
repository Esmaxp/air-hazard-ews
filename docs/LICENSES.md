# Licences

This file is the project's authoritative licence record. If an asset is used anywhere in the
repository, the report or the demo, it has a row here.

**Correction 2026-12-05.** The row for the project's only real radar data was **missing** from
this file from the day the data was downloaded until today, although the attribution did exist
in `src/airews/data/kth.py`, in the cache `index.json` and in the data card. It was found by
`qa-reviewer` (T-6-10 finding F-01, HIGH) and is a Phase E gate blocker, because CC BY 4.0
attribution is *mandatory*, not advisory. The owner's own clips were missing for the same
reason. Both are added below.

## Data and models

| Asset | Source | Licence | Creator / attribution | Data card |
|---|---|---|---|---|
| **KTH 77 GHz FMCW radar measurements** (drones, birds, humans; 130 recordings, 75,868 segments; the real data behind SC3 and Step 1K) | https://doi.org/10.5281/zenodo.5511912 **v1.0**, file `data_SAAB_SIRS_77GHz_FMCW.mat`, 1,500,217,675 bytes, md5 `5d4f212f27811a0b86049701894e1d46` (record page and local file, both measured 2026-12-02) | **CC BY 4.0 — attribution is REQUIRED** [V]. Not redistributed by this repo; `data/kth/` is git-ignored | Alexander Karlsson, KTH Royal Institute of Technology. **Cite:** A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE Radar Conference (RadarConf22), 2022 | docs/data_cards/kth_77ghz.md |
| Video #1 (31913417) | https://www.pexels.com/video/31913417/ | Pexels License | Shuttercraftsman | docs/data_cards/video_set.md |
| Video #2 (28873692) | https://www.pexels.com/video/28873692/ | Pexels License | Teju | docs/data_cards/video_set.md |
| Video #3 (9623271) | https://www.pexels.com/video/9623271/ | Pexels License | Grigoriy Gorelov | docs/data_cards/video_set.md |
| Video #4 (178999) | https://pixabay.com/videos/airplane-aircraft-sky-travel-178999/ | Pixabay Content License | kikiessam | docs/data_cards/video_set.md |
| Video #5 (11989125) | https://www.pexels.com/video/11989125/ | Pexels License | Lies | docs/data_cards/video_set.md |
| Video #6 (8723067) | https://www.pexels.com/video/8723067/ | Pexels License | TP Motion | docs/data_cards/video_set.md |
| Video #7 (10406882) | https://www.pexels.com/video/10406882/ | Pexels License | Salva F. Ayala | docs/data_cards/video_set.md |
| Video #8 (854359) | https://www.pexels.com/video/854359/ | Pexels License | Pixabay (Pexels account) | docs/data_cards/video_set.md |
| Video #9 (33096381) | https://www.pexels.com/video/33096381/ | Pexels License | Fadly Bharudin | docs/data_cards/video_set.md |
| Video #10 (4446375) | https://www.pexels.com/video/4446375/ | Pexels License | Grisha Grishkoff | docs/data_cards/video_set.md |
| Video #11 (4078248) | https://www.pexels.com/video/4078248/ | Pexels License | Sosa Films | docs/data_cards/video_set.md |
| Video #12 (29268886) | https://www.pexels.com/video/29268886/ | Pexels License | Vũ Tomcat | docs/data_cards/video_set.md |
| Video #13 (4457089) | https://www.pexels.com/video/4457089/ | Pexels License | Nitesh Kamboj | docs/data_cards/video_set.md |
| Video #14 (8995529) | https://www.pexels.com/video/8995529/ | Pexels License | PNW Production | docs/data_cards/video_set.md |
| Video #15 (9239761) | https://www.pexels.com/video/9239761/ | Pexels License | Taryn Elliott | docs/data_cards/video_set.md |
| Video #16 (138891) | https://pixabay.com/videos/birds-flock-fly-sky-circle-138891/ | Pixabay Content License | ChristianBodhi | docs/data_cards/video_set.md |
| Video #17 (6772135) | https://www.pexels.com/video/6772135/ | Pexels License | Miguel A. Padriñán | docs/data_cards/video_set.md |
| Video #18 (9011099) | https://www.pexels.com/video/9011099/ | Pexels License | Kindel Media | docs/data_cards/video_set.md |
| Video #19 (4562019) | https://www.pexels.com/video/4562019/ | Pexels License | Maksim Goncharenok | docs/data_cards/video_set.md |
| Video #20 (15322657) | https://www.pexels.com/video/15322657/ | Pexels License | Matthias Groeneveld | docs/data_cards/video_set.md |
| Halmstad drone-detection dataset v1.0.0 (visible videos; not committed) | https://doi.org/10.5281/zenodo.5500576 (GitHub DroneDetectionThesis/Drone-detection-dataset, tag v1.0.0) | CC0-1.0 per the `LICENSE` in the archive and the GitHub repo; Zenodo licence field says "Other (Open)" (discrepancy noted). 49 visible videos are marked as taken from a YouTube channel; upstream rights unverified | Svanström, Englund, Alonso-Fernández (Halmstad University); cite thesis or ICPR 2020 paper | docs/data_cards/halmstad_drone.md |
| AOD-4 "Dataset for Air Borne Object Detection" v1 (22,516 annotated images; not committed, local only) | https://doi.org/10.17632/cd5z895tr2.1 (Mendeley Data, `AOD 4.zip`) | **CC BY 4.0** (licence panel and embedded metadata of the record page, verified 2026-12-01; full wording quoted in the data card). Caveat recorded in the card: the set was compiled by its authors from third-party sources (YouTube-8M, Anti-UAV, a Roboflow dataset, plus Pexels/Unsplash-named photos), whose upstream rights could not be verified; 4,942 images carry Halmstad's `V_<CLASS>_` naming and are excluded by default | Soni, Shah, Joshi (2024), Mendeley Data v1; cite also Soni et al., *Data in Brief* 56:110801 (2024) | docs/data_cards/aod4.md |
| MBAOD / C-MBAOD (not downloaded, licence verified only) | https://doi.org/10.17632/zfc8hndczp.1 | CC BY 4.0 (record page, verified 2026-12-01) | MBAOD authors (Mendeley Data v1) | docs/data_cards/visual_extra_candidates.md |
| Amazon Airborne Object Tracking (not downloaded; access tested only) | https://registry.opendata.aws/airborne-object-tracking/ | Community Data License Agreement - Permissive, Version 1.0 (registry "License" field, verified 2026-12-01) | Amazon / AIcrowd challenge organisers | docs/data_cards/visual_extra_candidates.md |
| torchvision Faster R-CNN MobileNetV3-Large 320 FPN, COCO-pretrained weights (ADR-007; not committed, downloaded to the local torch cache on first use) | https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth via `torchvision.models.detection` 0.29.2 | torchvision code BSD-3-Clause; weights trained on COCO 2017 (annotations CC BY 4.0, images under Flickr terms of use); not redistributed by this repo | PyTorch / torchvision contributors; COCO consortium (Lin et al., ECCV 2014) | n/a (pretrained model, see ADR-007) |
| **Owner-supplied clips** `kar_s_k1.mp4`, `kar_s_k2.mp4`, `kar_s_k4.mp4` (video card rows 46-48; added 2026-12-05 as detector training footage) | Supplied by the project owner; **no upstream source was given** | **Not cleared. Provenance unknown.** Used for local course work only; not committed (`data/` is git-ignored), not redistributed, and not to be published. Any derived model artefact inherits this restriction | unknown — the owner did not state an author, so no attribution can be given, which is itself a reason not to publish anything derived from them | docs/data_cards/video_set.md rows 46-48 |

## Publication status, per the owner's decision of 2026-12-02

Recorded here because the licence file is where a reader looks before publishing anything.

- **AOD-4-trained and owner-clip-trained models are for local course use only.** Upstream
  publication rights for AOD-4's third-party sources and for the owner's clips were not
  researched and are not needed under this decision. Every model card and report touching them
  must carry the words **"local course submission, not cleared for publication"**.
- The GitHub repository `Esmaxp/air-hazard-ews` **is already public.** The standing requirement
  is therefore not "clear this before publishing" but **keep the weights untracked**: `models/`
  is git-ignored (`.gitignore:18`) and no weight file has ever been tracked or pushed. **Any
  future task that commits a model artefact publishes it.**
- The same applies to `data/`: KTH, Halmstad, AOD-4 and the owner's clips are all git-ignored
  and none is redistributed by this repository.

## Known unresolved, stated rather than left blank

- **ADR-002 Section 4.1, edge-segment provenance.** The KTH data's column-6 flag marks
  field-of-view edge segments, which the record describes as noise-filled. Whether that fill is
  recorded receiver noise or something synthesised **was never answered**, and it is the first
  precondition of E11's real-background injection method. Status: **unresolved.** The one datum
  we have, measured rather than assumed: the 65 edge segments in non-test recordings are all
  distinct, none all-zero, with mean power 0.071-18.08 against a non-edge median of 1.16 — so
  the fill is varying data, not a constant.
- OpenSky, Movebank and DAIDALUS appear in the project's compliance scope (CLAUDE.md) but
  **none is downloaded or used**, so no licence row exists for them. E10's semi-real OpenSky arm
  is on the scope-cut ladder and has not run.
