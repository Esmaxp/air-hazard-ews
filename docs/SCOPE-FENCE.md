# Scope fence: what this project deliberately does not do

One page that collects scope decisions already recorded in CLAUDE.md, the ROADMAP and the ADRs, so a
reader does not have to assemble them. Each line says why and where the decision lives. Changing a line
here means changing its source first.

## Not built, by design

| Not done | Why | Source |
|---|---|---|
| Real radar hardware or live radar data | No hardware; the Radar Simulation tab is scenario-driven, its classes are stated by the scenario, it raises no alarms and is always labelled "SİMÜLASYON" | CLAUDE.md Scope; README honesty table |
| Field-performance claims | Every figure is a simulation- or dataset-validated method | CLAUDE.md Mission |
| Anything beyond detection and early warning | Civil airspace protection only | CLAUDE.md Mission |
| Sea, land, SAR, GPR, weather radar domains | Air domain only (drones, birds, manned aircraft) | CLAUDE.md Scope |
| H5 weather hazards | Future work | CLAUDE.md Mission |
| Full H4 (bird-strike corridors, flocks, probabilities) | Only the minimal advisory is in scope, and it is not built yet | ADR-008 Section 4 |
| Jetson / TensorRT deployment | ONNX export + CPU latency benchmark instead | CLAUDE.md Do NOT |
| Ultralytics / YOLO packages | AGPL-3.0 and the repository is public; detector is torchvision Faster R-CNN | CLAUDE.md Do NOT; ADR-010 |
| Publishing AOD-4-trained weights | Local course use only; `models/` is git-ignored | CLAUDE.md owner decision 2026-12-02 |
| KTH micro-Doppler classifier on video | Video has no micro-Doppler | ADR-003 Section 4 |
| CFAR plot extraction on KTH segments | Target-centred, 5 range cells, no scene | CLAUDE.md Do NOT |
| A range for an object whose class is unreliable | A default size is a guess shown as a range | ADR-008 Section 6 |
| Motion-first video path (and its old page) | Moving cameras classify every moving thing; removed 2026-12-03, still in git (`pre-ui-cleanup`) | ADR-010 and its amendment |
| MP4 backup recording of the demo (SC6) | Lived in the removed interface; no UI path now, the owner can ask for a screen recording instead | ADR-010 amendment |
| Radar-tab alarms or class perception | The tab shows scenario-stated classes only and raises nothing | ADR-010 amendment |
| IMM forecaster | Not implemented; reported as "not run", SC2 partly met | ADR-006 Section 4c |
| Tuning on any test set | Thresholds are chosen on validation and frozen | CLAUDE.md rule 11 |

## Known limits that are measured, not fixed

| Limit | Measured | Where it is pinned |
|---|---|---|
| Simulated-radar detection range for a drone-RCS target | lost beyond about 450 m | `configs/radar/panel_fixtures.json` (`t600_12`) |
| Two targets close together | merge into one plot within about 6 deg; 40 m apart in range both are lost, 80 m apart one is lost (CA-CFAR training-window masking) | same file (`merge_az_4deg`, `masked_r_40m`, `masked_r_80m`) |
| Radar-frame morphology at the image border | a target in the first range cell is eroded | F-12-07; strict xfail in `tests/unit/test_radar_chain_near_range.py` |
| In the Radar Simulation developer view the CFAR chain can miss scenario targets | e.g. a drone at 250 m is lost when a bird sits 100 m nearer and 15 deg away; a drone-RCS target beyond ~450 m is lost; the view prints which targets it found | `eval/radar_scenario_source.py` `found_by_chain`; same mechanism as the rows above |
| Detector bird recall | 0.61 on the Halmstad test split | `experiments/E-detector-v1/final_test.json` |
| False alarms per minute on target-free footage | one 59 s cloud clip only: 0 alarms, 0 warnings | `experiments/E-detector-v1/benign_footage.json` |

A change to any limit above needs its own measurement and, for an algorithm or threshold change, the
owner's approval.
