# Scope fence: what this project deliberately does not do

One page that collects scope decisions already recorded in CLAUDE.md, the ROADMAP and the ADRs, so a
reader does not have to assemble them. Each line says why and where the decision lives. Changing a line
here means changing its source first.

## Not built, by design

| Not done | Why | Source |
|---|---|---|
| Real radar hardware or live radar data | No hardware. The Radar Simulation tab runs a synthetic scene through the project's own chain and is always labelled "SİMÜLASYON" | CLAUDE.md Scope; README honesty table |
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
| MP4 backup recording of the demo (SC6) | Lived in the removed interface; no UI path now, the owner can ask for a screen recording instead. **SC6's replay half is back** (2026-12-05): a live radar session is recorded to `data/sessions/<id>/radar.jsonl` and replays in the same page with a REPLAY badge | ADR-010 amendments 2026-12-03 and 2026-12-05 |
| Class perception in the radar tab | Track P is class-agnostic until Gate G2: every target is "bilinmeyen", and **the alarm can be raised by a bird**. The micro-Doppler simulator + KTH classifier that would change this is Stage 2 and is not built | ADR-010 amendment 2026-12-05; CLAUDE.md Architecture (Track S) |
| Operator marks changing a threshold live | The camera tab's calibration panel writes **labels only** (owner decision 2026-12-05). No retraining from marks, no live sensitivity override, no automatic re-freeze: a re-freeze is a separate experiment with its own pre-registration | ADR-010 amendment 2026-12-05 (later) |
| A false-alert **rate** computed from operator marks | A person marks what they notice, so misses are under-counted by an unknown amount. The export sets `false_alerts_per_hour: null` with the reason attached and reports precision instead; `missed` marks are a lower bound on misses, never a recall denominator | `experiments/E-marks/marks_to_labels.py`; `tests/unit/test_marks.py` |
| Marks from a test clip choosing anything | `eval/video_roles.py` resolves every clip's split role from the frozen records; role `test` (rule 11) and role `unrecorded` (cannot be shown to be outside the test set) are quarantined, kept and reported, never used | same files; CLAUDE.md rule 11 |
| A radar-tab alarm at a threshold nobody measured | The tab does raise alarms now, but only from `configs/radar/demo_operating_point.json`, frozen from `experiments/E1-radar-centre` by a rule fixed before the run; the server refuses to start the live source if that file is missing or was frozen on another geometry | ADR-010 amendment 2026-12-05; CLAUDE.md rule 10 |
| IMM forecaster | Not implemented; reported as "not run", SC2 partly met | ADR-006 Section 4c |
| Tuning on any test set | Thresholds are chosen on validation and frozen | CLAUDE.md rule 11 |

## Known limits that are measured, not fixed

| Limit | Measured | Where it is pinned |
|---|---|---|
| Simulated-radar detection range for a drone-RCS target, **demo radar config** | Pd 1.00 at 400 m, 0.42 at 450 m, 0.00 at 500 m | `configs/radar/panel_fixtures.json` (`t600_12`); re-measured in `experiments/E1/RESULTS.md` |
| Same target, **default `RadarRenderConfig`** (what E1 uses) | Pd 1.00 out to 800 m - the 450 m limit is the DEMO calibration (20 dB at 500 m), not the chain; the default puts 20 dB at 1000 m, 12 dB more sensitive | `experiments/E1/RESULTS.md`, `experiments/E1/final.json` |
| Two targets close together | merge into one plot within about 6 deg; 40 m apart in range both are lost, 80 m apart one is lost (CA-CFAR training-window masking) | same file (`merge_az_4deg`, `masked_r_40m`, `masked_r_80m`) |
| Radar-frame morphology at the image border | a target in the first range cell is eroded | F-12-07; strict xfail in `tests/unit/test_radar_chain_near_range.py` |
| CA-CFAR Pfa, interior of the frame | 1.001e-4 against a nominal 1e-4 over 73.4M cells (SC7 passes) | `experiments/E1/sc7_followup.json` |
| CA-CFAR Pfa, outermost 10 range cells at each end | 1.101e-4, **10% high**, nominal outside the CI: `edge_mode="nearest"` folds the training window | same file; same border band as F-12-07 |
| H1 lead time at a controlled false-alert rate (SC2), volume 150 m north | **not met**: at 0.44 false alerts/h the recall at lead >= 20 s is 0.000 and the median lead 2.5 s; 20 s of median lead costs 125 false alerts/h. Class-agnostic chain, CV forecaster, no IMM arm | `experiments/E1/RESULTS.md` |
| Same (SC2), volume **on the radar** - the demo's geometry, **at the shipped 5 Hz rate** | **rate leg met, lead leg not met.** At the frozen demo point (`p_raise` 0.025): **0 false alerts in 2.283 h (0.00/h)**, H1 recall **0.714** [0.603, 0.825], **median lead 10.7 s**, recall at lead >= 20 s **0.016** against a 0.40 floor. Still class-agnostic, CV only, no IMM | `experiments/E1-radar-5hz-fine/RESULTS.md`; `configs/radar/demo_operating_point.json` |
| Superseded, kept for comparison: the same geometry at **2 Hz** | At `p_raise` 0.030: 2 false alerts in 2.283 h (0.88/h), recall 0.794 [0.683, 0.889], median lead 11.1 s, recall at lead >= 20 s 0.000. 20 s of median lead cost **42** false alerts/h there, against **8.8/h** at 5 Hz | `experiments/E1-radar-centre/RESULTS.md`; `experiments/E1-radar-5hz/RESULTS.md` |
| "0.00 false alerts/h" is a point estimate from **zero events**, not a proof of silence | Zero false alerts in 2.283 h gives a one-sided 95% upper bound of about **1.3/h** by the rule of three - so the measurement **cannot exclude** a true rate slightly above SC2's 1.0/h bar. The point estimate meets the bar; the interval does not settle it | `experiments/E1-radar-5hz-fine/RESULTS.md`, last section |
| The demo's radar alarm rate is a lower bound | The rate above is measured against families S1-S3 only: straight-line benign passes. S5-S8 (approach-and-abort, flocks, degraded sensing) are not built, so harder traffic is unmeasured | same file, section 6 |
| The 5 Hz operating point sits on a **plateau the data cannot resolve within** | `p_raise` 0.025 and 0.027 produce identical recall, lead and false-alert numbers, as do 0.021 and 0.023: with 63 event scenarios and 2.283 benign hours, neighbouring thresholds flip no decisions. The frozen value is "somewhere on this plateau", not an optimum, and that is why no third grid was run | `experiments/E1-radar-5hz-fine/RESULTS.md` |
| False plots in the scenario frames are **not exactly zero at 5 Hz** | **1 false plot in 60,000 frames** (1.667e-5/frame), against **0 in 24,000** for E1 and E1-radar-centre. Reported because an earlier draft of the 5 Hz results rounded this to "0.000" | `experiments/E1-radar-5hz/final.json` `detection` |
| In the Radar Simulation developer view the CFAR chain can miss scenario targets | e.g. a drone at 250 m is lost when a bird sits 100 m nearer and 15 deg away; in the scripted fallback source a drone-RCS target beyond ~450 m is lost (that source uses the demo calibration); the view prints which targets it found | `eval/radar_scenario_source.py` `found_by_chain`; same mechanism as the rows above |
| The 360 deg PPI's azimuth seam at +-180 deg | `edge_mode="nearest"` treats +-180 deg as an image edge and does not wrap it, so the CFAR training window folds there. Measured Pfa in that band 1.072e-4, **7% high but with the nominal still inside its CI** [9.76e-5, 1.17e-4] over 4.32M cells - unlike the range edge, this is not resolved as a bias at that sample size. A target crossing the seam may behave slightly differently from one in the interior; nothing measures that yet. **Not fixed**: wrapping the azimuth axis is an algorithm change and needs the owner's approval | `experiments/E1/sc7_followup.json` (`azimuth_seam` region); `imgproc/cfar.py` |
| The sweep line on the PPI | Cosmetic only, and since 2026-12-05 **decoupled from the data rate**: the line completes one revolution per second at a fixed rate the browser chooses, while data arrives as one complete 360 deg frame every **0.2 s** (5 Hz). The caption under the canvas says so. Blips still never advance between frames - no interpolation exists anywhere, because it would draw positions nothing measured | `apps/web/radar.js` `drawSweep`, `SWEEP_PERIOD_S`; caption `rsweep-note` |
| The displayed radar range is **not** the measured range | The PPI defaults to a **200 m** display zoom (selectable 200 / 500 / 1000 m) so the 60 m protected volume is legible, but the chain always renders and detects to **1000 m** on E1's grid. Targets beyond the zoom stay in the table and are counted on the canvas as "görüş dışı: N", never silently clipped | `apps/web/radar.js` `planGeometry`, `viewGrid`; `tests/unit/test_web_radar_geometry.py` zoom arm |
| The live demo runs the detector on a numerically different input path from every reported number | `fast_upload=True` converts uint8 to float on the GPU (118.8 -> 50.5 ms per 4K detect call). Against a control arm that ran the default path twice (exactly 0 difference): boxes move <= **2.4e-4 px**, scores <= **2.2e-6**, no label changed. Off by default; `benign_eval`, `clip_behaviour`, `warning_eval` and the frozen test runs all stay on the exact path, and a test pins that `shared()` keys its cache on the flag | `src/airews/detect/runtime.py` `_to_input`; `tests/unit/test_video_speed.py`; ADR-010 amendment 2026-12-05 |
| Pre-resizing a frame before the detector | Would be faster again on 4K, but it changes the detector's input materially, so it needs its own measurement against the frozen test splits | same ADR section |
| Detector bird recall | 0.61 on the Halmstad test split | `experiments/E-detector-v1/final_test.json` |
| False alarms per minute on target-free footage | one 59 s cloud clip only: 0 alarms, 0 warnings | `experiments/E-detector-v1/benign_footage.json` |

A change to any limit above needs its own measurement and, for an algorithm or threshold change, the
owner's approval.
