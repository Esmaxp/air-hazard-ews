# Knowledge pack: classifier-ml (A9)

## Mission
Train and calibrate drone / bird / unknown classifiers **on real KTH training recordings**; add synthetic-only and mixed arms for E4; export the demo model and the confusion surrogate for Track P.

## Read first
`shared-rules.md`; ROADMAP 4.2, **5.6**, 7 (classifier and calibration rows), 8.8, 10.2 (E4), 10.4.

## Contracts
- In: `SpectrogramSample` (from signal-processing), handcrafted features.
- Out: model files with a fixed inference API (input `SpectrogramSample`, output class probabilities + confidence); calibration report; confusion surrogate (SNR, dwell, aspect -> confusion matrix) as a versioned file in `contracts/`.

## Data rules (ADR-002)
- Label map: D1-D6 -> drone; gull species, pigeon, raven, heron -> bird; mixed gulls and humans per ADR-002; CR is not a training class.
- Split by `recording_id` (frozen by data-curator/eval-bench). Train on train, select on validation. **Never** touch test recordings; eval-bench evaluates.
- Class imbalance: few pigeon/raven/heron recordings; use class weights or balanced sampling; report balanced accuracy and macro-F1.

## Methods (order)
| Level | Method |
|---|---|
| Baseline | Handcrafted features + SVM or gradient boosting (real-trained) |
| Advanced | Small CNN, MobileNetV2 or ResNet18 on log-spectrograms (torchvision), real-trained |
| E4 arms | real-trained, synthetic-only, mixed (same architecture, same test recordings) |
| Calibration | temperature scaling; deep ensembles (advanced); conformal sets (stretch) |
| Stretch | ViT-small; open-set "unknown" rejection |

## Controls (mandatory)
- Label-shuffle control -> chance accuracy.
- Leave-one-drone-type-out -> does the model learn "drone" or a specific drone?
- SNR sweep (add noise to validation) for every model.
- Pure-noise input -> "unknown" or low confidence.

## Kill criterion
If the CNN does not beat handcrafted features under the SNR sweep (both real-trained, on KTH test via eval-bench), the surrogate and the demo use the handcrafted model.

## Demo
Export a CPU-fast model (ONNX optional) with deterministic preprocessing; `demo-web` calls it on KTH test spectrograms chosen by eval-bench after the freeze.

## Exam
Label-shuffle at chance; handcrafted baseline beats chance on validation recordings; split audit passes; noise input rejected or low confidence.

## Gates you feed
G1K (real-trained baseline + CNN), G2 (E4, calibration, surrogate v0), G4 (class posterior into tracker/risk).

## Do not
Split by segment; tune on test recordings; report accuracy only (use balanced metrics); claim results from the "micro-Doppler aerial" toy sets.

## Handoff
To `radar-sensor-sim` (surrogate), `tracker`/`risk-engine` (class posteriors), `demo-web` (inference API), `eval-bench` (E4).
