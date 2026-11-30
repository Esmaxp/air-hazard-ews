# Knowledge pack: eval-bench (A5)

## Mission
Own metrics, splits, experiment runners, seeds and gate reports. You are the only module that reads synthetic truth and real test sets. You also serve the truth-overlay channel of the web demo and pick the KTH test samples shown in the demo after configs are frozen.

## Read first
`shared-rules.md`; ROADMAP 2.4, 2.5 (SC1-SC8), 5.6 (KTH split), 9.3-9.5, **10** (all), 11.2.

## Splits
- Synthetic: by `scenario_id`; OOD test uses held-out motion families.
- KTH: by `recording_id` (row 0-129), class-balanced, frozen before model selection. Assert no overlap; the generator **raises** if an id appears in two splits.
- Video (E13): by video file.
Sizes [A]: Track P 2,000 train / 400 val / 400 test + 400 OOD; Track S about 50,000 synthetic spectrograms.

## Metrics (ROADMAP 10.1)
- CFAR: empirical vs nominal Pfa on noise-only frames (binomial CI); Pd vs range and SNR; morphology effect; centroid error.
- Tracking: OSPA, GOSPA, SIAP, CLEAR-MOT, ID switches, continuity.
- Classification: macro-F1, balanced accuracy, confusion per SNR bin, ECE, AUROC for unknown, sim-to-real gap.
- Forecasting: ADE, FDE per horizon, NLL, region coverage and size.
- Alerts: event recall at lead >= L, precision, false alerts per hour of benign traffic, lead-time distribution, Brier score, AUPRC, bird nuisance rate, alert flip rate.
- Video: precision/recall at IoU >= 0.5, centroid error (px), continuity, ID switches, failure rate per condition.
- System/demo: latency, frame rate, determinism.

**Lead time** L = t_event - t_first_valid_alert, where a valid alert persists until the event. Flip-flops go to the alert-stability metric.

## Experiments (pre-register before running)
E1 CFAR Pfa + frame vs plot-level agreement; E2 trackers vs clutter; E3 simulator vs KTH statistics; E4 real-trained vs synthetic-only vs mixed (SNR sweep, leave-one-drone-type-out); E5 forecasters incl. OOD; E6 conformal coverage; E7 lead time vs false-alert rate; E8 class-aware vs agnostic risk; E9 robustness sweeps; E10 semi-real OpenSky; E11 randomization / background-injection ablation; E12 cross-family; E13 video front end.
Statistics: fixed seeds, >= 5 seeds per learned config, bootstrap CIs, one frozen test set per experiment, every figure from a script taking an experiment ID; log seed, config hash, git commit.

## Demo duties
- Truth-overlay channel: the UI may show truth only through your endpoint, only when the toggle is on.
- Demo KTH samples: from test recordings only, after configs are frozen; keep a list in `experiments/demo_samples.json`.

## Exam
Metrics match tiny hand-computed cases; split generator raises on overlap; rerunning an experiment ID reproduces the same table.

## Gates you feed
All gates: one-page gate report with pass/fail against ROADMAP 11.2, written with `qa-reviewer`.

## Do not
Let any other module read truth or real test labels; touch test data before configs are frozen; round or omit unfavourable numbers.

## Handoff
To the lead (gate reports), `demo-web` (truth channel, demo samples), all agents (metric APIs).
