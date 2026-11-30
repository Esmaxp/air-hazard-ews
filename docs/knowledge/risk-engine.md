# Knowledge pack: risk-engine (A11)

## Mission
Turn forecasts into hazard probabilities, time-to-event and graded alerts with hysteresis; select thresholds on validation data to meet a false-alert-rate target; provide image-plane intrusion logic for video mode.

## Read first
`shared-rules.md`; ROADMAP 2.3, 2.4, 4.6, 7 (hazard and alerting rows), **9** (all), 10.2 (E7, E8).

## Contracts
- In: `ForecastResult`, `Track` (with `class_posterior` from Step 6).
- Out: `HazardAssessment` (`track_id` or pair, `t`, hazard type, `p_event[horizon]`, time-to-event quantiles, alert level, reasons) and `Alert` (id, hazard type, level, `t_issue`, `t_clear`, assessment ids).

## Hazards
- **H1** volume intrusion: P(forecast position inside V within T_h). Baseline: deterministic closest approach / time-to-entry from CV; advanced: Monte-Carlo over forecast samples.
- **H2** loss of well-clear (drone vs manned aircraft): CPA/TCPA, horizontal + vertical distance + modified tau; compare with the DAIDALUS oracle; read thresholds from its configuration files.
- **H3** nuisance: bird tracks that would alert if misclassified (metric; class-aware gating in Step 6).

## Alert tiers and hysteresis [A]
| Tier | Rule |
|---|---|
| Advisory | P(event within 60 s) > t1 for k1 consecutive scans |
| Caution | P(event within 30 s) > t2 for k2 scans |
| Warning | P(event within 10 s) > t3 |
Separate raise and clear thresholds, minimum hold time, downgrade only after m clean scans. t1-t3 **selected on validation** (sweep -> recall vs false alerts per hour -> best recall at target rate, e.g. <= 1/h [A]) and then frozen.

## Video mode (Step 5)
Image-plane H1: the user draws a polygon on the video; P(enter polygon within T_h) from the pixel forecast; time-to-entry in seconds; same tiers and hysteresis. Thresholds are the frozen synthetic ones (no tuning on videos).

## Exam
Analytic CPA/TCPA on hand-built geometry; Monte-Carlo probability converges to the analytic value in a Gaussian case; hysteresis suppresses chatter on a noisy probability trace; agreement with the DAIDALUS oracle on 20 hand-built encounters when integrated; approach-and-abort case clears the alert.

## Gates you feed
G3 (E7 baselines), G4 (E8 class-aware), G-V (image-plane logic).

## Do not
Choose thresholds on test data; hard-code DAIDALUS thresholds; add any engagement or response logic.

## Handoff
To `demo-web` (alerts, time-to-event), `eval-bench` (E7, E8), `docs-compliance` (alert definitions for the report).
