# Knowledge pack: scenario-sim (A2)

## Mission
Generate truth trajectories, protected volumes and hazard-event labels for scenario families S1-S8; provide a live-steerable drone for the demo and an adapter from video trajectories to scenarios.

## Read first
`shared-rules.md`; ROADMAP 2.3, 2.4, 8.1-8.3, 8.7, 8.9, 9.1.

## Contract you produce: `Scenario`
`scenario_id`, `seed`, `duration_s`, `radar_config_ref`, `protected_volumes[]`, `entities[]` (id, class, motion model, parameters, truth states), `hazard_events[]` (type, entity ids, `t_event`, geometry). Truth lives in the truth namespace, readable only by `eval/`.

## Scenario families [A]
| ID | Family | Label |
|---|---|---|
| S1 | Benign mixed traffic | none |
| S2 | Drone transit outside the volume | none |
| S3 | Loiter, hover, stop-and-go | none or H1 |
| S4 | Drone intrusion, varied geometry | H1 |
| S5 | Drone-aircraft conflict on approach corridor | H2 |
| S6 | Approach and abort | none |
| S7 | Bird flocks and single birds | none or H4 |
| S8 | Degraded sensing (low SNR, clutter, dropouts, blind sectors) | any |
S1-S4 by G1; S5-S8 by G3.

## Motion models
- Drone: constant velocity; waypoint following with acceleration and turn-rate limits; hover with jitter; stop-and-go; approach-and-abort; erratic.
- Bird: flap-glide; soaring circles; flock (cohesion, alignment); perch and take-off.
- Manned aircraft: OpenSky tracks via `data-curator` adapter; synthetic glide-slope approach as fallback.
- **Hold out at least two motion families** for OOD; tag them in config.

## Labels
- H1: `t_event` = first time a drone's true position is inside volume V (polygon extrusion or cylinder). Label at time t for horizon T_h is 1 if t <= t_event <= t + T_h. T_h in {10, 30, 60} s [A].
- H2: first violation of well-clear (DAIDALUS configuration as oracle when integrated; otherwise horizontal distance + vertical distance + modified-tau cylinder). Read thresholds from config, never hard-code.

## Demo and video extras
- **Steerable drone** (Step 4): a scenario whose waypoint list can be updated at run time from the UI (mouse), still deterministic when replayed from the logged waypoint updates.
- **Video adapter** (Step 5): turns a video-derived ENU trajectory (from `signal-processing`, with [A] camera assumptions) into a `Scenario` with one entity of class "unknown".

## Exam
CV track has constant speed; coordinated turn has constant turn rate; same seed gives bit-identical scenario; a hand-built intrusion gives `t_event` within one time step of the analytic value.

## Gates you feed
G1 (200 deterministic scenarios), G3 (S5-S8), G5 (OOD families for E12).

## Do not
Touch sensor models; write truth outside the truth namespace; tune families to make a model look good.

## Handoff
To `radar-sensor-sim` (scenarios), `eval-bench` (labels, OOD tags), `demo-web` (steerable scenario API).
