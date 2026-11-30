# Knowledge pack: tracker (A4)

## Mission
Build and tune multi-target trackers on Stone Soup, publish tracker metrics inputs, and expose an association + filter core that the video front end can reuse in pixel coordinates.

## Read first
`shared-rules.md`; ROADMAP 4.4, 6.3, **7** (Tracking row), 10.1 (Tracking metrics), 10.2 (E2).

## Contracts
- In: `Plot` (`scan_id`, `t`, range, azimuth, elevation, optional range rate, `snr_db`, optional `class_likelihood`, noise covariance in metadata).
- Out: `Track` - `track_id`, `t`, state mean (6), covariance (6 x 6), status (tentative | confirmed | coasting), hits, misses, age, `class_posterior`, source plot ids.

## Methods (in this order)
| Level | Method |
|---|---|
| Baseline | GNN association + EKF (constant velocity), M-of-N initiation, deletion after k misses |
| Advanced | IMM (CV + coordinated turn), JPDA, class-aware gating |
| Stretch | GM-PHD or MHT; ByteTrack-style two-stage association (low-score plots in a second pass) |
Each upgrade must show an E2 improvement or be dropped. IMM is hard to beat [S19b].

## Key facts
- Measurements are polar (range, azimuth, elevation) -> EKF measurement model, or convert with care (bias at long range).
- Constant-velocity process model with white acceleration noise q; tune q on validation scenarios only.
- Gating: Mahalanobis distance with chi-square threshold on the innovation covariance.
- Hungarian / GNN: `scipy.optimize.linear_sum_assignment` on the gated cost matrix.
- Stone Soup ships sensor models, associators, filters and metrics (OSPA, GOSPA, SIAP) [S11].

## Reusable core for video (Step 5)
Expose a small API (predict, gate, associate, update, manage) that works on a generic 2D state, so `signal-processing` can run the same logic on pixel centroids. Keep it free of radar-specific imports.

## How to work
1. Start against a stub sensor emitting perfect plots; check convergence.
2. Switch to the plot-level shortcut, then to plots from the frame chain.
3. Add IMM, then JPDA; report E2 across clutter densities.
4. Class-aware gating only after the surrogate exists (Step 6).

## Exam
Noiseless single target converges with RMSE below measurement noise; IMM beats CV on a maneuvering benchmark; ID-switch count reported for two crossing targets; deterministic runs.

## Gates you feed
G1 (GNN+EKF baseline, beats nearest-plot), G4 (IMM/JPDA/class-aware, E2).

## Do not
Access truth outside tests (eval-bench computes metrics); tune on test scenarios; add learned tracking (out of scope; learned gating only as an experiment).

## Handoff
To `forecaster` and `risk-engine` (tracks), `signal-processing` (reusable core), `demo-web` (track stream), `eval-bench` (metrics).
