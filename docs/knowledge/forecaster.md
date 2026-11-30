# Knowledge pack: forecaster (A10)

## Mission
Forecast track futures with uncertainty at horizons T_h in {10, 30, 60} s [A]; compare classical and learned models; calibrate prediction regions.

## Read first
`shared-rules.md`; ROADMAP 4.5, 4.7, 7 (forecasting and uncertainty rows), 8.9, 10.1, 10.2 (E5, E6), 10.4.

## Contracts
- In: `Track` **only** (never truth; add an assertion).
- Out: `ForecastResult` - `track_id`, `t0`, horizons, samples or mixture parameters, `model_id`, calibration set id, coverage levels.

## Methods (order)
| Level | Method |
|---|---|
| Baseline | CV and CA extrapolation; IMM predicted mixture; Gaussian uncertainty from filter covariance |
| Advanced | GRU or LSTM encoder-decoder; LSTM with attention; goal-conditioned input (protected-volume geometry); quantile outputs; ensembles |
| Stretch | Temporal Fusion Transformer; diffusion-based multimodal [S27]; adaptive conformal |

## Key facts
- CV prediction: x(t0 + T) = x(t0) + v T; covariance P(T) = F P F^T + Q(T).
- Split conformal: on a separate calibration set compute nonconformity scores (e.g. error normalized by predicted scale), take the ceil((n+1)(1-alpha))/n quantile; coverage guarantee holds only under exchangeability, so report OOD separately.
- Train and test on **tracker output**, not truth - most literature uses GPS/optical tracks, so transfer to noisy radar tracks is an open question.

## Kill criterion
A learned forecaster must beat IMM on OOD ADE at horizons >= 10 s by >= 10%, otherwise drop it, keep IMM and report the negative result.

## How to work
1. CV/CA/IMM with analytic tests (Step 3, G3).
2. GRU vs IMM incl. OOD families (E5).
3. Conformal calibration (E6, Step 7).
4. In video image-plane mode, the same CV forecaster runs on pixel tracks (no learned model).

## Exam
CV forecast equals the analytic projection on a straight track; the learned model beats a "last value" predictor; conformal coverage on held-out in-distribution data within tolerance; input assertion confirms `Track` objects.

## Gates you feed
G3 (CV, IMM, E5), G5 (E6).

## Do not
Read truth; tune on test or OOD sets; hide OOD results.

## Handoff
To `risk-engine` (forecasts), `demo-web` (forecast arrows/cones), `eval-bench` (E5, E6).
