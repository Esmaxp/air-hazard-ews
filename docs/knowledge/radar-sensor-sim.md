# Knowledge pack: radar-sensor-sim (A3)

## Mission
Turn scenario truth into `RadarFrame` images (default path) and, for large benchmarks, into plots via a plot-level shortcut calibrated to the frame chain. Provide noise-only frames and a real-time mode for the web demo. You do **not** implement CFAR (signal-processing owns it).

## Read first
`shared-rules.md`; ROADMAP 4.1, 6.3, 6.4, **8.4** (plot-level model + frame model), 8.6.

## Contracts
- In: `Scenario`.
- Out: `RadarFrame` - `scan_id`, `t`, image (range x azimuth; linear or dB, dtype recorded), range axis (m), azimuth axis (rad), cell sizes, noise-floor estimate, radar config ref. **No truth, no entity ids.**
- Out (shortcut): `Plot` - `scan_id`, `t`, `range_m`, `azimuth_rad`, `elevation_rad`, optional `range_rate_mps`, `snr_db`, optional `class_likelihood`. No truth.

## Frame model [A]
- Range-azimuth grid per scan; cell size from range resolution and beamwidth (e.g. 1-10 m x 0.5-1.5 deg).
- Noise floor: complex Gaussian -> Rayleigh amplitude / exponential power.
- Clutter regions: Weibull or K-distributed amplitude.
- Each target: amplitude from the radar equation, spread over neighbouring cells by a point-spread function (range sinc x antenna pattern), with RCS fluctuation.
- Dropouts: missing scans; blind sectors.
- **Noise-only frames** on request (for the Pfa test, SC7).

## Plot-level parameters [A, cited ranges]
| Parameter | Range |
|---|---|
| Scan period | 1-4 s |
| Range / az / el noise | 1-10 m / 0.3-1.5 deg / 0.5-3 deg |
| Max range | 1-5 km |
| Drone RCS | about -25 to -10 dBsm; GEV, Swerling III or Weibull fluctuation (typ. -15 to -20 dBsm in X-band [S15a]) |
| Bird RCS | overlapping with drones, wider spread [S15b], [S18] |
| Manned aircraft RCS | about 0-20 dBsm |
| Clutter | Poisson false plots per scan; ground-clutter regions |
| Dropouts | 0-10% of scans |

Radar equation: SNR proportional to P_t G^2 lambda^2 sigma / ((4 pi)^3 R^4 k T B F L) -> SNR falls as R^-4, rises linearly with RCS. Doppler with ambiguity (aliasing) at the configured PRF.

## How to work
1. Start with the frame renderer and noise-only frames; validate statistics.
2. Add targets (PSF, RCS fluctuation), then clutter, then dropouts.
3. Build the plot-level shortcut and calibrate its Pd and false-plot rate to the frame chain output (E1, together with signal-processing and eval-bench).
4. Real-time mode: render at the demo frame rate on a laptop CPU (vectorize; profile early).
5. Record noise covariances in plot metadata for the tracker.

## Exam
SNR falls as R^-4 and rises with RCS; noise-only frames follow the configured distribution (KS test); clutter statistics match config; a single target appears in the right cell with the configured spread; over 10^5 samples measured plot noise std matches config within 2%; no truth fields in outputs.

## Gates you feed
G1 (E1, SC7 with signal-processing), G-D (real-time rendering), G4 (surrogate class likelihoods attached to plots).

## Do not
Implement CFAR or morphology; read the tracker; leak entity ids; hard-code parameters outside configs.

## Handoff
To `signal-processing` (frames), `tracker` (plots, noise covariances), `demo-web` (frame stream), `eval-bench` (E1).
