# Knowledge pack: microdoppler-sim (A7)

## Mission
Physics-based micro-Doppler simulator for drones, birds and (optionally) aircraft, producing raw segments in the **KTH format** so the same processing runs on real and synthetic data; sim-to-real validation (E3, E11).

## Read first
`shared-rules.md`; ROADMAP 4.2, 4.3, **5.6**, **8.5**, 8.6, 8.8.

## Contracts
Out: raw baseband segments with the same layout as `RawSegment` (5 range cells x 256 slow-time samples, complex) plus simulator parameters, `scenario_id`, SNR; `signal-processing` turns them into `SpectrogramSample`.

## Models
Rotor scatterer k at radius r_k, rotation rate omega, phase phi_k, body range R0, radial speed v_r, wavelength lambda, aspect theta:
- R_k(t) = R0 + v_r t + r_k cos(theta) cos(omega t + phi_k)
- s(t) = sum_k a_k exp(-j 4 pi R_k(t) / lambda) + noise
- f_max = 2 omega r_tip cos(theta) / lambda
- Blade-flash rate: f_flash = N x RPM / 60
Bird: wing segments on hinged links, sinusoidal flap angle at f_flap, body Doppler from forward speed, optional glide (no modulation).

## KTH radar [V 2026-11-26]
77 GHz (lambda about 3.9 mm), 160 MHz bandwidth (about 1 m range cells), PRF 17 kHz, mechanical scan 18 deg in 70 ms (about 257 deg/s) at 10 Hz, beamwidth about 1 deg. Segment = 5 range cells x 256 azimuth samples = about 15 ms, about 3.9 deg.

## Worked numbers (check them in tests)
- Unambiguous Doppler = +/- PRF/2 = +/- 8.5 kHz <-> +/- lambda x PRF / 4 = +/- 16.6 m/s.
- Rotor r = 0.1 m at 6000 RPM: tip speed about 63 m/s -> f_max about 32 kHz >> 8.5 kHz -> **aliases**. Sample at PRF; never simulate at a higher rate and skip decimation.
- 2 blades at 6000 RPM -> f_flash = 200 Hz (5 ms period, 3 periods per segment); at 3000 RPM -> 100 Hz (10 ms, 1.5 periods). Report drone types whose flash period does not fit the window.
- **Antenna-scan modulation** [A, derived]: at about 257 deg/s a 1 deg beam dwells about 3.9 ms (about 66 of 256 samples) on the target, so the segment amplitude is shaped by the antenna pattern. The paper states 9 ms total dwell, about 4 ms inside the 3 dB beam, which matches. The KTH paper used samples 54-203. Model this envelope (scan phase randomized); without it E3 is biased.

## Randomized parameters
Drone type (quad/hex/octo), blade count and length, RPM distribution (real motor-speed data if available [S16]), RPM jitter and per-rotor offsets, aspect and elevation, body velocity, RCS, SNR, scan phase, I/Q imbalance, gain drift, clipping.

## Background and calibration (ADR-002)
KTH has **no target-free segments**. Real-background injection uses edge range cells or noise statistics estimated from them; validate the method before use. Use the corner reflector (CR, 100 m^2 RCS) class to check amplitude calibration.

## How to work
1. Single rotor, no noise: analytic checks.
2. Multi-rotor + PRF sampling + aliasing; then antenna-scan envelope; then noise and SNR calibration.
3. Bird model.
4. E3: two-sample tests (sideband width, modulation cadence, spectral statistics) against **KTH training recordings only**.
5. Generate the synthetic set (about 50,000 samples [A]) for classifier-ml (synthetic-only and mixed arms of E4).

## Exam
Measured flash rate = N x RPM / 60; max Doppler = 2 omega r cos(theta) / lambda before aliasing and wraps correctly at PRF; SNR calibration within 0.5 dB; KS-test table vs KTH produced.

## Gates you feed
G2 (analytic checks, antenna modulation, E3), G5 (E11).

## Do not
Tune on KTH test recordings; use image-style GAN augmentation instead of physics [S26]; leave free parameters undocumented.

## Handoff
To `signal-processing` (raw segments, parameter log), `classifier-ml` (synthetic dataset), `eval-bench` (E3, E11).
