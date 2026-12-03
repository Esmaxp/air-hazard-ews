# ADR-010: Fixed-camera detector path becomes the demo default; the motion-first path is retired from the UI

| | |
|---|---|
| Status | Accepted (owner decision, 2026-12-03) |
| Scope | Which chain `make demo` serves by default |
| Amends | ADR-003/ADR-005/ADR-007 (video front end) for the demo only; the code stays |

## Decision
1. The demo's default page (`/`) uses `/ws/fixed`: a whole-frame fine-tuned detector
   (`airews.detect`, experiment E-detector-v1), a box-merge step, a tracker, a 15-frame
   confidence-weighted class vote ("bilinmeyen" below 0.5), a user-drawn protected zone and
   BILGI / UYARI / ALARM events (`airews.detect.warning`, `airews.stream.fixed_session`).
2. The motion-first `FusedSession` (ego-motion, MOG2, visual classifier, simulated radar) is
   **off the default path**. ~~Its page is `/legacy.html`, `/ws/video` still exists, no code was deleted.~~ **Removed 2026-12-03, see the amendment at the end.**
3. The simulated radar is **not connected** on the new path. It raises no alarm and is not shown.

## Why (evidence)
- Owner's observation: on moving cameras every moving thing is classified; the user wants correct
  results from fixed-camera footage. Measured: the gate against clutter cost 81% of drones
  (ADR-009); the fine-tuned detector reaches test macro-F1 0.825 [0.745, 0.888] on Halmstad
  (`experiments/E-detector-v1/final_test.json`).
- Validation, zone = whole frame, 45 videos: 17/17 drone videos alarm (first alarm at the 1.0 s
  minimum), 0 alarms in 4.8 min of non-drone video (`warning_val.json`).

## Limits stated, not hidden
- Halmstad cameras are pan/tilt tracking cameras, not static ones; the chain is only claimed for
  the footage it was measured on. No empty-sky or clutter-only footage exists in the validation set,
  so false alarms per minute is a lower bound.
- Alarm rule, 1 s dwell, 0.5 unknown threshold and 15-frame window are [A] defaults validated on
  validation videos only. Test was run once for the detector, never for the warning chain.
- Bird recall is 0.61 on test: a bird can be missed or called unknown.

## Reverse if
A fixed-camera benign set (empty sky, clouds, birds, insects) shows false alarms per minute that
the owner will not accept; then the dwell, unknown threshold and detector threshold are re-chosen on
that set's validation part, or the motion-first path returns.

## Amendment, 2026-12-03: the old motion-first interface is removed; a radar simulation tab is added
Owner decision. **Removed** (still in git history; local tag `pre-ui-cleanup` = `ac956c5`):
`apps/web/legacy.html`, `apps/web/app.js`, `src/airews/stream/session.py` (`FusedSession`), the
`/ws/video` endpoint, `tests/unit/test_stream_session.py` and the old plan-view node test. Kept:
`stream/chain1_video.py` (used by `eval/video_pipeline_check.py`), `stream/chain2_radar.py`, the
upload/list/preview endpoints.

**Lost with it, stated:** the motion-first video stages (grey, foreground, Otsu, open/close,
labels), the Advisory/Caution/Warning tiers with time-to-event and the 10/30/60 s forecast dots,
the `[A]` assumptions panel, the MP4 backup recorder (**SC6 now has no UI path**), and the "menzil
bilinmiyor" caption (ADR-008 Section 6 still holds in the removed code's absence: nothing on the
fixed-camera path turns an unreliable class into a range).

**Added:** a "Radar Simulation" tab (`apps/web/radar.js`, `/ws/radar`). Range rings (200 m) and
azimuth lines (10 deg), numbered targets, a target list (No, class, range, azimuth, speed). Data
comes through one adapter, `stream/radar_source.py: RadarTargetSource`; today's implementation is
`eval/radar_scenario_source.py` (scenario file `configs/radar/sim_scenario_demo.json`, five targets
of five classes). **The class is stated by the scenario (`class_source="scenario"`), never perceived**;
the tab is labelled SIMULATION and carries `alarms_enabled: false`. A real radar later replaces only
`make_radar_source()` in `stream/app.py`. The "Developer" section renders the same scenario through
the simulated radar frame and the CFAR + morphology + CCL chain and says which targets the chain
found, so the course's image-processing chain stays visible (CLAUDE.md "never drop").
