# ADR-006: Post-sprint re-plan (2026-12-01 → 2026-12-08)

| | |
|---|---|
| Status | Proposed (approved by owner, 2026-12-01) |
| Date | 2026-12-01 |
| Scope | Work order for the remaining days; revives items ADR-005 Section 6 cut |
| Depends on | ADR-002 (KTH label map, split, background method), ADR-005 (video-radar fusion, unchanged) |
| Amends | ADR-005 Section 6 (cut list), `ROADMAP.md` Section 11.1 (order of work) |

All decisions below are [A] unless marked otherwise. They change only through a new ADR.

## 0. Why this ADR exists

ADR-005 planned a 5-day sprint (2026-12-01 → 2026-12-06) for the fused video + simulated-radar demo. That
work was done in one day: see the gate report `docs/reports/sprint-2026-12-01-gate.md` (T-5-07). To make
room for the sprint, ADR-005 Section 6 cut items that are on the CLAUDE.md / `ROADMAP.md` §15.2
**never-drop** list. Those items are:

- the KTH spectrogram image-processing chain;
- the real-trained KTH classifier;
- the lead-time vs false-alert curves;
- the calibrated alert thresholds;
- replay mode.

With about 7 days left, the owner decided (2026-12-01) to bring them back in a fixed order.

## 1. Order of work (owner decision, 2026-12-01)

1. **Phase A, 12-01: urgent demo fixes.**
   - "Unclassified" boxes. Root cause: `make demo` ran in `.venv` without the `video-classifier` extra,
     so torch was missing, and the UI wrongly reported the classifier as loaded. Fixed in T-6-01: the
     real classifier state is probed and its reason is shown.
   - The OS file-dialog video picker with upload to `data/uploads/` (T-6-02).
2. **Phase B, 12-02 → 12-04: Step 1K, the KTH branch (top priority).** Steps, in order:
   - loader and md5 check (T-6-10, data-curator);
   - frozen recording-level split (T-6-11, eval-bench);
   - STFT spectrogram plus time-Doppler thresholding/CFAR, morphology and handcrafted features
     (T-6-12, signal-processing);
   - handcrafted baseline, then CNN, both real-trained, with a label-shuffle control (T-6-13,
     classifier-ml);
   - a one-time test evaluation after configs are frozen (T-6-14, eval-bench);
   - a spectrogram panel in the demo (T-6-15, demo-web).
3. **Phase C, 12-05: video demo quality.** Alerts must actually fire with a demo zone. Speed: classify
   per track every N frames, and downscale the detection input. Close the classifier domain gap using
   dev-split videos only. Fix sparse radar plots.
4. **Phase D, 12-06: synthetic radar and the headline metric.** Seeded scenario families, E1 including
   SC7, an H1 lead-time vs false-alerts/h curve with the CV baseline, and replay mode. IMM only if time
   remains; otherwise it is reported as not done.
5. **Phase E, 12-07 → 12-08: release.** qa-reviewer gate, MP4 backup (SC6), report and presentation,
   README, licence table.

## 2. What stays cut

These items stay cut and are reported honestly as "not run", never estimated:

- Step 2: micro-Doppler simulator. The SC3 synthetic-only and mixed arms therefore stay unrun.
- Step 6: GM-PHD/MHT/JPDA and class-aware integration.
- Step 7: E6, E10, E11, E12 and red-team.
- H4 and flocks.
- Secondary validation sets.

## 3. Reverse if

Only by a new ADR. If Phase B slips past 12-04, Phase C shrinks first; Phase D shrinks to E1/SC7 plus a
CV-only lead-time curve. The never-drop list itself is unchanged.
