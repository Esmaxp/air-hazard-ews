# T-6-15: the KTH spectrogram panel in the web demo

| Field | Value |
|---|---|
| TASK-ID | T-6-15 |
| Agent | demo-web |
| Date | 2026-12-02 |
| Phase | B (Step 1K, ADR-006) |
| Depends on | T-6-12 (stage images, merged) and T-6-13 (a frozen classifier). The panel can be built against T-6-12 alone and show the stages without a class decision. |
| Priority | **This is the first thing sacrificed if Phase B slips** (lead note, 2026-12-02). T-6-14 is not. |

## Objective

Put the real KTH signal chain on screen: a spectrogram from a real recording, **every intermediate
image of the time-Doppler chain**, and the classifier's decision with its confidence — so the
image-processing contribution the course asks for is visible, not just described in a report.

## Why the stages, not just the spectrogram

CLAUDE.md's image-processing contribution item 2 is the KTH chain: STFT, thresholding in the
time-Doppler plane, morphology, connected components, handcrafted features. A single pretty
spectrogram shows none of that. T-6-12 already returns 11 named stage images
(`TDOPPLER_STAGE_NAMES`, `imgproc.tdoppler.stage_images`) precisely so this panel can show them;
the video mode's `video/stages.py` panel is the house precedent for how to lay them out.

## Inputs

- `docs/knowledge/demo-web.md`, `docs/LESSONS.md`.
- `docs/handoffs/T-6-12.md` — entry points, the 11 stage names, the worked example
  (`experiments/E-tdoppler-v1/worked_example.{json,png}`) as the reference for what the panel
  should look like.
- `docs/handoffs/T-6-13.md` — the frozen classifier's entry point, feature order and class set.
- `contracts/` — `SpectrogramSample`, `StreamMessage` and its spectrogram panel field. **If the
  panel needs a field the contract does not have, that is an ADR plus a version bump, not a
  quiet addition** (CLAUDE.md rule 1). Say so in the handoff and ask the lead first.
- The existing stream server and front end (`src/airews/stream/`, `apps/web/`) — your own code.

## Outputs

1. A spectrogram panel in the web UI showing, for the selected sample:
   - the normalized spectrogram (dB), with **labelled axes**: Doppler in Hz **and** m/s, time in ms;
   - the stage images from T-6-12's chain, both the Otsu and the CFAR branch, in order, each named;
   - the connected-component overlay and the component table;
   - the handcrafted feature values;
   - the classifier's class and confidence, or a clear "classifier not available" message if the
     frozen model is absent (the demo must not crash or silently show nothing — that was T-6-01's
     lesson for the video classifier).
2. A sample selector over the **permitted** recordings (see Constraints), with the recording id,
   raw label and segment index visible on screen.
3. The required provenance labels, verbatim in the UI: **"spectrogram: real KTH recording, scene:
   synthetic"** (CLAUDE.md, ADR-001). The panel must never imply the radar scene is real.
4. Tests: the panel's data path tested without a browser (the stream message carries the stage
   images and the decision), and a test that the UI degrades cleanly when the model or the dataset
   is absent.
5. `docs/handoffs/T-6-15.md`.

## Constraints

- **Which recordings may appear on screen.** CLAUDE.md rule 11: KTH samples shown in the demo come
  only from **test** recordings and only **after** configs are frozen. Until T-6-14 has run, build
  and demonstrate the panel on **train** recordings and say so in the UI and the handoff; switching
  the selector to test recordings is a one-line change afterwards, and T-6-14's run is what unlocks
  it. Do not read a test recording to build the panel.
- The demo is CPU-only and the chain is cheap, but do not recompute 150 segments to render one
  frame: cache the stage images per selected sample.
- Do not reimplement any part of the signal chain. Call `imgproc.tdoppler` and `dsp.spectrogram`.
  If something is missing there, it belongs to `signal-processing`, not to you.
- You own `src/airews/stream/` and `apps/web/`. Do not edit `dsp/`, `imgproc/`, `classify/`,
  `eval/` or `data/`.
- No global seeds; pass a `numpy.random.Generator` where randomness appears at all.
- `python -m <tool>`, never a venv `.exe` shim. Set `PYTHONPATH` to your own worktree
  (`<worktree>/src;<worktree>`) and `AIREWS_DATA_ROOT` to the main checkout's `data/`.
- Do not commit data, cache files, weights or rendered sample images of the dataset (KTH is CC BY
  4.0 and attribution-bound; a figure in the report is fine, a pile of exported frames in git is
  not).

## Acceptance

- `python -m pytest tests -q` green (baseline at dispatch: 543 passed, 3 xfailed — check it, it moves).
- `make demo` serves the panel and it renders end to end on a train recording, with the stages
  visible and the axes labelled in Hz and m/s.
- With the model file absent, the panel still renders the stages and says why there is no class.
- The provenance label is on screen, not only in the handoff.

## Do not

- Do not show a test recording before T-6-14 has run.
- Do not put the video classifier anywhere near this panel: the KTH micro-Doppler model never sees
  video and the visual model never sees spectrograms (ADR-003 §4).
- Do not add a field to a contract without an ADR.
- Do not fake a decision when the model is missing; say it is missing.
