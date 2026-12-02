# Lead resume note 2 — 2026-12-02, late evening: Phase B complete except T-6-14/15

Written because the owner is switching Claude accounts. **Read this first.** It supersedes
`lead-2026-12-02-resume.md` (that one's steps 1-5 are all done). It is a state snapshot plus the
ordered next steps; the decisions live in ADR-006 §4 and in CLAUDE.md's status block.

## 1. Where `main` stands

`main` is **clean** and everything dispatched today is **merged**. Newest first:

| Commit | What |
|---|---|
| `34f7901` | **Merge T-6-13** — the real-trained KTH classifier, SC3's one arm |
| `02e368c` | (on the task branch) WIP snapshot taken by the lead when the account limit hit mid-rewrite |
| `755d649` | T-6-14 and T-6-15 task cards |
| `80454b1` | T-6-11 / T-6-12 recorded on main + the rule-11 dispatch lesson |
| `703199c` | Merge T-6-12 — spectrogram and time-Doppler image chain |
| `6069dc0` | Merge T-6-11 — frozen KTH recording-level split |
| `8d17d04` | Merge T-6-10 — KTH loader and per-recording cache |
| `aa118cb` | Merge T-6-21 — visual classifier v2 |

- `python -m pytest tests -q` → **630 passed, 3 xfailed** (measured on `main` after the merge,
  80 s). It was 372 this morning. The 3 xfails are the known qa findings F-03, F-04, N-01.
- `python -m ruff check src tests` → **6 errors**, all pre-existing, none in `classify/`:
  `stream/session.py:196,311`, `video/classifier.py:50` (E501), `tests/unit/test_stream_chain2.py:16`,
  `tests/unit/test_stream_video_source.py:22` (B007). Do not "fix" them without reading `ec1adac`.

## 2. Nothing is running

- **No agent is live.** T-6-13 handed back and was merged. Do not resume it; its branch
  (`worktree-agent-af3e8e3e273a5bd65`) is merged and kept.
- **No training or background Python process exists** (checked: only two idle `node` processes from
  12-01, ~0 s CPU; leave them). Nothing needs to be waited for before starting work.
- The KTH cache `data/kth/cache/v1/` (1.5 GB, git-ignored) is built and valid. `make demo` is **not**
  running and was deliberately not restarted; it must be restarted once to pick up the v2 visual
  weights, when the owner asks.

## 3. What Phase B delivered, and what it honestly does not

**SC3 has one of three arms.** The real-trained arm exists and is measured; the synthetic-only and
mixed arms were never trained because Step 2 (the micro-Doppler simulator) was cut by ADR-005. The
report says "not run — Step 2 cut" and substitutes no estimate. Do not let a later document quote
the KTH paper's numbers in their place.

The deliverable (ADR-006 §4a) is the handcrafted-feature baseline: validation segment macro-F1
**0.9343** [0.862, 0.964] bootstrapped **over recordings**, recording macro-F1 **1.000 (15/15)**,
ECE 0.0206, frozen config hash
`95bcefef9918c8ca154cdedb3df847fb75071baab6f704d293ae29d5c582c79c`, commit `15a8c5f`.

**The CNN is dropped and that is a result, not a failure.** It beats the baseline on clean
validation (0.9771 ± 0.0012 over 5 seeds) and loses at every injected-noise level of the SNR sweep,
with ECE collapsing to 0.72. The kill criterion is worded "under the SNR sweep", so it fires. No CNN
weights are committed. The report states the winning head was chosen on validation and that its
+0.043 is an upper bound. **If anyone later proposes re-promoting the CNN, the thing to re-read is
report §12.4, not §12.3.**

Four findings that bind later work:

1. **The baseline is confidently wrong on empty sky** — 91% of target-free noise called `drone` at
   mean confidence 0.83. Two-class, no reject option. **Detection must gate classification** in the
   demo and in the surrogate.
2. **Recordings 88 and 98 are bit-identical under two different species labels** (`seagull` /
   `black-headed gull`). Verified by the lead. At most 129 independent measurements exist.
3. **Recording 105's segments 114-119 are bit-identical to recording 104's 300-305** (train/val).
   Verified by the lead. Worth 0.0006 of macro-F1, measured in a dropped-segments arm.
4. **`sideband_extent_hz` is dead on real data** (zero in 98.2% of train rows). It was deliberately
   **not** trimmed: trimming on validation and reusing the set on test is the same rule-11 problem
   as tuning a threshold.

## 4. Ordered next steps

1. **Dispatch T-6-14** (`eval-bench`, card: `docs/tasks/T-6-14-kth-test-evaluation.md`). It is
   unblocked: T-6-13's handoff contains the required frozen sentence and the config hash. **This
   task cannot be dropped** — SC3's honesty rests on this single run. The card already requires:
   the metric reported twice (all 14 test recordings, and the 13 without recording 3), bootstrap
   over recordings, and the overlap audit **before** the scoring run. Pass the agent the frozen
   config hash above so it can assert it is evaluating the right thing.
2. **Dispatch T-6-15** (`demo-web`, card written) only if time allows — it is **the first thing
   sacrificed** if Phase B slips. Until T-6-14 has run it must build the panel on **train**
   recordings and say so on screen.
3. **Give `data-curator` the 88/98 entry** for `docs/data_cards/kth_77ghz.md` (T-6-13 open issue 2).
   Small, and it corrects a card whose status is `verified`.
4. Then **Phase C** (12-04, video demo quality), **Phase D** (12-05→06, synthetic radar + E1/SC7 +
   the H1 lead-time curve + replay), **Phase E** (12-07→08, release) per ADR-006 §4b. There is no
   buffer: the schedule uses the deadline day, so the next slip is an owner scope decision.

## 5. Open owner decisions (none of these were answered; do not assume a default)

1. **Three more visual-classifier seeds?** ROADMAP 10.2 wants ≥5 per learned config; 2 were run.
   The figure to quote today is 0.911 ± 0.003 (n=2), not 0.9126.
2. **What Phase C spends its day on:** real-video hard negatives (the v2 clutter defect — thin dark
   structures on bright sky are called `bird`) or demo polish.
3. **AOD-4 upstream publication rights** (`docs/data_cards/aod4.md`) before publishing any model
   trained on it. Fine for local course use.
4. **Re-freeze the KTH split as `kth_split_v2`?** Because recording 3 was read during T-6-12's
   development. The lead's judgement was no: dual reporting in T-6-14 closes it, and a v2 would
   shrink an already 14-recording test set. Still the owner's call.
5. **Report and presentation language** — still unanswered, and Phase E depends on it.

## 6. Things that will bite whoever resumes

- **A handoff note in `main` is not evidence the code is in `main`.** Before any gate or dependent
  dispatch: `git branch --no-merged main`, then `git diff --name-status main..<branch> | grep '^A'`.
  This is how T-0-03 and T-0-04 were found missing.
- **Worktree agents must set `PYTHONPATH="<worktree>/src;<worktree>"` and `AIREWS_DATA_ROOT` to the
  main checkout's `data/`.** The editable install of `airews` points at the main checkout, so an
  agent that forgets this silently tests `main`'s code instead of its own.
- `python -m <tool>`, never a venv `.exe` shim (Windows Application Control blocks the shims).
  `HistGradientBoostingClassifier`'s import was blocked once by Application Control and then worked;
  the documented fallback is `--model random_forest` at 0.8984 ± 0.0011, inside the chosen model's CI.
- **`imgproc/morphology.py` still erodes at image borders.** T-6-12 found that
  `scipy.ndimage.binary_closing` deletes the first and last time frame of a full-width line and
  worked around it in `tdoppler` only. The radar-frame chain (T-1-01's owner) is still affected —
  Phase D needs to know.
- **`FROZEN["calibration"]` names `GroupKFold(5)` while the code uses `StratifiedGroupKFold`.**
  Disclosed, not fixed, because fixing the string would change the frozen config hash. Trust the
  code and the frozen table, not that one string. Re-freezing is an owner decision.
- `.claude/worktrees/` was cleaned earlier today; **the branches were kept**, so every agent's
  history is reachable by branch name. Do not delete branches to tidy up.
- Owner language: **Turkish to the owner**, English in code, commits, ADRs and docs.

## 7. Open items that are not Phase B

- **`qa-reviewer` has reviewed none of today's work** — not T-6-21, T-6-10, T-6-11, T-6-12 or
  T-6-13, and not the earlier sprint code (T-5-*) or T-6-01/02. That is Phase E's gate and it is now
  a large backlog. T-6-13's handoff lists the five claims it most wants checked.
- **The confusion surrogate is not exported.** It needs T-6-14's test confusion matrices plus a
  dwell/aspect axis only Step 2 can supply. What exists and is reusable: per-SNR confusion matrices
  in `experiments/E4-kth-baseline-v1/snr_sweep.json` (6 noise levels).
- `docs/handoffs/T-5-06.md` was never written. SC8 hand labels not done. SC7 explicitly unverified.
  SC2 will be partial by decision (ADR-006 §4c): IMM is not implemented and is reported as "not run".
- **Ownership drift to note, not to fix retroactively:** T-6-13 wrote `scripts/` (unowned) and
  `experiments/` (`eval-bench`'s). T-6-21 did the same with `experiments/`. If this is how the
  project actually works, ADR-001's ownership table should say so rather than being quietly ignored.
