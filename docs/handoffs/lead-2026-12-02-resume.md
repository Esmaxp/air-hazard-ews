# Lead resume note — 2026-12-02, Phase B in flight

Written because the owner left while two agents were running and the account's 5-hour usage limit was
expected to interrupt the session. **Read this first on resuming.** It is a state snapshot plus the
ordered next steps; it is not a decision record (those are in ADR-006 §4 and CLAUDE.md's status).

## 1. Where main stands

`main` is clean. Last commits, newest first:

| Commit | What |
|---|---|
| `3335c5a` | ADR-006 §4 amendment (CNN gated, Phase D gets the day, IMM not run) + T-6-13 card |
| `a8d5aab` | T-6-11 and T-6-12 task cards |
| `71a793a` | KTH md5 verified + T-6-10 card |
| `ec1adac` | Cleanup: 1.6 GB of duplicates, empty packages documented |
| `4ae2f6c` | Recovered unmerged T-0-03 (eval splits/metrics/runner) and T-0-04 (planted-bug drill) |

`python -m pytest tests -q` → **372 passed, 3 xfailed** (the xfails are qa findings F-03, F-04, N-01).
`make lint` is red with **17 errors on purpose**: 10 in `classify/visual_trainer.py` (owned by the
agent editing it) and 7 semantic rather than cosmetic. Do not "fix" them without reading `ec1adac`.

## 2. What was running when the session stopped

### T-6-21 — visual classifier v2 (`classifier-ml`)

- Worktree `.claude/worktrees/agent-a08f22fcece721b34`, branch `worktree-agent-a08f22fcece721b34`.
- Last wip commit 11:50 (`handoff note skeleton with the RNG inventory`); a `python.exe` was still
  training at 12:55.
- Report `docs/reports/visual-classifier-v2.md` in that worktree: sections 0–4.2 written (data,
  contamination guards, a reproducibility bug it found and fixed, bird-crop audit, baselines, the old
  model re-measured, ablation A0–A4 **and A9 label-shuffle at chance**). **7 TBD markers remain:**
  A6 (128 px), A7 (resnet18), the final run, the dev-clip check, controls, verdict, summary.
- **On resuming: do not start a new agent.** Send the existing one a message; it continues from its
  transcript. If it reports, verify its two load-bearing claims independently before merging, the way
  T-6-20 was verified: that no weights or data are committed, and that the dev-clip check used only
  clips `4457089`, `4446375`, `9623271`.
- It was told: do not extend `ACCEPTED_GLOBAL_SEED_SITES` in `tests/planted_bugs/`, and state the v2
  RNG inventory in its handoff.

### T-6-10 — KTH loader (`data-curator`)

- Dispatched 12-5x, own worktree. Card: `docs/tasks/T-6-10-kth-loader.md`.
- It was told to commit wip state as it goes and to stop cleanly if its requests start failing.
- **On resuming: send it a message, do not re-dispatch.**

Both agents share the account limit. Their work is saved in their worktrees either way.

## 3. Ordered next steps

1. **Resume whichever agent stopped** (message, not a new dispatch). If both are done, merge in the
   order they finished, running the full suite after each merge.
2. **Merge T-6-21** once verified; keep `models/visual_classifier_v1.pth` as the rollback. Relay to
   the owner: old vs new validation macro-F1, bird recall next to the old 0.705, the dev-clip class
   shares, and whether the ADR-005 §6 kill criterion fired. If the new model lost, keep v1 — that is
   a successful documented outcome, not a failure.
3. **Merge T-6-10**, then dispatch **T-6-11** (`eval-bench`, card written). It is small: the split
   algorithm already exists in `src/airews/eval/splits.py` as `split_kth_recordings`.
4. **Dispatch T-6-12** (`signal-processing`, card written) — it needs only T-6-10, so it can go in
   parallel with T-6-11.
5. **Dispatch T-6-13** (`classifier-ml`, card written) after T-6-11 and T-6-12 land. **The
   handcrafted baseline is the deliverable; the CNN is gated** — see ADR-006 §4a and the card's four
   gate conditions. Estimated: baseline 1.5–3 h of agent time, CNN would add 2–4 h, which is why the
   gate exists (a 5–7 h task does not fit one limit window and would push T-6-14 out).
6. **Write T-6-14 and T-6-15 cards** after T-6-12's handoff exists (its outputs determine their
   shape), then dispatch. T-6-14 (one-time test evaluation, after configs freeze) **cannot be
   dropped**: SC3's honesty rests on that single run. T-6-15 (demo spectrogram panel) is the first
   thing to sacrifice if Phase B slips.
7. Then Phase C (12-04), Phase D (12-05→06), Phase E (12-07→08) per ADR-006 §4b.

## 4. Things that will bite whoever resumes

- **A handoff note in `main` is not evidence the code is in `main`.** Before any step gate or
  dependent dispatch: `git branch --no-merged main`, then `git diff --name-status main..<branch> |
  grep '^A'`. This is how T-0-03 and T-0-04 were found missing (see `docs/LESSONS.md`, 2026-12-02).
- **The KTH `.mat` is MAT-file 5.0, 1.4 GB, no lazy read path.** One `scipy.io.loadmat` materialises
  all 75,868 complex segments. This machine's OS memory reaper killed a background server on 12-02
  for exactly this kind of pressure. Do not start a second memory-heavy process casually.
- A background **demo server was killed by the memory reaper** on 12-01 and was deliberately not
  restarted. Start it again only when the owner asks.
- `.claude/worktrees/` was cleaned to 19 removed directories; **their branches were kept**, so any
  agent's history is still reachable by branch name. Do not delete branches to tidy up.
- Owner language: Turkish to the owner, English in code, commits, ADRs and docs.

## 5. Open items that are not Phase B

- qa-reviewer has never reviewed the sprint code (T-5-*) or T-6-01/02. That is Phase E's gate.
- `docs/handoffs/T-5-06.md` was never written (confirmed absent from every branch).
- SC8 hand labels not done. SC7 explicitly unverified. SC2 will be partial by decision (ADR-006 §4c).
- AOD-4's upstream rights are an **open owner decision** before publishing any model trained on it
  (`docs/data_cards/aod4.md`): its own licence is CC BY 4.0 but it was compiled from YouTube-8M,
  Anti-UAV, Pexels and Halmstad, and its licence text warns that third-party content inside it may
  need further permission. Fine for local course use.
