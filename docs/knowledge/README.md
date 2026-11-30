# Knowledge packs

One short file per agent: only what that agent needs to do its job. Agents read **their own pack** plus `docs/LESSONS.md` at the start of every task, and open `docs/ROADMAP.md` only at the sections their pack points to.

Source of truth: `docs/ROADMAP.md` (v1.1) and `CLAUDE.md`. If a pack disagrees with them, the roadmap wins and the pack is fixed (lead's job). Packs are versioned in git; a change to a pack is a commit with a reason, and the agent's exam (`tests/exams/<agent>/`) is rerun.

| Pack | Agent | Starts at | Owns |
|---|---|---|---|
| `shared-rules.md` | everyone | - | rules every agent follows |
| `data-curator.md` | A1 | Step 0 | `data/`, `src/airews/data/`, `docs/data_cards/`, `docs/LICENSES.md` |
| `scenario-sim.md` | A2 | Step 1 | `src/airews/scenario/`, `configs/scenarios/` |
| `radar-sensor-sim.md` | A3 | Step 1 | `src/airews/sensor/`, `src/airews/frames/` |
| `tracker.md` | A4 | Step 1 | `src/airews/track/` |
| `eval-bench.md` | A5 | Step 0 | `src/airews/eval/`, `experiments/`, `docs/reports/` |
| `qa-reviewer.md` | A6 | all | read-only; `tests/planted_bugs/`, `docs/reviews/` |
| `microdoppler-sim.md` | A7 | Step 2 | `src/airews/microdoppler/` |
| `signal-processing.md` | A8 | Step 1 | `src/airews/imgproc/`, `src/airews/dsp/`, `src/airews/video/` |
| `classifier-ml.md` | A9 | Step 1K | `src/airews/classify/` |
| `forecaster.md` | A10 | Step 3 | `src/airews/forecast/` |
| `risk-engine.md` | A11 | Step 3 | `src/airews/risk/` |
| `docs-compliance.md` | A12 | Step 4 | `docs/` (except paths owned by others), `README.md` |
| `demo-web.md` | A13 | Step 1 | `src/airews/stream/`, `apps/web/` |

Each pack has the same sections: Mission, Read first, Contracts, Key facts, How to work, Exam, Gates you feed, Do not, Handoff. Values marked [A] are assumptions (change only via ADR); [V] are verified facts with a date.
