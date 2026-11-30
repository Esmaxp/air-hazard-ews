# ADR-004: Truth namespace and who may import it

| | |
|---|---|
| Status | Proposed (lead, 2026-11-30; owner approval needed at G0) |
| Date | 2026-11-30 |
| Scope | `contracts/truth.py`, CLAUDE.md rule 3, ROADMAP 6.2 |

All decisions below are [A]. They change only through a new ADR.

## Context
CLAUDE.md rule 3 says only `src/airews/eval/` may read synthetic truth. The architecture, however, needs two other readers:
- `scenario-sim` writes the truth.
- `radar-sensor-sim` renders `RadarFrame`s and shortcut `Plot`s from truth positions.

The rule is meant to keep truth out of the modules under test. It does not stop simulators from simulating.

## Decision
1. **Separate module.** Truth lives only in the separate module `contracts.truth` (`Scenario`, `EntityTruth`, `HazardEvent`). The public part of a scenario is `contracts.scenario.ScenarioSpec`. It holds the scenario id, seed, family, duration, radar config and protected volumes, and every module may use it. `contracts/__init__.py` does not re-export the truth module.
2. **Allowed importers:**
   - `src/airews/scenario/`, which produces truth;
   - `src/airews/sensor/` and `src/airews/frames/`, which simulate sensor output from truth;
   - `src/airews/eval/`, which computes labels, metrics and the truth overlay.
   No other package may import it, including `imgproc`, `dsp`, `track`, `forecast`, `risk`, `classify`, `microdoppler`, `video`, `stream` and `data`.
3. **No truth in simulator outputs.** `RadarFrame`, `Plot` and `VideoDetection` reject unknown fields and have no truth or entity-id fields.
4. **Truth overlay.** Only `eval/` may construct the truth overlay (`TruthOverlay`, `TruthMarker`). `stream/` may only pass it through.
5. **Enforcement.** `tests/unit/test_truth_firewall.py` runs in CI. It does an AST scan of `src/airews/` (including function-local and `importlib` imports), checks the contract fields, and runs a self-test with planted violations.
6. **Training labels are not covered here.** KTH labels inside `RawSegment` and `SpectrogramSample` are not synthetic truth. Rules 3 and 11 cover them, and their test-split discipline is enforced by `eval-bench` splits, not by this import rule.

## Rationale
- The allowed list is the minimum set that can run the simulation.
- The firewall stays mechanical: one module name and one import scan.

## Reverse if
- **Another module needs truth.** If, for example, `microdoppler` needs entity motion for signal simulation, it is added to the list by a new ADR. The module's outputs must stay truth-free.
- **Truth leaks through simulator outputs.** If a planted-bug drill (T-0-04) shows truth leaking from `sensor/` or `frames/` into their outputs, the outputs get an additional field-level test.
