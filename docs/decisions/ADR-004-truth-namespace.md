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

## Amendment (2026-11-30, T-0-02c): closing qa-reviewer T-0-04 F-01 and F-02

Both "Reverse if" conditions above fired. qa-reviewer's planted-bug drill (T-0-04) showed:
- **F-02 (subclass smuggling).** `extra="forbid"` on `ContractModel` rejects unknown *keyword arguments* but does not stop a **subclass** of `RadarFrame`, `Plot` or `VideoDetection` from declaring new fields; every contract check and `isinstance` boundary (e.g. `StreamMessage.frame`) accepted such a subclass carrying truth (drill PB07: `AnnotatedRadarFrame(RadarFrame)` with `entity_ids`). Rule 3's field-emptiness guarantee only held for the exact three classes, never their subclasses.
- **F-01 (scanner bypass).** The AST firewall scanner (Decision item 5) matched only literal `import contracts.truth` / `TruthOverlay(...)` forms. It missed `import contracts` followed by attribute access `contracts.truth.X`, a dynamic `importlib.import_module(computed_name)`, an import alias (`TruthOverlay as Overlay`), and the pydantic bypass constructors `model_construct` / `model_validate`.

**Decision (amends Decision items 3 and 5 of this ADR):**
1. `RadarFrame`, `Plot` and `VideoDetection` are now `typing.final` and raise `TypeError` from `__init_subclass__` if anything subclasses them. No code anywhere may create a narrower or wider version of these three boundary contracts. Enforced in `contracts/radar.py` and `contracts/video.py`.
2. The field-name hygiene check (`test_no_truth_fields`) is widened to also cover `Track` and `AlertView` directly (they have no legitimate truth-adjacent field name). `StreamMessage` and `SpectrogramPanel` are **not** in this check yet: `StreamMessage.truth_overlay` is the sanctioned truth-overlay channel (Decision item 4), gated by its own `mode != "video"` validator, and `SpectrogramPanel.source_label` trips the `"label"` substring without carrying truth. Excluding whole models is a stopgap: qa-reviewer's T-0-02c review (N-04) asks for one check over all contracts with a per-field allowlist (`truth_overlay`, `source_labels`, `source_label`), scheduled before the first Step 1 producer merges.
3. `tests/unit/test_truth_firewall.py`'s scanner (`scan_tree`) is extended to resolve import aliases and catch: `contracts.truth` reached via attribute access, a non-constant argument to `importlib.import_module`/`__import__` (fails closed — flagged regardless of content, since it cannot be verified safe statically), an aliased `TruthOverlay`/`TruthMarker` constructor call, and `TruthOverlay.model_construct(...)` / `.model_validate(...)`. A new static check also flags any `ClassDef` in `src/airews/` that derives from `RadarFrame`, `Plot` or `VideoDetection` (defense in depth; redundant with point 1's runtime guard but gives a readable CI message without needing to execute the code).
4. Contracts version bumps to **0.2.1** (`contracts/_base.py:CONTRACTS_VERSION`) for points 1-2; no field was removed or renamed, so existing valid data still validates.

**Not closed by this amendment** (qa-reviewer's own timing table, F-03 through F-14): entity identity hidden in legal id/string fields (F-03, undetectable by any import or field check since `sensor/` is a legitimate truth reader — tracked, not fixed, here), silent NaN (F-04), degree-slip near boresight (F-05), undefined angle/sign/time conventions (F-06), risk-contract strictness (F-08), UI source-label enforcement (F-09), stream auditability (F-10), KTH label consistency (F-11), and the three low-severity hygiene items (F-12-F-14). These are scheduled per `docs/reviews/contracts-v0.2.md`'s timing table (before the first Step 1 producer merges, before G1K, before G-D, or any time), not before G0.

A fresh qa-reviewer pass must verify this amendment before it counts toward G0 (the fix owner, here the lead, does not sign off its own fix).
