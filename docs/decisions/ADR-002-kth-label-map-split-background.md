# ADR-002: KTH early start, label map, split and background method

| | |
|---|---|
| Status | Proposed (owner decisions recorded 2026-11-30; approved at G0) |
| Date | 2026-11-30 |
| Scope | KTH 77 GHz v1.0 (`docs/data_cards/kth_77ghz.md`), Step 1K, Track S |
| Supersedes | Open items in ROADMAP 5.6 ("decision in ADR-002") |

All decisions below are [A]. They change only through a new ADR.

## 1. Early start
**Decision.** Step 1K (KTH loader, label map, split, spectrograms, real-trained classifier) starts right after G0, in parallel with Step 1.
**Rationale.** The KTH branch does not depend on Track P; it gives a real-trained model early (ROADMAP D11).
**Reverse if.** G0 fails on KTH access or md5; then Step 1K waits and the plan is adjusted.

## 2. Label map
| Raw label | Project class | Role |
|---|---|---|
| D1-D6 | drone | classifier class |
| seagull, black-headed gull, pigeon, raven, heron | bird | classifier class |
| seagull + black-headed gull mixture | bird, `mixed_species=true` | classifier class |
| human_walk, human_run | none | frozen OOD set |
| CR | none | calibration target |

**2a. Mixed gulls.** Kept and mapped to bird. Every derived sample carries `mixed_species=true`. E4 reports results with and without mixed-gull recordings (sensitivity). The data card records the recording count per raw label.
- *Rationale.* Flocks are realistic bird returns; the flag keeps the effect measurable.
- *Reverse if.* The sensitivity analysis shows mixed gulls change bird recall or calibration beyond the bootstrap CI. Then they are excluded and reported as such.

**2b. Humans.** Not a classifier class. human_walk and human_run form a frozen OOD set used to evaluate calibration and conformal coverage (SC4). It is read only by `eval-bench`, and is not used to fit temperatures or thresholds.
- *Rationale.* Humans are out of the air-domain scope; they are a natural OOD probe for overconfidence.
- *Reverse if.* The test split has >= 3 human recordings and the instructor asks for a 3-class model. Then a new ADR adds the class.

**2c. Corner reflector.** Not a classifier class. CR is the amplitude calibration target for the simulator (E3) and a sanity check for the spectrogram pipeline.
- *Reverse if.* Same condition as 2b (>= 3 test recordings and an instructor request).

Pigeon, raven and heron have very few samples; they are merged into bird. If a raw label has no test recording, the report says so.

## 3. Split
**Decision.** As in ROADMAP 5.6:
- `recording_id` is the row index 0-129.
- The split is recording-level and class-balanced on drone and bird, frozen before any model selection, with an overlap assertion.
- Human and CR recordings stay outside train, validation and test.
- Edge-flagged segments (column 6) are excluded from training.
- The paper split (column 5) is used only for comparison with the paper, after its recording overlap is tested.
- Controls are leave-one-drone-type-out and label shuffle at chance.

**Rationale.** Segments of one recording are strongly correlated, so a sample-level split leaks.
**Reverse if.** Nothing reverses recording-level splitting. Class balance is relaxed only if a class has too few recordings, and the report says so.

- **Amendment (2026-12-02, owner decision): `kth_split_v1` is NOT re-frozen as `kth_split_v2`.** The question arose because T-6-12's development read recording **3**, a test recording, before the split manifest existed (T-6-12 and T-6-11 ran in parallel; the dispatch order was the lead's error, not the agent's). Only aggregate statistics were read and **no parameter was fitted on it**; its row in `experiments/E-tdoppler-v1/dev_summary.json` is quarantined with `use_as_evidence: false` rather than deleted.
  **Correction (qa-reviewer T-6-12, F-12-02): that quarantine is a hand-edited JSON, not a property of the code.** `experiments/E-tdoppler-v1/run.py:31` still lists recording 3 in `DEV_RECORDINGS`, never consults `airews.eval.kth_split`, writes none of the quarantine fields, and overwrites the file unconditionally. So the one command SC5 promises regenerates this evidence would re-read a test recording **and erase the record of the first read**. The decision below does not depend on the quarantine being durable - it depends on T-6-14's dual report - but **`run.py` must be made to read its dev set from `load_kth_split` and to preserve the quarantine fields before that experiment is ever re-run.** Until then the file is the only copy of the audit record.
  **Decision and rationale.** The split stays as frozen, because (a) T-6-14 is required to report the test metric **twice** - over all 14 test recordings and over the 13 excluding recording 3 - so a reader can see the exposure's effect instead of trusting an assertion, and (b) a `_v2` would shrink a test set that already holds only 14 recordings and 395 bird segments from 8 passes, trading a measurable, bounded contamination for a larger and unmeasurable sampling uncertainty. Dual reporting is the stronger evidence of the two.
  **Reverse if.** The dual report shows a material gap between the 14-recording and 13-recording metrics, or a future task is found to have fitted a parameter (not just read an aggregate) on a test recording. Either reopens the re-freeze as an owner decision.

## 4. Background method (real-background injection, E11)
**Decision.** The primary method fits noise statistics per recording from data that is verified target-free. Two checks run first and decide which data qualifies.

1. **Edge segment provenance.** Column 6 marks 67 segments as "noise-filled". `data-curator` determines whether that fill was measured or generated by the dataset authors. The evidence is the paper text, the record page and the fill statistics. Generated fill is never called real background; it may only be used as a labelled synthetic noise reference.
2. **Outer-range-cell leakage test.** On high-SNR segments, correlate the energy of the centre range cell (0-based index 2, matching `contracts/signal.py`) with that of the outer cells (0-based indices 0 and 4). The SNR cut and the leakage threshold are pre-registered before the test runs. Cells that show leakage are not target-free.
   - **Amendment (2026-11-30, qa-reviewer T-0-04 F-07):** this section originally gave 1-based indices ("index 3", "1 and 5"), which disagreed with `contracts/signal.py`'s 0-based indexing (centre index 2, outer 0 and 4) and would have pointed a leakage test at the wrong cells, including the non-existent index 5. Corrected to 0-based to match the contract; no other decision in this ADR changes.

Then, per recording:
- Fit the noise model (complex Gaussian first) on the target-free data that passed both checks.
- Use the clean outer cells only to validate that fit. If the Gaussian model does not match them (pre-registered goodness-of-fit test), switch to empirical resampling of those clean cells.

**Rationale.** KTH has no target-free segments. The injection only helps sim-to-real if the background is real and target-free; leakage would inject target energy into the "noise".
**Reverse if.**
- The leakage test fails for all outer cells and no measured edge data exists. Then no real background is available. Injection uses fitted noise only, labelled synthetic, and the sim-to-real claim is narrowed (kill criterion "very large sim-to-real gap").
- The Gaussian model matches the clean cells. Then empirical resampling is not needed.

## Owners
| Item | Owner |
|---|---|
| Recording counts per raw label, `mixed_species` flag, edge provenance | data-curator |
| Split generator and overlap assertion, OOD set custody, leakage and fit tests pre-registration | eval-bench |
| Noise fit and injection code | signal-processing (dsp) / microdoppler-sim |
| Review | qa-reviewer |
