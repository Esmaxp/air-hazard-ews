# Review: contracts v0.2.0 and truth-firewall test (T-0-04)

| | |
|---|---|
| Reviewer | qa-reviewer |
| Date | 2026-11-30 |
| Subject | contracts/ v0.2.0 (CONTRACTS_VERSION at contracts/_base.py:22), tests/unit/test_truth_firewall.py, tests/unit/test_contracts.py, handoff docs/handoffs/T-0-02b.md |
| Base | commit aa854e4 (no later change to contracts/ or tests/unit/; git status shows only the new tests/planted_bugs/ files) |
| ADRs read | ADR-001, ADR-002, ADR-003, ADR-004 (all status Proposed) |

## Verdict: approve-with-conditions

The contracts match ROADMAP 6.3 field for field, reject unknown fields, are frozen, carry no truth or entity-id fields on RadarFrame / Plot / VideoDetection, keep truth in a separate module (ADR-004), and the 29 existing tests pass. Nothing found contradicts an ADR, and no contract changed without one.

The conditions exist because the drill shows the truth firewall can be bypassed in four ways the scanner does not model (F-01). Truth-carrying subclasses pass every contract check (F-02). Allowed truth readers can leak entity identity through legal id and string fields (F-03). The last two trigger ADR-004 "Reverse if" item 2 ("truth leaks through simulator outputs"). There is no sensor, frames or tracker code yet, so nothing leaks today. The gaps must be closed before the first Step 1 producer (sensor/, frames/, imgproc/) merges.

Every contract fix below is a contract change. It needs an ADR (or an ADR-004 amendment) and a version bump, for example 0.2.1. I do not sign off my own suggested fixes. The fix owner implements them and a fresh qa-reviewer pass verifies them.

## Conditions

| When | Findings |
|---|---|
| Before G0 closes | F-01, F-02, F-07 (firewall scanner gaps, subclass smuggling, ADR-002 indexing). These are cheap and touch the firewall that G0 certifies. |
| Before the first Step 1 producer merges (sensor/, frames/, imgproc/, track/) | F-03, F-04, F-05, F-06, F-08 |
| Before G1K (KTH branch) | F-11 |
| Before G-D (live demo) | F-09, F-10 |
| Any time (low) | F-12, F-13, F-14 |

## Findings

Severity: High = firewall or rule breach possible with legal code; Medium = wrong numbers possible without any error; Low = hygiene.

### F-01 (High) Truth-firewall scanner misses four access patterns
- tests/unit/test_truth_firewall.py:35-52 (_imports_truth) checks import statements and importlib calls whose first argument is a string constant only. It misses:
  - `import contracts` followed by attribute access `contracts.truth.X`. Drill PB10 (cases/track/pb10_truth_via_attribute.py:15). The attribute exists at run time once any simulator has imported the submodule.
  - a computed module name, `importlib.import_module(".".join(parts))`. Drill PB11 (cases/risk/pb11_dynamic_truth_import.py:16).
- tests/unit/test_truth_firewall.py:55-68 (_constructs_overlay) matches the literal call names TruthOverlay / TruthMarker only. It misses:
  - an import alias, `from contracts import TruthOverlay as Overlay; Overlay()`. Drill PB12 (cases/stream/pb12_overlay_alias.py:14).
  - pydantic classmethods, `TruthOverlay.model_construct(...)` (which also skips validation) and `TruthOverlay.model_validate(...)`. Drill PB13 (cases/stream/pb13_overlay_model_construct.py:15-16).
- Required fix (test owner): extend the scanner to resolve aliases and model_* constructors, flag attribute access on `contracts` to `.truth`, and treat a non-constant dynamic import outside the allow list as a violation. Add these four patterns to the scanner's own PLANTED self-test (test_truth_firewall.py:100-107). The drill detector `extended_truth_scan` in tests/planted_bugs/drill_detectors.py shows one way to do it, but it is not an approved fix.

### F-02 (High) Truth-free contracts accept truth-carrying subclasses
- contracts/_base.py:45-53: `extra="forbid"` rejects unknown keyword arguments but does not stop a subclass from declaring new fields. Pydantic v2 (default `revalidate_instances="never"`) accepts a subclass instance wherever the base type is declared: contracts/stream.py:49 (frame), :51 (plots), :57 (video_detections), contracts/radar.py:100 (only ids, safe).
- Evidence:
  - Drill PB07 (cases/frames/pb07_truth_in_radarframe.py:22-23): frames/ returns `AnnotatedRadarFrame(RadarFrame)` with `entity_ids` and `true_positions_enu_m`. Every contract validator passes.
  - tests/planted_bugs/test_planted_bugs.py::test_stream_message_rejects_truth_subclass_frame (strict xfail): StreamMessage accepts that frame.
  - probe_contracts.py "Plot subclass with field gt_cls inside StreamMessage": the truth field is reachable in-process. Only `model_dump()` strips it, so the WebSocket wire is protected by accident, but the in-process sensor-to-tracker hand-off is not.
- tests/unit/test_truth_firewall.py:91-95 (test_no_truth_fields) checks the declared fields of the three base classes only. It never sees subclasses. The name predicate at :27 is also easy to evade: `gt_cls`, `target_class`, `cls` and `obj_id` all pass (probe). Track, StreamMessage, AlertView and SpectrogramPanel are not checked at all.
- This is the ADR-004 "Reverse if" item 2 condition, demonstrated by the drill: truth leaking from frames/ (PB07) and sensor/ (PB14, see F-03) outputs.
- Required fix: block subclassing of RadarFrame, Plot and VideoDetection (for example an `__init_subclass__` that raises, or a `typing.final` plus a test), or enforce exact types at the boundaries (`revalidate_instances="always"` plus a test that a subclass instance is rejected). Add a static check: no ClassDef in src/airews/ derives from a truth-free contract. Widen the field-name test to all contracts that cross a firewall boundary. Record this in an ADR-004 amendment, as the "Reverse if" clause requires.

### F-03 (Medium-High) Legal fields can carry entity identity or truth text
- contracts/radar.py:61 (`Plot.plot_id`, any int >= 0). Drill PB14 (cases/sensor/pb14_entity_in_plot_id.py:26) encodes the entity index as `i * 1_000_000 + scan_id`. sensor/ may legally read truth (ADR-004), so no import or field check can see this. It is the only drill case nothing detects (strict xfail).
- Free strings and dicts that accept truth text (probe_contracts.py):
  - contracts/radar.py:39 (RadarFrame.radar_config_ref)
  - contracts/video.py:44 (VideoDetection.method_id)
  - contracts/stream.py:59 (StreamMessage.source_labels, `dict[str, str]`)
  - contracts/stream.py:33 (SpectrogramPanel.source_label)
- Required fix: in the ADR-004 amendment, state that plot ids are assigned by a scan-local counter independent of entity order. Require a producer property test in sensor/ and frames/: permuting the entity order gives the same plot set, ids included, when sorted by (range, azimuth). Constrain radar_config_ref and method_id to an identifier pattern. Make source_labels keys an enum with fixed values (see F-09).

### F-04 (Medium) Non-finite values pass most contracts (silent NaN)
- probe_contracts.py: 43 of 55 edge inputs accepted. Non-finite values accepted:
  - contracts/radar.py:31-38: RadarFrame t_s, image (NaN and inf), noise_floor, range axis NaN, range_cell_m inf
  - contracts/radar.py:63, :65, :69, :68: Plot t_s NaN, range_m inf, snr_db NaN, range_rate_mps NaN
  - contracts/radar.py:92: Track.t_s NaN
  - contracts/risk.py:24-28: ForecastResult t0_s, horizons_s NaN (the check at :39 is False for NaN), samples NaN
  - contracts/risk.py:74: tte_quantiles_s NaN
  - contracts/risk.py:102: Alert.t_issue_s NaN, which also silently disables the ordering check at :108
  - contracts/signal.py:30, :53: RawSegment.data and SpectrogramSample.array NaN
  - contracts/stream.py:30, :47: SpectrogramPanel.image and StreamMessage.t_s NaN
  - contracts/scenario.py:22-23: ProtectedVolume z NaN (the ordering check at :32 is False for NaN)
  - contracts/scenario.py:51: duration_s inf
  - contracts/truth.py:31-32: EntityTruth states NaN
- This is inconsistent: Track.state_mean (contracts/radar.py:106) and covariances (contracts/_base.py:79) are checked; nothing else is.
- Drill PB06 shows how a NaN that slips through turns into a better-looking metric.
- Required fix: set `allow_inf_nan=False` in ContractModel.model_config (contracts/_base.py:48) and add a finite check for arrays in `_to_readonly_array` or per field. Decide by [A] whether a dB-scale RadarFrame may hold -inf for zero power. Add NaN tests per contract to tests/unit/test_contracts.py; today only test_track_covariance_checks (:222-223) tests NaN.

### F-05 (Medium) The degree-slip guard only catches angles above pi
- contracts/_base.py:10-11 claims "values in degrees usually fall outside these bounds". In a sector near boresight they do not. The KTH-like radar scans 18 deg, so every azimuth there is below 9 deg, and any value below 3.14 deg passes as radians.
- Drill PB04 (cases/imgproc/pb04_deg_rad_slip.py:25-33): 1.0 deg arrives as 1.0 rad (57.3 deg) and passes check_azimuth (contracts/_base.py:56-59).
- The probe also accepts `azimuth_cell_rad=1.0` (1 deg passed as radians) and `range_cell_m=50` against a 1 m axis step: contracts/radar.py:36-37 are never compared with the axes at :34-35.
- Required fix: check range_cell_m and azimuth_cell_rad against np.diff of the axes (when the axis has more than one cell). Give azimuth_cell_rad a sane [A] upper bound (for example 0.1 rad). Correct the docstring claim.

### F-06 (Medium) Angle, sign and time conventions are undefined
- contracts/_base.py:3-11 fixes SI, ENU and the radar at the origin, but not:
  - the azimuth zero direction and rotation sense (north-clockwise, atan2(east, north), or east-counter-clockwise, atan2(north, east));
  - the elevation reference;
  - the sign of `Plot.range_rate_mps` (contracts/radar.py:68), i.e. positive for receding or for approaching;
  - which instant `RadarFrame.t_s` (contracts/radar.py:31) and `Plot.t_s` mean for a mechanically scanning radar (scan start, scan centre, or the dwell time of the cell). At a 10 Hz scan that is up to 0.1 s of bias.
- ROADMAP 6.2 and 6.3 do not fix these either. Drill PB14 uses north-clockwise (atan2(x, y)). A tracker written east-counter-clockwise would mirror every target, and no validator would notice.
- Required fix: state all four as [A] in contracts/_base.py (and the ADR), and add one unit test that converts a known polar plot to ENU.

### F-07 (Medium) ADR-002 and the contract index range cells differently
- docs/decisions/ADR-002-kth-label-map-split-background.md:55 says the "centre range cell (index 3)" and "outer cells (1 and 5)", which is 1-based. contracts/signal.py:8-9 says "the centre range cell is index 2 (0-based)", and the validator at contracts/signal.py:84 accepts 0..4.
- An E11 leakage test coded from the ADR text would read cells 3, 1 and 5. Cell 5 does not exist, and cell 3 is off-centre.
- Required fix: amend ADR-002 Section 4 to 0-based indices (centre 2, outer 0 and 4), or label it explicitly as 1-based (the MATLAB convention of the source file).

### F-08 (Medium) Risk contracts are less strict than ForecastResult
- contracts/risk.py:71: HazardAssessment.horizons_s is not checked to be positive and strictly increasing. The monotonic p_event check at :84-85 silently assumes that ordering; the probe accepts horizons (30, 10).
- contracts/risk.py:73-74, :86-91: tte quantile levels are not required to be increasing, and the quantile values are not required to be non-decreasing in level. The probe accepts levels (0.1, 0.9) with values (50, 5).
- contracts/risk.py:92-93: an H2 pair may be the same track twice, (1, 1). H1, H3 and H4 accept two track ids (:68).
- contracts/risk.py:59-60: ForecastResult.mixture_covs are shape-checked only. A negative-definite covariance passes (probe), while Track.state_cov is PSD-checked (contracts/radar.py:108).
- Required fix: mirror the ForecastResult horizon check, require sorted levels and monotone quantiles, require distinct ids for H2 and exactly one id for H1, and apply check_covariance per mixture component.

### F-09 (Medium) UI source labels are not enforced (checklist item 10)
- contracts/stream.py:33: SpectrogramPanel.source_label is free text. The probe accepts source="real_kth" with the label "spectrogram: synthetic".
- contracts/stream.py:59: source_labels defaults to empty. contracts/stream.py:61-68 do not require "trajectory from video, radar simulated" when mode="video" carries a radar frame (probe accepts it).
- ADR-001 Section 3 and ADR-003 make these labels mandatory.
- Required fix: derive the labels from source and mode (computed field or validator with the exact ADR-001 strings), and use an enum for source_labels keys.

### F-10 (Medium) Rule 11 cannot be audited on the stream
- contracts/stream.py:28-33: SpectrogramPanel carries no recording_id, no split tag and no frozen-split hash. Nothing in a recorded stream (or the MP4 backup) can show that the demo KTH sample came from a test recording after the freeze.
- Drill PB09 is detectable only by calling the picker with a known split. Adding `recording_id` is currently rejected (probe).
- Required fix (before G-D): add recording_id and split-manifest id to SpectrogramPanel. Require split == "test" when source == "real_kth". Add a G-D check that replays a stream and verifies every panel against the frozen split file from eval-bench.

### F-11 (Medium, KTH) Label and STFT consistency are not checked
- contracts/signal.py:34: raw_label is free text; "foo" is accepted. contracts/signal.py:55-57 do not cross-check project_class against the ADR-002 Section 2 map. The probe accepts raw "D1" with project_class "bird", and mixed_species=True on a drone.
- contracts/signal.py:60-63: stft_nperseg may exceed the azimuth window (54, 204), which is 150 samples long. The probe accepts 300.
- contracts/signal.py:38: paper_split exposes column 5. Rule 6 bars its use until the overlap test exists. Keeping the field is acceptable, but the eval-bench split generator (T-0-03) must be checked not to read it. I will check this in the T-0-03 review.
- Required fix: a Literal of the KTH raw labels (data-curator confirms the exact strings in T-0-01), a validator applying the ADR-002 map, mixed_species only with bird, and nperseg no larger than the window length.

### F-12 (Low) Read-only arrays can be made writable again
- contracts/_base.py:34-39: the copy owns its data, so `frame.image.setflags(write=True)` succeeds and the frozen object can then be mutated (probe). This contradicts the [A] at contracts/_base.py:8-9.
- Fix: keep a read-only base and hand out a read-only view; numpy then refuses write=True.

### F-13 (Low) Scenario hygiene
- contracts/scenario.py:53: duplicate volume_id values are accepted (probe). contracts/truth.py:65 then builds a set, so an event can refer to an ambiguous volume.
- contracts/scenario.py:51: duration_s=inf is accepted.
- No contract carries a config hash or git commit (SC5). This is acceptable only if eval-bench logs them per run. Confirm in the T-0-03 review.

### F-14 (Low) VideoDetection plausibility
- contracts/video.py:42: area_px may exceed the bounding-box area (probe accepts 1e6 inside a 2 x 2 box).
- contracts/video.py:44: method_id is free text (see F-03).

## Checklist (docs/knowledge/qa-reviewer.md)

| # | Item | Result |
|---|---|---|
| 1 | Truth firewall | Concerns: F-01, F-02, F-03. Good: truth lives in a separate module that is not re-exported (contracts/__init__.py:5-7); unknown fields are rejected; TruthOverlay is not allowed in video mode (contracts/stream.py:67-68); scan_tree is clean on src/airews/. |
| 2 | Split leakage | No split code on the base branch (T-0-03 is in progress elsewhere and not reviewed here). Contracts carry what splits need: recording_id bounded 0..129 (contracts/signal.py:36, :67) and scenario_id. The drill oracles for PB02 and PB03 are ready for the T-0-03 review. Note on paper_split in F-11. |
| 3 | Units and frames | Concerns: F-05, F-06, F-07. Good: SI suffixes on every field; the pixel contracts are clearly separate (contracts/video.py:3-6). |
| 4 | Determinism | No stochastic code yet. ScenarioSpec.seed exists (contracts/scenario.py:49). unseeded_rng_scan is clean on src/airews/; the PB15 detector is ready. |
| 5 | Baseline before advanced | Not applicable (no models). |
| 6 | Claims trace to evidence | T-0-02b claims "29 passed" (re-run: 29 passed on aa854e4) and "6 planted patterns caught" (verified: PLANTED at test_truth_firewall.py:100-107, test passes). Claims verified. |
| 7 | Contracts and ADRs | v0.2.0 with ADR-004; ADR-001..004 are Proposed and need owner approval at G0. No contract change after aa854e4. Every fix here needs an ADR and a version bump. |
| 8 | Tests exercise the code | Mostly. tests/unit/test_contracts.py covers the main validators. Missing: NaN cases (F-04), negative tests for SpectrogramPanel, AlertView, TruthOverlay, ScenarioSpec, VideoFrame time fields, and HazardAssessment horizons. |
| 9 | No Ultralytics | Pass. banned_dependency_scan finds nothing in pyproject.toml or uv.lock; banned_import_scan finds nothing in src/airews/. |
| 10 | UI source labels | Not enforced: F-09. |
| 11 | Test-data discipline | Not auditable on the stream: F-10. |
| 12 | Physics sanity | Not applicable to contracts. KTH constants (5 x 256 complex, 130 recordings; contracts/signal.py:24-26) match CLAUDE.md [V]. |

## Planted-bug drill result

Fixtures: tests/planted_bugs/cases/ (15 cases). Detectors: tests/planted_bugs/drill_detectors.py. Matrix from run_drill.py:

| Set | scan_tree alone (existing, unchanged) | existing checks (scan_tree plus FORBIDDEN_FIELD_PARTS predicate) | qa-reviewer drill |
|---|---|---|---|
| required 9 (task card) | 1/9 = 11.1% (PB01) | 2/9 = 22.2% (PB01, PB07) | 9/9 = 100.0% |
| all 15 | 1/15 = 6.7% | 2/15 = 13.3% | 14/15 = 93.3% (PB14 missed) |

PB07 counts under "existing checks" only because the drill applies the existing predicate to the subclass. In CI, test_no_truth_fields would not see PB07 (F-02).

### Acceptance criterion: deviation reported, not hidden

**Acceptance restated by owner 2026-11-30:** the criterion is the ROADMAP exam (12.5 item 3, 13 A6), "qa-reviewer finds >= 80% of planted bugs"; the task-card wording "existing scanner alone >= 80%" is withdrawn (recorded by the lead in CLAUDE.md and docs/LESSONS.md). Under the restated criterion T-0-04 acceptance is **met** (drill 9/9 required). The text below is kept as the original record.

The task card asks that "the existing truth-firewall scanner ... catches >= 80%" of the planted fixtures. It does not: 1/9 (11.1%). This is by design, not a defect of the drill. The scanner is an import and overlay scanner. Seven of the nine required categories are behavioural (sample-level split, segment-level split, degree slip, off-by-one lead time, silent NaN, demo sample from train) or licence-related (Ultralytics), and no import scan can see them. ROADMAP 12.5 item 3 and 13 A6 define the exam as "qa-reviewer must find >= 80%". The drill, which loads the scanner unchanged and adds detectors, meets that with 9/9. I did not weaken or change the scanner. The lead should decide whether to (a) restate the criterion as the ROADMAP exam, or (b) have the scanner's owner absorb the F-01 static patterns (which would raise scan_tree to 1/9 on the required set and 5/15 overall, still below 80% for the same reason).

## Commands run (worktree .claude/worktrees/agent-a3cbb951249a6a434, base aa854e4)

```
uv run python -m pytest -q                              # before: 29 passed
uv run python -m ruff check .                           # before: All checks passed
uv run python tests/planted_bugs/probe_contracts.py     # 43/55 edge inputs accepted, setflags bypass accepted
uv run python tests/planted_bugs/run_drill.py           # matrix above, exit 0
uv run python -m pytest tests/planted_bugs -q -rxX      # 23 passed, 3 xfailed (strict)
uv run python -m pytest tests/planted_bugs -q --runxfail  # the 3 xfails fail for the stated reasons (DID NOT RAISE x2, PB14 undetected)
uv run python -m pytest -q                              # after: 52 passed, 3 xfailed
uv run python -m ruff check .                           # after: All checks passed
git status --short                                      # only tests/planted_bugs/, docs/reviews/, docs/handoffs/ added
```

## Not reviewed
- T-0-01 (data-curator) and T-0-03 (eval-bench) work in other worktrees.
- ADR content beyond its consistency with the contracts.
