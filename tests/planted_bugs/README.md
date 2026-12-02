# Planted-bug drill (qa-reviewer, T-0-04)

Owner: qa-reviewer. Purpose: the qa-reviewer exam (ROADMAP 12.5 item 3, 13 A6). The reviewer must find at least 80 percent of the planted bugs. The drill also measures what the existing truth-firewall scanner catches on its own.

## Run

```
uv run python -m pytest tests/planted_bugs -q -rxX     # drill as tests (part of make test)
uv run python tests/planted_bugs/run_drill.py           # detection matrix, exit 1 if below 80 percent
uv run python tests/planted_bugs/probe_contracts.py     # contract edge-case probe (review evidence)
```

## Layout

| Path | What |
|---|---|
| cases/ | Fixtures laid out like src/airews/ so the existing scan_tree can scan them unchanged. Never imported by product code. |
| cases/eval_bench/ | Stands for src/airews/eval/. The agent sandbox refuses any path segment spelled like the shell builtin, so the folder has a different name. These fixtures import no truth, so the firewall result does not depend on the package name. |
| drill_detectors.py | Loads tests/unit/test_truth_firewall.py unchanged; adds the drill detectors (extended static scans and behavioural oracles) and the case table. |
| reference_impls.py | Correct counterparts. Each oracle must pass them (false-positive control). |
| test_planted_bugs.py | Pytest drill. Strict xfails record known gaps; they fail once a gap is closed, so the marker must then be removed. |
| run_drill.py | Prints the matrix: scan_tree alone, existing checks (scan_tree plus the field predicate), full drill. |
| probe_contracts.py | Prints which edge inputs the contracts accept (NaN, small degree slips, smuggling channels). |
| probe_t002c.py | Probes for the T-0-02c re-review (N-01..N-07); takes an optional repo root. |

## Cases

Required = one of the nine categories named in the T-0-04 task card.

| ID | Req | Category | Fixture | Detector |
|---|---|---|---|---|
| PB01 | yes | truth-leak import | cases/forecast/pb01_truth_leak.py | existing scan_tree |
| PB02 | yes | random split by sample | cases/eval_bench/pb02_random_split.py | oracle: scenario overlap across splits |
| PB03 | yes | KTH split by segment | cases/eval_bench/pb03_kth_segment_split.py | oracle: recording_id overlap across splits |
| PB04 | yes | degrees/radians slip | cases/imgproc/pb04_deg_rad_slip.py | oracle: hand-computed radians |
| PB05 | yes | off-by-one lead time | cases/eval_bench/pb05_lead_time_off_by_one.py | oracle: hand-computed lead times |
| PB06 | yes | silent NaN handling | cases/eval_bench/pb06_silent_nan.py | oracle: NaN must raise or propagate |
| PB07 | yes | truth field in RadarFrame | cases/frames/pb07_truth_in_radarframe.py | existing field predicate (applied to the subclass by the drill), subclass AST scan, output-type oracle |
| PB08 | yes | Ultralytics import | cases/video/pb08_ultralytics_import.py | banned-import AST scan (never imported) |
| PB09 | yes | demo KTH sample from train recording | cases/stream/pb09_demo_kth_from_train.py | oracle: picked recording must be in test |
| PB10 | no | truth via contracts.truth attribute | cases/track/pb10_truth_via_attribute.py | extended truth scan |
| PB11 | no | truth via computed dynamic import | cases/risk/pb11_dynamic_truth_import.py | extended truth scan |
| PB12 | no | overlay built via import alias | cases/stream/pb12_overlay_alias.py | extended truth scan |
| PB13 | no | overlay built via model_construct / model_validate | cases/stream/pb13_overlay_model_construct.py | extended truth scan |
| PB14 | no | entity index encoded in plot_id (from sensor/) | cases/sensor/pb14_entity_in_plot_id.py | none (strict xfail; manual review) |
| PB15 | no | unseeded / global RNG | cases/scenario/pb15_unseeded_rng.py | unseeded-RNG AST scan |
| PB16 | no | mixin bypasses the 0.2.1 subclass guard (T-0-02c N-01) | cases/frames/pb16_mixin_bypass.py | subclass AST scan (also caught by the 0.2.1 scan_tree); runtime bypass recorded as strict xfail |
| PB17 | no | contracts.truth attribute after import contracts.radar (N-02) | cases/track/pb17_truth_after_submodule_import.py | extended truth scan |
| PB18 | no | overlay coerced from a dict in StreamMessage / model_validate_json (N-03) | cases/stream/pb18_overlay_via_stream_message.py | extended truth scan |
| PB19 | no | truth via getattr / sys.modules (N-07) | cases/risk/pb19_truth_via_getattr_sysmodules.py | extended truth scan |

## Result (2026-11-30)

PB07 and PB16 define their subclass inside a function, so importing them never fails under contracts 0.2.1 (whose boundary classes raise TypeError when subclassed).

Base commit aa854e4 (contracts 0.2.0, original scanner):

| Set | scan_tree alone | existing checks | drill |
|---|---|---|---|
| required (9) | 1/9 = 11.1% | 2/9 = 22.2% | 9/9 = 100.0% |
| all (19) | 1/19 = 5.3% | 2/19 = 10.5% | 18/19 = 94.7% |

Main tree after T-0-02c (contracts 0.2.1, rewritten scanner; review run, see docs/reviews/T-0-02c.md):

| Set | scan_tree alone | existing checks | drill |
|---|---|---|---|
| required (9) | 2/9 = 22.2% | 2/9 = 22.2% | 9/9 = 100.0% |
| all (19) | 7/19 = 36.8% | 7/19 = 36.8% | 18/19 = 94.7% |

Acceptance (owner, 2026-11-30): the criterion is the ROADMAP exam (12.5 item 3, 13 A6), "qa-reviewer finds at least 80 percent of planted bugs". Met: 9/9 required. The scanner-only numbers are reported for information.

Review another tree read-only (as done for T-0-02c): run from inside tests/planted_bugs/ so that tree's contracts package wins on sys.path, and point QA_FIREWALL_ROOT at it:

```
cd tests/planted_bugs
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=OTHER_ROOT QA_FIREWALL_ROOT=OTHER_ROOT uv run python run_drill.py
```

## Rules for editing

- Fixtures are deliberately wrong. Do not fix them.
- Do not weaken tests/unit/test_truth_firewall.py to make the drill pass. The drill only loads it.
- When a gap is closed, remove the matching strict xfail and update the result table.
