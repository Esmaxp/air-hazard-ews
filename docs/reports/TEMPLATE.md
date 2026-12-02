# Gate report: <GATE_ID> (<date>)

Written by `eval-bench` + `qa-reviewer` (ROADMAP 11.3). One page. Every
number below must trace to an experiment ID and a config hash (SC5); no
number is rounded, omitted or averaged away because it is unfavourable
(Definition of Done).

## Scope

- Gate: <G0 | G1 | G1K | G2 | G3 | G-D | G-V | G4 | G5 | G6>
- Experiments covered: <E1, E7, ...>
- Frozen config(s): <path(s) to config, config hash(es)>
- Git commit: <sha>

## Pass conditions (ROADMAP 11.2) vs evidence

| Pass condition (verbatim from ROADMAP 11.2) | Status | Evidence (experiment ID, test name, figure/table path) |
|---|---|---|
| <condition 1> | pass / fail / partial | <exp ID + path> |
| <condition 2> | pass / fail / partial | <exp ID + path> |

## Headline numbers

| Metric | Value | CI | Experiment ID | Config hash | Seed(s) |
|---|---|---|---|---|---|
| <e.g. SC7 empirical Pfa> | | | | | |
| <e.g. SC2 recall @ lead>=20s> | | | | | |

## Reproducibility check

- `run_experiment(<ID>, <config>, seed=<n>)` rerun on `<date>`: table identical to the one above (yes/no).
- Seeds used: <list, >= 5 for any learned configuration, ROADMAP 10.3>.

## Known gaps / risks

- <bullets; include anything in docs/LESSONS.md relevant to this gate>

## Kill-criteria check (ROADMAP 10.4)

- <any kill criterion evaluated at this gate, and the action taken if triggered>

## Recommendation

- Go / no-go: <...>
- Scope-cut ladder item invoked, if any: <...>

## Sign-off

- eval-bench: <name/date>
- qa-reviewer verdict: approve / approve-with-conditions / block (<name/date>)
- Owner decision: <...>
