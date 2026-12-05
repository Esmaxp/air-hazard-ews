# E1-radar-heli-fine

**The same measurement as `../E1-radar-heli/`, on the fine threshold grid** — the one the
incumbent operating point had been frozen from. It exists because the first four-class re-run
used `E1Config.p_raise_grid`'s coarse default, through a flag that already existed and that the
lead did not pass; that cost the demo 2.1 s of median lead for no physical reason.

```bash
python -m airews.eval.e1 --scan-hz 5 --exp-id E1-radar-heli-fine \
    --set-id P2-radar-centre-v1 --volume-center 0 0 \
    --p-raise-grid 0.021,0.023,0.025,0.027,0.029 \
    --out experiments/E1-radar-heli-fine/final.json

python experiments/E1-radar-5hz/freeze_operating_point.py \
    --final experiments/E1-radar-heli-fine/final.json
```

**What it settled.** The prediction was fixed in `../E1-radar-heli/PREREGISTRATION.md`'s
amendment before the run: `p_raise` 0.025, 0.00 false alerts/h, recall ≈ 0.714, median lead
≈ 10.7 s. All four held, and the amendment's falsification threshold — more than 0.03 recall or
1.0 s of lead against the three-class run at the same threshold — was missed by **0.000 and
0.0 s at every one of the five thresholds**. So "a fourth entity class changed the alarm by
nothing measurable" is a tested claim rather than two grids agreeing.

**This is the run the demo's alarm now comes from**: `configs/radar/demo_operating_point.json`,
`p_raise` 0.025, 0.00 false alerts/h over 2.283 benign hours, H1 recall 0.714 [0.603, 0.825],
median lead 10.7 s, recall at lead ≥ 20 s 0.016 — so **SC2's rate leg is met and its lead leg is
not**, unchanged by any of today's work.

- Results and the prediction scored: `../E1-radar-heli/RESULTS.md` §7.
- The decision that made both re-runs necessary:
  `docs/decisions/ADR-011-helicopter-entity-class.md`.
- The classifier half of the same change: `../E-radar-class-heli/`, repaired in
  `../E-radar-class-v2/`.
