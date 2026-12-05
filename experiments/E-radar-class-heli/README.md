# E-radar-class-heli

**Run 3 of `experiments/E-radar-class-v1`, not a new experiment.** Same script, same seed, same
split rule, same `+0.03` decision bar; the generator now has a fourth class (ADR-011).

```bash
python experiments/E-radar-class-v1/run.py \
    --exp-id E-radar-class-heli \
    --set-id P2-radar-centre-v1 --volume-center 0 0 \
    --out experiments/E-radar-class-heli/final.json
```

- Pre-registration for the generator change and both re-runs:
  `../E1-radar-heli/PREREGISTRATION.md` (written before either run).
- The original pre-registration, which this run follows literally:
  `../E-radar-class-v1/PREREGISTRATION.md`.
- Previous runs, kept unchanged: `../E-radar-class-v1/final.json` (3 classes, default set),
  `../E-radar-class-v1-demoset/final.json` (3 classes, demo geometry).
- What the demo loads from this run: `configs/radar/demo_class_model.json`.
