# E-radar-class-v1-demoset

**Run 2 of `experiments/E-radar-class-v1`, not a new experiment.** Same script, same seed, same
split rule, same decision bar — the only change is the scenario set:

```bash
python experiments/E-radar-class-v1/run.py \
    --exp-id E-radar-class-v1-demoset \
    --set-id P2-radar-centre-v1 --volume-center 0 0 \
    --out experiments/E-radar-class-v1-demoset/final.json
```

**Why it exists:** run 1 measured the default set (`P1-v1`, protected volume 150 m north) and the
demo runs `P2-radar-centre-v1` with the volume on the radar. The live source refused the model
frozen from run 1, correctly — the generator places intruders to enter the volume and everything
else to clear it, so moving the volume changes the trajectories, and `range_mean_m` is one of the
13 features. The pre-registration was amended **before** this run; the amendment is at the bottom
of `../E-radar-class-v1/PREREGISTRATION.md`.

- Pre-registration: `../E-radar-class-v1/PREREGISTRATION.md` (+ its 2026-12-05 amendment)
- Results and reading: `../E-radar-class-v1/RESULTS.md` §1b and §1c
- What the demo loads from this run: `configs/radar/demo_class_model.json`
- Run 1's results, kept unchanged for comparison: `../E-radar-class-v1/final.json`
