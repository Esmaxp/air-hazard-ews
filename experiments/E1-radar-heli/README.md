# E1-radar-heli

The E1 chain measurement re-run on the **four-class** generator (ADR-011, owner decision
2026-12-05). Same command as the run that produced the previous frozen operating point, with
only the generator different:

```bash
python -m airews.eval.e1 --scan-hz 5 --exp-id E1-radar-heli \
    --set-id P2-radar-centre-v1 --volume-center 0 0 \
    --out experiments/E1-radar-heli/final.json
```

Frozen into `configs/radar/demo_operating_point.json` by the **unchanged** selection rule:

```bash
python experiments/E1-radar-5hz/freeze_operating_point.py \
    --final experiments/E1-radar-heli/final.json
```

That freezer now also writes `generator_physics_hash`, which the live source **requires**: the
scenario-set hash covers the config dataclass and not the kinematics table, so without it a
false-alert rate measured on helicopter-free traffic would keep being printed beside an alarm
raised over traffic with helicopters.

- Pre-registration, written before this run: `PREREGISTRATION.md` in this folder.
- The decision and its stated cost: `docs/decisions/ADR-011-helicopter-entity-class.md`.
- Previous run, kept unchanged for comparison: `../E1-radar-5hz-fine/` (three classes).
- The classifier re-run on the same generator: `../E-radar-class-heli/`.
