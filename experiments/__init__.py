"""Experiment registry and runner (owner: eval-bench, CLAUDE.md ownership table).

Experiments E1-E13 are pre-registered (ROADMAP 10.2) before any of them run;
see `experiments.registry`. `experiments.runner.run_experiment` is the single
entry point every gate-report figure/table must go through, so that it logs
an experiment ID, seed, config hash and git commit (ROADMAP 10.3).
"""
