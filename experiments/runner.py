"""Reproducible experiment runner stub (ROADMAP 10.3; eval-bench exam, A5).

Every figure and table must come from a script that takes an experiment ID
and logs seed, config hash and git commit (CLAUDE.md rule 5, ROADMAP 10.3).
This module provides that plumbing. Real experiment bodies are added per
task, once their upstream module exists, by registering a function in
`EXPERIMENT_FUNCS`; until then `run_experiment` falls back to a stub body
that proves the reproducibility contract and must not be read as a result
(Definition of Done: no invented results).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.registry import EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ExperimentRun:
    experiment_id: str
    seed: int
    config_hash: str
    git_commit: str
    table: dict[str, Any]


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable hash of a config mapping (order-independent).

    `config` values should be the usual JSON-safe types (str, int, float,
    bool, None, nested dict/list); anything else is stringified so the hash
    never raises, but then only compares equal to an identical repr.
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Current git commit hash, or "unknown" if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _stub_body(config: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Placeholder experiment body: proves the plumbing, not a finding.

    Replace this per experiment, in `EXPERIMENT_FUNCS`, once the modules it
    exercises exist. Do not report this table in a gate report.
    """
    check_value = float(rng.standard_normal())
    return {
        "stub": True,
        "note": "placeholder: no simulator/tracker wired yet, not a result",
        "config_echo": dict(config),
        "check_value": check_value,
    }


#: Real experiment bodies, keyed by experiment ID, added once their upstream
#: module exists. Falls back to `_stub_body` for any experiment not yet here.
EXPERIMENT_FUNCS: dict[str, Callable[[Mapping[str, Any], np.random.Generator], dict[str, Any]]] = {}


def run_experiment(experiment_id: str, config: Mapping[str, Any], seed: int) -> ExperimentRun:
    """Run a pre-registered experiment and return a reproducible results table.

    Raises if `experiment_id` was not pre-registered (ROADMAP 10.2:
    experiments are pre-registered before running). `rng` is derived fresh
    from `seed` every call (CLAUDE.md rule 5: no global seeds), so the same
    `(experiment_id, config, seed)` always reproduces the same table.
    """
    if experiment_id not in EXPERIMENTS:
        raise ValueError(f"experiment {experiment_id!r} is not pre-registered (ROADMAP 10.2)")
    body = EXPERIMENT_FUNCS.get(experiment_id, _stub_body)
    rng = np.random.default_rng(seed)
    table = body(config, rng)
    return ExperimentRun(
        experiment_id=experiment_id,
        seed=seed,
        config_hash=config_hash(config),
        git_commit=git_commit(),
        table=table,
    )
