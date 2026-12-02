"""Pre-registered experiments E1-E13 (ROADMAP 10.2). Register before running.

`status` stays "registered" until an eval-bench task wires a real experiment
body into `experiments.runner.EXPERIMENT_FUNCS`, once the upstream module(s)
it exercises exist (scenario-sim, radar-sensor-sim, tracker, classifier-ml,
forecaster, risk-engine, ...). No experiment here has run yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Status = Literal["registered", "implemented", "run"]


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    question: str
    owner_modules: tuple[str, ...]
    status: Status = "registered"


_SPECS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        "E1",
        "Does CFAR on radar frames meet nominal Pfa (SC7)? Do the frame-level "
        "chain and the plot-level shortcut agree on Pd and false-plot rate? "
        "What does morphology change?",
        ("radar-sensor-sim", "signal-processing", "eval-bench"),
    ),
    ExperimentSpec(
        "E2",
        "GNN vs IMM vs JPDA vs PHD trackers across clutter densities",
        ("tracker", "eval-bench"),
    ),
    ExperimentSpec(
        "E3",
        "Does the micro-Doppler simulator reproduce real KTH statistics?",
        ("microdoppler-sim", "eval-bench"),
    ),
    ExperimentSpec(
        "E4",
        "Real-trained vs synthetic-only vs mixed classifier on real KTH test "
        "recordings (handcrafted and CNN; SNR sweep; leave-one-drone-type-out) (SC3)",
        ("classifier-ml", "eval-bench"),
    ),
    ExperimentSpec(
        "E5",
        "CV, IMM, GRU, attention forecasters across horizons, including OOD maneuvers",
        ("forecaster", "eval-bench"),
    ),
    ExperimentSpec(
        "E6",
        "Conformal coverage on in-distribution and OOD scenarios (SC4)",
        ("forecaster", "eval-bench"),
    ),
    ExperimentSpec(
        "E7",
        "Lead time versus false-alert rate for each forecaster and risk configuration (SC2)",
        ("forecaster", "risk-engine", "eval-bench"),
    ),
    ExperimentSpec(
        "E8",
        "Class-aware versus class-agnostic risk: bird nuisance alerts removed vs recall cost",
        ("risk-engine", "eval-bench"),
    ),
    ExperimentSpec(
        "E9",
        "Robustness sweeps: SNR, clutter, dropout, scan period",
        ("eval-bench",),
    ),
    ExperimentSpec(
        "E10",
        "Semi-real: OpenSky tracks through the sensor simulator",
        ("eval-bench",),
    ),
    ExperimentSpec(
        "E11",
        "Ablation of domain randomization and real-background injection",
        ("eval-bench",),
    ),
    ExperimentSpec(
        "E12",
        "Cross-family generalisation (circularity guard, ROADMAP 8.9)",
        ("eval-bench",),
    ),
    ExperimentSpec(
        "E13",
        "Video front end: detection and tracking accuracy on hand-labelled "
        "videos, per condition (camera motion, clouds, target size) (SC8)",
        ("signal-processing", "demo-web", "eval-bench"),
    ),
)

EXPERIMENTS: dict[str, ExperimentSpec] = {spec.experiment_id: spec for spec in _SPECS}
