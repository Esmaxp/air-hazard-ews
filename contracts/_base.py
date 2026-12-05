"""Shared base model, array type and enums for all contracts.

Conventions (CLAUDE.md rule 4): SI units, local ENU with the radar at the origin,
metres, radians, seconds. Video contracts work in pixels.

Assumptions:
- [A] State vectors are ordered [x, y, z, vx, vy, vz] in ENU (m, m/s).
- [A] Arrays are copied on validation and made read-only, so a frozen contract
  object cannot be changed through its arrays.
- [A] Angle bounds: azimuth in [-pi, pi], elevation in [-pi/2, pi/2]. Values in
  degrees usually fall outside these bounds and are rejected.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, PlainValidator

CONTRACTS_VERSION = "0.4.0"

STATE_DIM = 6

HazardType = Literal["H1", "H2", "H3", "H4"]
AlertLevel = Literal["advisory", "caution", "warning"]
# Classifier classes (ADR-002). Humans and corner reflector are not classes.
# This is the KTH micro-Doppler classifier's class set; it is never applied to video (ADR-003).
ProjectClass = Literal["drone", "bird"]
# Entity classes in synthetic scenarios.
#
# `helicopter` was added in 0.4.0 (ADR-011, owner decision 2026-12-05) so the radar tab can
# report the four classes the owner asked for. It is a separate class from `manned_aircraft`,
# which now means a fixed-wing aircraft. Two consequences are stated where they bite rather
# than here: the radar chain has no rotor micro-Doppler, so the two are told apart only by
# speed and RCS and the separation is weak by construction (ADR-011); and
# `scenario.video_adapter.VISUAL_TO_ENTITY_CLASS` no longer has to collapse the visual
# `helicopter` class onto `manned_aircraft`, which was a recorded information loss.
EntityClass = Literal["drone", "bird", "manned_aircraft", "helicopter"]
# Visual (RGB) classes for the video front end's own classifier (ADR-005). This is a
# different classifier and a different class set from ProjectClass: it never sees
# micro-Doppler data, and ProjectClass's classifier never sees video (ADR-003 Section 4
# is unchanged by this). "none" is the background/rejection class (e.g. clouds) used
# only internally by the classifier to drop a detection; it is deliberately not part of
# this Literal, since a VideoDetection that survives the classifier always has a real
# class (see VisualClass usage in contracts/video.py).
VisualClass = Literal["airplane", "helicopter", "drone", "bird"]


def _to_readonly_array(value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError("expected numpy.ndarray")
    arr = np.array(value, copy=True)
    arr.setflags(write=False)
    return arr


Array = Annotated[np.ndarray, PlainValidator(_to_readonly_array)]


class ContractModel(BaseModel):
    """Base for every contract: unknown fields are rejected, objects are immutable."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
        validate_default=True,
    )


def check_azimuth(value: float) -> float:
    if not -math.pi <= value <= math.pi:
        raise ValueError(f"azimuth {value} rad outside [-pi, pi]; degrees passed?")
    return value


def check_elevation(value: float) -> float:
    if not -math.pi / 2 <= value <= math.pi / 2:
        raise ValueError(f"elevation {value} rad outside [-pi/2, pi/2]; degrees passed?")
    return value


def check_probabilities(probs: dict[str, float], name: str) -> dict[str, float]:
    if any(p < 0.0 or p > 1.0 for p in probs.values()):
        raise ValueError(f"{name}: probabilities must lie in [0, 1]")
    if probs and not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"{name}: probabilities must sum to 1")
    return probs


def check_covariance(cov: np.ndarray, dim: int, name: str) -> None:
    if cov.shape != (dim, dim):
        raise ValueError(f"{name}: shape {cov.shape}, expected ({dim}, {dim})")
    if not np.all(np.isfinite(cov)):
        raise ValueError(f"{name}: non-finite values")
    if not np.allclose(cov, cov.T, atol=1e-9):
        raise ValueError(f"{name}: not symmetric")
    if np.min(np.linalg.eigvalsh(cov)) < -1e-9:
        raise ValueError(f"{name}: not positive semi-definite")
