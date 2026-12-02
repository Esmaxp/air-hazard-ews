"""The frozen KTH recording-level split (T-6-11, ADR-002 Section 3).

This module is the *only* place the KTH train / validation / test split is
decided, and `load_kth_split` is the only entry point the rest of the project
may use to learn which recordings it is allowed to touch. It does not contain
a split algorithm: the algorithm is `airews.eval.splits.split_kth_recordings`
(recording-level, class-balanced, overlap-raising). What lives here is the
*freezing discipline* around it -- an explicit seed, a committed manifest, and
a reproduction check.

Design (all [A] unless marked, changeable only through a new ADR):

- [V] Split unit is the recording (`recording_id` = row index 0..129 of the
  KTH cell matrix). Never the segment: one recording's segments are ~15 ms
  slices of the same pass of the same target, so a segment-level split leaks
  almost perfectly. ADR-002 Section 3; CLAUDE.md rule 6.
- [A] Only the `drone` and `bird` groups are split. `human_walk` / `human_run`
  (11 recordings) are the frozen OOD set and `CR` (19 recordings) is the
  amplitude calibration target; per ADR-002 Sections 2b/2c neither is a
  classifier class, so both stay outside train, validation and test and are
  listed in the manifest under `excluded_recordings`.
- [A] Stratification is by project class (`drone` / `bird`), which is what
  ADR-002 Section 3 asks for ("class-balanced on drone and bird"). Raw labels
  (D1..D6, the five bird species, the mixed-gull label) are *not* strata;
  their per-split coverage is therefore an outcome, and the manifest records
  which raw label is absent from which split (ADR-002 forbids silence, not
  absence).
- [A] A raw label with exactly **one** recording cannot appear in two splits
  at recording level. Such labels (measured: `pigeon` 1 recording / 32
  segments, `raven` 1 / 19) are assigned deterministically to **train**,
  before the stratified split runs, and are reported as absent from
  validation and test. Train is chosen because it is the only option that
  cannot affect any test number in either direction: a single recording in
  the frozen test set could support no per-species claim anyway (no CI), and
  putting it in train keeps the species visible to the model instead of
  turning it into an undocumented surprise. This case is *not* covered by
  ADR-002 beyond "merge or report"; see `docs/handoffs/T-6-11.md`, flagged
  for the owner.
- [A] Fractions are the project default 0.7 / 0.15 / 0.15. They were fixed
  before the split was run and were not adjusted after seeing which raw
  labels landed where (CLAUDE.md rule 11: nothing here is tuned).
- [A] The seed `SPLIT_SEED` was fixed a priori (the freeze date, 2026-12-02)
  and the split was run **once**. No seed was re-rolled to improve coverage.

The manifest at `MANIFEST_PATH` is frozen: a change means a new `_v2` file
plus a line in a handoff saying why, never an in-place edit. `write_manifest`
enforces that by refusing to overwrite an existing manifest with different
content.

Nothing in this module reads a recording's samples. Segment counts come from
the T-6-10 cache *index* (metadata measured by `data-curator`), never from the
signal, so freezing the split does not touch test data (CLAUDE.md rule 11).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

import airews.data as _airews_data
from airews.data.kth import (
    DATASET_VERSION,
    SOURCE_BYTES,
    SOURCE_FILENAME,
    SOURCE_MD5,
    CacheIndex,
    label_for,
)
from airews.eval.splits import assert_no_overlap, split_kth_recordings

__all__ = [
    "ELIGIBLE_GROUPS",
    "EXCLUDED_GROUP_ROLES",
    "MANIFEST_PATH",
    "MANIFEST_VERSION",
    "SINGLETON_FORCED_SPLIT",
    "SPLIT_FRACTIONS",
    "SPLIT_NAMES",
    "SPLIT_SEED",
    "KthSplitError",
    "KthSplitPlan",
    "SplitName",
    "build_manifest",
    "build_split",
    "load_excluded_recordings",
    "load_kth_split",
    "load_manifest",
    "raw_labels_from_index",
    "recordings_by_raw_label",
    "segment_counts_from_index",
    "verify_manifest_reproduces",
    "write_manifest",
]

SplitName = Literal["train", "val", "test"]

#: Bumped (new file, never an edit) if the split ever has to change.
MANIFEST_VERSION = "kth_split_v1"

#: Fixed a priori as the freeze date; the split was run once with it.
SPLIT_SEED = 20261202

SPLIT_FRACTIONS: dict[str, float] = {"train": 0.7, "val": 0.15, "test": 0.15}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

#: Project classes that are split at all (ADR-002 Section 2).
ELIGIBLE_GROUPS: tuple[str, ...] = ("drone", "bird")

#: Groups kept entirely outside train/val/test, with the ADR-002 reason.
EXCLUDED_GROUP_ROLES: dict[str, str] = {
    "human": "frozen_ood",
    "reflector": "calibration",
}

#: Where a raw label with a single recording goes (see the module docstring).
SINGLETON_FORCED_SPLIT = "train"

#: `src/airews/data/manifests/kth_split_v1.json`. The directory belongs to
#: `data-curator`; the lead granted eval-bench this one file (T-6-11 card) so
#: that all split manifests stay discoverable in one place.
MANIFEST_PATH = (
    Path(_airews_data.__file__).with_name("manifests") / f"{MANIFEST_VERSION}.json"
)


class KthSplitError(RuntimeError):
    """Raised when the frozen split is missing, malformed or contradicted."""


# --------------------------------------------------------------------------- #
# Inputs taken from the T-6-10 loader (metadata only)
# --------------------------------------------------------------------------- #


def raw_labels_from_index(index: CacheIndex) -> dict[int, str]:
    """`{recording_id: raw_label}` for all recordings in the cache index."""
    return {rec.recording_id: rec.raw_label for rec in index.recordings}


def segment_counts_from_index(index: CacheIndex) -> dict[int, tuple[int, int]]:
    """`{recording_id: (n_segments, n_edge_segments)}` from the cache index.

    Metadata only: `data-curator` measured these during `build_cache`; this
    module never opens a recording's samples.
    """
    return {
        rec.recording_id: (rec.n_segments, rec.n_edge_segments)
        for rec in index.recordings
    }


# --------------------------------------------------------------------------- #
# The split itself
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class KthSplitPlan:
    """One run of the frozen split design, before or after serialisation."""

    seed: int
    fractions: dict[str, float]
    splits: dict[str, tuple[int, ...]]
    excluded: dict[str, tuple[int, ...]]
    raw_label_of_recording: dict[int, str]
    group_of_recording: dict[int, str]
    singleton_recordings: dict[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        # The overlap assertion runs on the *final* buckets, including the
        # excluded sets, so a recording can never be both excluded and split.
        assert_no_overlap({**self.splits, **self.excluded})

    def recordings_by_class(self, split: str) -> dict[str, int]:
        return dict(
            sorted(Counter(self.group_of_recording[r] for r in self.splits[split]).items())
        )

    def recordings_by_raw_label(self, split: str) -> dict[str, int]:
        return dict(
            sorted(
                Counter(self.raw_label_of_recording[r] for r in self.splits[split]).items()
            )
        )

    def eligible_raw_labels(self) -> set[str]:
        return {
            self.raw_label_of_recording[r]
            for ids in self.splits.values()
            for r in ids
        }

    def absent_raw_labels(self, split: str) -> list[str]:
        """Raw labels present in some split but not in `split` (ADR-002 S3)."""
        present = set(self.recordings_by_raw_label(split))
        return sorted(self.eligible_raw_labels() - present)

    def absent_classes(self, split: str) -> list[str]:
        present = set(self.recordings_by_class(split))
        return sorted(set(ELIGIBLE_GROUPS) - present)


def build_split(
    raw_label_of_recording: Mapping[int, str],
    *,
    seed: int = SPLIT_SEED,
    fractions: Mapping[str, float] | None = None,
) -> KthSplitPlan:
    """Run the frozen split design on a `{recording_id: raw_label}` table.

    Pure and deterministic in `(raw_label_of_recording, seed, fractions)`:
    the recording ids are sorted before the generator sees them, so neither
    the dict's insertion order nor the cache's file order can change the
    outcome (SC1). `rng` is built here from `seed` and passed down
    explicitly; no global seed is touched (CLAUDE.md rule 5).

    Project classes come from ADR-002's label map via
    `airews.data.kth.label_for`, so an unknown raw label raises there rather
    than being silently grouped.
    """
    fractions = dict(fractions or SPLIT_FRACTIONS)
    groups = {
        rid: label_for(raw).group for rid, raw in sorted(raw_label_of_recording.items())
    }

    eligible = sorted(rid for rid, g in groups.items() if g in ELIGIBLE_GROUPS)
    label_counts = Counter(raw_label_of_recording[rid] for rid in eligible)
    singleton_labels = sorted(lab for lab, n in label_counts.items() if n == 1)
    singletons: dict[str, tuple[int, ...]] = {
        lab: tuple(
            sorted(rid for rid in eligible if raw_label_of_recording[rid] == lab)
        )
        for lab in singleton_labels
    }
    forced = {rid for ids in singletons.values() for rid in ids}

    splittable = [rid for rid in eligible if rid not in forced]
    rng = np.random.default_rng(seed)
    result = split_kth_recordings(
        splittable,
        rng,
        {rid: groups[rid] for rid in splittable},
        fractions=fractions,
    )

    splits: dict[str, tuple[int, ...]] = {}
    for name in fractions:
        ids = [int(r) for r in result.splits[name]]
        if name == SINGLETON_FORCED_SPLIT:
            ids.extend(sorted(forced))
        splits[name] = tuple(sorted(ids))

    excluded: dict[str, tuple[int, ...]] = {}
    for group, role in sorted(EXCLUDED_GROUP_ROLES.items()):
        ids = tuple(sorted(rid for rid, g in groups.items() if g == group))
        if ids:
            excluded[f"{group}_{role}"] = ids

    return KthSplitPlan(
        seed=seed,
        fractions=fractions,
        splits=splits,
        excluded=excluded,
        raw_label_of_recording={
            int(k): v for k, v in sorted(raw_label_of_recording.items())
        },
        group_of_recording=groups,
        singleton_recordings=singletons,
    )


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #

_RULES = [
    "split unit is recording_id (row 0-129); never a segment-level split "
    "(ADR-002 S3, CLAUDE.md rule 6)",
    "stratified by project class (drone|bird) with a largest-remainder "
    "apportionment; no recording appears in two splits (asserted)",
    "human_walk/human_run are the frozen OOD set and CR is the calibration "
    "target; both stay outside train/val/test (ADR-002 S2b, S2c)",
    "edge-flagged segments (column 6) are excluded from training; the split "
    "is unaffected because exclusion is per segment (ADR-002 S3)",
    "raw labels with a single recording go to train and are reported absent "
    "from val/test (T-6-11 decision, not covered by ADR-002)",
    "the paper split (column 5) is never our split; recorded here only for "
    "comparison, with its overlap test result",
    "thresholds and model selection use val only; test recordings are read "
    "by eval-bench after configs are frozen (CLAUDE.md rule 11)",
    "frozen: a change means a new _v2 manifest plus a handoff line, never an "
    "in-place edit",
]


def build_manifest(
    raw_label_of_recording: Mapping[int, str],
    segment_counts: Mapping[int, tuple[int, int]],
    *,
    seed: int = SPLIT_SEED,
    fractions: Mapping[str, float] | None = None,
    paper_split_reference: Mapping[str, Any] | None = None,
    source_extra: Mapping[str, Any] | None = None,
    git_commit: str = "unknown",
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build the manifest dict for a frozen split (JSON-safe, order stable).

    `segment_counts` maps `recording_id -> (n_segments, n_edge_segments)` and
    comes from the cache index, so the manifest's segment counts are traceable
    to T-6-10's measurement rather than recomputed here.
    """
    plan = build_split(raw_label_of_recording, seed=seed, fractions=fractions)

    def _segs(ids: Sequence[int]) -> dict[str, int]:
        total = sum(segment_counts[r][0] for r in ids)
        edge = sum(segment_counts[r][1] for r in ids)
        return {
            "recordings": len(ids),
            "segments": total,
            "edge_segments": edge,
            "segments_excluding_edge": total - edge,
        }

    def _segs_by_class(ids: Sequence[int]) -> dict[str, int]:
        out: dict[str, int] = {}
        for rid in ids:
            cls = plan.group_of_recording[rid]
            out[cls] = out.get(cls, 0) + segment_counts[rid][0]
        return dict(sorted(out.items()))

    counts: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        ids = plan.splits[name]
        counts[name] = {
            **_segs(ids),
            "by_class": plan.recordings_by_class(name),
            "by_raw_label": plan.recordings_by_raw_label(name),
            "segments_by_class": _segs_by_class(ids),
        }

    mixed = sorted(
        rid
        for rid, raw in plan.raw_label_of_recording.items()
        if label_for(raw).mixed_species
    )

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "task": "T-6-11",
        "experiment_ids": ["E4"],
        "created_utc": created_utc
        or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "frozen": True,
        "source": {
            "name": "KTH 77 GHz FMCW air-target radar recordings",
            "doi": "10.5281/zenodo.5511912",
            "version": DATASET_VERSION,
            "licence": "CC BY 4.0 (cite Karlsson, Jansson, Hamalainen, RadarConf 2022)",
            "file_name": SOURCE_FILENAME,
            "size_bytes": SOURCE_BYTES,
            "md5": SOURCE_MD5,
            "card": "docs/data_cards/kth_77ghz.md",
            **dict(source_extra or {}),
        },
        "seed": seed,
        "split_fractions": dict(plan.fractions),
        "split_unit": "recording_id",
        "stratified_by": "project_class (drone|bird), ADR-002 S3",
        "generator": "airews.eval.splits.split_kth_recordings",
        "rules": list(_RULES),
        "eligible_groups": list(ELIGIBLE_GROUPS),
        "singleton_raw_labels_forced_to_split": {
            "split": SINGLETON_FORCED_SPLIT,
            "labels": {lab: list(ids) for lab, ids in plan.singleton_recordings.items()},
            "reason": (
                "one recording cannot be in two splits; train is the only "
                "assignment that cannot move a test number in either "
                "direction. Reported as absent from val/test. Not covered by "
                "ADR-002 S3; flagged for the owner in docs/handoffs/T-6-11.md."
            ),
        },
        "splits": {name: list(plan.splits[name]) for name in SPLIT_NAMES},
        "counts": counts,
        "absent_raw_labels": {
            name: plan.absent_raw_labels(name) for name in SPLIT_NAMES
        },
        "absent_classes": {name: plan.absent_classes(name) for name in SPLIT_NAMES},
        "excluded_recordings": {
            key: {
                "recording_ids": list(ids),
                "raw_labels": dict(
                    sorted(
                        Counter(plan.raw_label_of_recording[r] for r in ids).items()
                    )
                ),
                **_segs(ids),
                "reason": _EXCLUSION_REASONS[key],
            }
            for key, ids in plan.excluded.items()
        },
        "mixed_species_recordings": mixed,
        "raw_label_of_recording": {
            str(rid): raw for rid, raw in plan.raw_label_of_recording.items()
        },
        "group_of_recording": {
            str(rid): grp for rid, grp in plan.group_of_recording.items()
        },
        "segments_of_recording": {
            str(rid): {"segments": segment_counts[rid][0], "edge": segment_counts[rid][1]}
            for rid in plan.raw_label_of_recording
        },
        "derived_splits_note": (
            "leave-one-drone-type-out and the label-shuffle control are "
            "derived from raw_label_of_recording on these same recordings; "
            "they never need a new split. Leave-one-drone-type-out holds out "
            "every recording of one D-type from train and evaluates on that "
            "type, so it is a different partition from `splits` and must be "
            "reported as such."
        ),
        "paper_split_reference": dict(paper_split_reference or {}),
    }
    manifest["config_hash"] = _config_hash(manifest)
    return manifest


_EXCLUSION_REASONS = {
    "human_frozen_ood": (
        "human_walk/human_run are not a classifier class (ADR-002 S2b); they "
        "are the frozen OOD set for calibration and conformal coverage (SC4), "
        "read only by eval-bench and never used to fit temperatures or "
        "thresholds."
    ),
    "reflector_calibration": (
        "CR is the amplitude calibration target for the simulator (E3) and a "
        "spectrogram-pipeline sanity check, not a classifier class "
        "(ADR-002 S2c)."
    ),
}


def _config_hash(manifest: Mapping[str, Any]) -> str:
    """Hash of the fields that define the split, excluding bookkeeping.

    Deliberately independent of `created_utc`, `git_commit` and of the hash
    field itself, so re-freezing the same design on another day produces the
    same hash (SC5).
    """
    from experiments.runner import config_hash  # local: experiments/ is a sibling tree

    keyed = {
        "manifest_version": manifest["manifest_version"],
        "seed": manifest["seed"],
        "split_fractions": manifest["split_fractions"],
        "split_unit": manifest["split_unit"],
        "stratified_by": manifest["stratified_by"],
        "generator": manifest["generator"],
        "splits": manifest["splits"],
        "excluded": {
            k: v["recording_ids"] for k, v in manifest["excluded_recordings"].items()
        },
        "raw_label_of_recording": manifest["raw_label_of_recording"],
        "source_md5": manifest["source"]["md5"],
    }
    return config_hash(keyed)


def write_manifest(
    manifest: Mapping[str, Any], path: str | Path | None = None
) -> Path:
    """Write the manifest, refusing to change a frozen one in place.

    Writing the identical content again is allowed (idempotent re-freeze);
    anything else raises `KthSplitError` and points at the `_v2` rule.
    """
    path = Path(path) if path is not None else MANIFEST_PATH
    text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if _config_hash(existing) != _config_hash(dict(manifest)):
            raise KthSplitError(
                f"{path} already exists with a different split "
                f"(frozen config_hash {existing.get('config_hash')}). A frozen "
                "manifest is never edited in place: write "
                f"{MANIFEST_VERSION.replace('_v1', '_v2')}.json instead and "
                "record why in a handoff note."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Read the frozen manifest and re-check its internal invariants."""
    path = Path(path) if path is not None else MANIFEST_PATH
    if not path.is_file():
        raise KthSplitError(
            f"frozen KTH split manifest not found: {path}. Freeze it once with "
            "`python -m airews.eval.kth_split freeze --experiment-id <ID>` "
            "(T-6-11); never re-split ad hoc."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise KthSplitError(
            f"{path} is manifest_version {manifest.get('manifest_version')!r}, "
            f"this code reads {MANIFEST_VERSION!r}"
        )
    splits = manifest.get("splits", {})
    excluded = {
        k: v["recording_ids"] for k, v in manifest.get("excluded_recordings", {}).items()
    }
    # Raises SplitOverlapError if the committed file ever contradicts rule 6.
    assert_no_overlap({**splits, **excluded})
    return manifest


def load_kth_split(
    split: SplitName, path: str | Path | None = None
) -> tuple[int, ...]:
    """Recording ids of one frozen split. The single entry point for everyone.

    Raises `KthSplitError` for any name that is not "train", "val" or "test" --
    in particular for "ood" or "human", which are not splits but the excluded
    sets (`load_excluded_recordings`).
    """
    if split not in SPLIT_NAMES:
        raise KthSplitError(
            f"unknown split {split!r}; the frozen KTH split has exactly "
            f"{list(SPLIT_NAMES)}. The human OOD set and the CR calibration "
            "set are not splits: see load_excluded_recordings()."
        )
    manifest = load_manifest(path)
    return tuple(int(r) for r in manifest["splits"][split])


def load_excluded_recordings(
    path: str | Path | None = None,
) -> dict[str, tuple[int, ...]]:
    """Recording ids kept outside every split, keyed by their ADR-002 role."""
    manifest = load_manifest(path)
    return {
        key: tuple(int(r) for r in value["recording_ids"])
        for key, value in manifest["excluded_recordings"].items()
    }


def recordings_by_raw_label(
    split: SplitName | None = None, path: str | Path | None = None
) -> dict[str, tuple[int, ...]]:
    """`{raw_label: recording ids}`, optionally restricted to one split.

    Supports the T-6-13 controls (leave-one-drone-type-out, label shuffle)
    without a new split: the raw label of every recording is part of the
    frozen manifest.
    """
    manifest = load_manifest(path)
    labels = {int(k): v for k, v in manifest["raw_label_of_recording"].items()}
    if split is None:
        ids: list[int] = sorted(labels)
    else:
        ids = list(load_kth_split(split, path))
    out: dict[str, list[int]] = {}
    for rid in ids:
        out.setdefault(labels[rid], []).append(rid)
    return {lab: tuple(sorted(v)) for lab, v in sorted(out.items())}


def verify_manifest_reproduces(path: str | Path | None = None) -> dict[str, Any]:
    """Rebuild the split from the manifest's own seed and labels and compare.

    The manifest carries `raw_label_of_recording` for all 130 recordings, so
    this reproduction check needs no data on disk: it runs in CI and proves
    SC1/SC5 for the split. Raises `KthSplitError` on any difference.
    """
    manifest = load_manifest(path)
    labels = {int(k): v for k, v in manifest["raw_label_of_recording"].items()}
    plan = build_split(
        labels, seed=int(manifest["seed"]), fractions=manifest["split_fractions"]
    )
    for name in SPLIT_NAMES:
        recorded = tuple(int(r) for r in manifest["splits"][name])
        if plan.splits[name] != recorded:
            raise KthSplitError(
                f"rebuilding split {name!r} with seed {manifest['seed']} gave "
                f"{plan.splits[name]} but the frozen manifest records {recorded}"
            )
    rebuilt_hash = _config_hash({**manifest, "splits": {
        n: list(plan.splits[n]) for n in SPLIT_NAMES
    }})
    if rebuilt_hash != manifest.get("config_hash"):
        raise KthSplitError(
            f"config_hash mismatch: recomputed {rebuilt_hash}, "
            f"manifest records {manifest.get('config_hash')}"
        )
    return {
        "reproduced": True,
        "seed": int(manifest["seed"]),
        "config_hash": rebuilt_hash,
        "splits": {n: plan.splits[n] for n in SPLIT_NAMES},
    }


# --------------------------------------------------------------------------- #
# CLI: freeze the manifest and write its evidence under experiments/
# --------------------------------------------------------------------------- #


#: Repository root, used only to write machine-independent paths into the
#: evidence files (LESSONS 2026-12-02: a report must cite a path a later
#: reader can open, with machine paths redacted).
REPO_ROOT = Path(__file__).resolve().parents[3]


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _freeze(
    experiment_id: str,
    data_root: str | Path | None,
    manifest_path: Path,
    evidence_dir: Path | None,
) -> dict[str, Any]:
    """Freeze the manifest from the real cache index and write the evidence."""
    from airews.data.kth import (
        cache_dir_for,
        counts_by_group,
        counts_by_raw_label,
        load_index,
        paper_split_spans_recordings,
        resolve_data_root,
    )
    from experiments.registry import EXPERIMENTS
    from experiments.runner import git_commit

    if experiment_id.split("-")[0] not in EXPERIMENTS:
        raise KthSplitError(
            f"experiment {experiment_id!r} does not start with a pre-registered "
            f"experiment id (ROADMAP 10.2); known: {sorted(EXPERIMENTS)}"
        )

    root = resolve_data_root(data_root)
    index = load_index(cache_dir_for(root))
    paper = paper_split_spans_recordings(index)
    manifest = build_manifest(
        raw_labels_from_index(index),
        segment_counts_from_index(index),
        paper_split_reference={
            "column": 5,
            "values": [1, 2, 3],
            "used_as_our_split": False,
            "overlap_test": "airews.data.kth.paper_split_spans_recordings",
            "n_recordings": paper["n_recordings"],
            "n_recordings_spanning_multiple_splits": paper[
                "n_recordings_spanning_multiple_splits"
            ],
            "segments_per_split_value": paper["segments_per_split_value"],
            "verdict": (
                "leaks at recording level: all 130 recordings have segments in "
                "more than one paper split value, so it can only ever be used "
                "to reproduce the paper's own number, never to validate ours "
                "(ADR-002 S3, ROADMAP 5.6 rule 4)."
            ),
        },
        source_extra={
            "cache_version": index.cache_version,
            "source_md5_verified": index.source_md5_verified,
            "n_recordings": len(index.recordings),
            "n_segments": index.n_segments,
        },
        git_commit=git_commit(),
    )
    write_manifest(manifest, manifest_path)
    check = verify_manifest_reproduces(manifest_path)

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        evidence = {
            "experiment_id": experiment_id,
            "task": "T-6-11",
            "seed": manifest["seed"],
            "config_hash": manifest["config_hash"],
            "git_commit": manifest["git_commit"],
            "created_utc": manifest["created_utc"],
            "manifest": _repo_relative(manifest_path),
            "dataset_counts_by_group": counts_by_group(index),
            "dataset_counts_by_raw_label": counts_by_raw_label(index),
            "split_counts": manifest["counts"],
            "absent_raw_labels": manifest["absent_raw_labels"],
            "absent_classes": manifest["absent_classes"],
            "singleton_raw_labels_forced_to_split": manifest[
                "singleton_raw_labels_forced_to_split"
            ],
            "excluded_recordings": {
                k: {kk: vv for kk, vv in v.items() if kk != "reason"}
                for k, v in manifest["excluded_recordings"].items()
            },
            "splits": manifest["splits"],
            "reproduction_check": {
                "reproduced": check["reproduced"],
                "config_hash": check["config_hash"],
            },
            "data_read": (
                "metadata only: cache index.json (recording labels, segment "
                "counts, column-5/6 vectors). No recording's complex samples "
                "were opened, so no test recording's signal has been read."
            ),
        }
        (evidence_dir / "split_freeze.json").write_text(
            json.dumps(evidence, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (evidence_dir / "paper_split_overlap.json").write_text(
            json.dumps(
                {
                    "experiment_id": experiment_id,
                    "task": "T-6-11",
                    "git_commit": manifest["git_commit"],
                    **paper,
                },
                indent=1,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    return manifest


def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("freeze", help="write the frozen manifest + evidence")
    f.add_argument("--experiment-id", required=True)
    f.add_argument("--data-root", default=None)
    f.add_argument("--out", type=Path, default=MANIFEST_PATH)
    f.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="default: experiments/<experiment-id>/",
    )

    s = sub.add_parser("show", help="print the frozen split summary")
    s.add_argument("--manifest", type=Path, default=MANIFEST_PATH)

    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        evidence = args.evidence_dir or (REPO_ROOT / "experiments" / args.experiment_id)
        manifest = _freeze(args.experiment_id, args.data_root, args.out, evidence)
        print(f"frozen: {args.out}")
        print(f"seed {manifest['seed']}  config_hash {manifest['config_hash']}")
        for name in SPLIT_NAMES:
            c = manifest["counts"][name]
            print(
                f"  {name:<5} {c['recordings']:>3} recordings  "
                f"{c['segments']:>6} segments  by_class {c['by_class']}"
            )
            print(f"        absent raw labels: {manifest['absent_raw_labels'][name]}")
        print(f"evidence: {evidence}")
        return 0

    manifest = load_manifest(args.manifest)
    print(json.dumps(manifest["counts"], indent=1))
    print(json.dumps(manifest["absent_raw_labels"], indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
