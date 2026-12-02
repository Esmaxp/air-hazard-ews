"""Split generator for scenario_id (synthetic) and recording_id (KTH) domains.

Only `src/airews/eval/` builds splits (CLAUDE.md rule 3: truth firewall) and
splits are always by `scenario_id` or `recording_id`, never by sample
(CLAUDE.md rule 6, ROADMAP 5.6). This module is the only place that decides
which id goes to which split; it **raises** (never warns) on any id that ends
up in more than one split.

Assumptions:
- [A] "no overlap" is checked by exact id equality. `scenario_id` is any
  hashable id (a `str` in practice, see `contracts.scenario.ScenarioSpec`);
  `recording_id` is an `int` in `[0, KTH_N_RECORDINGS)`
  (`contracts.signal.RawSegment`).
- [A] Class/family balance is enforced per-group with a largest-remainder
  apportionment, so each stratum's split sizes sum exactly to its count;
  this can leave a very small class with zero ids in a split (ROADMAP 5.6
  rule 3: "classes with too few recordings are merged into bird, or the
  report says they are absent from test"). `SplitResult.absent_groups` /
  `coverage` surface that for the caller to merge or report, this module
  does not decide the merge itself.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from contracts.signal import KTH_N_RECORDINGS

#: Canonical split-name order used by convenience wrappers below.
SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test", "ood")


class SplitOverlapError(ValueError):
    """Raised when an id appears in more than one split (never a warning)."""


def assert_no_overlap(splits: Mapping[str, Sequence[Hashable]]) -> None:
    """Raise `SplitOverlapError` if any id is present in more than one split.

    Works for any hashable id domain (`scenario_id`: str, `recording_id`:
    int), so it is reused both internally by the generators below and by
    callers that assemble a split dict by hand (e.g. a frozen experiment
    config) and want the same leakage check.
    """
    seen: dict[Hashable, str] = {}
    for split_name, ids in splits.items():
        for id_ in ids:
            prior = seen.get(id_)
            if prior is not None and prior != split_name:
                raise SplitOverlapError(
                    f"id {id_!r} appears in both splits '{prior}' and '{split_name}'"
                )
            seen[id_] = split_name


def _apportion(n: int, fractions: Sequence[float]) -> list[int]:
    """Largest-remainder apportionment of `n` items across `fractions` (sum to 1).

    Deterministic: ties in the fractional remainder are broken by the order
    of `fractions`, so the same (n, fractions) always apportions the same way.
    """
    raw = [n * f for f in fractions]
    counts = [int(np.floor(r)) for r in raw]
    remainder = n - sum(counts)
    fracs = sorted(
        ((r - np.floor(r), i) for i, r in enumerate(raw)),
        key=lambda t: (-t[0], t[1]),
    )
    for _, i in fracs[:remainder]:
        counts[i] += 1
    return counts


@dataclass(frozen=True)
class SplitResult:
    """A frozen, overlap-checked split of ids into named buckets."""

    splits: dict[str, tuple[Hashable, ...]]
    group_of_id: dict[Hashable, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert_no_overlap(self.splits)

    def __getitem__(self, name: str) -> tuple[Hashable, ...]:
        return self.splits[name]

    def coverage(self) -> dict[str, dict[str, int]]:
        """Per-split count of ids per group label (e.g. class or family)."""
        out: dict[str, dict[str, int]] = {}
        for split_name, ids in self.splits.items():
            counts: dict[str, int] = {}
            for id_ in ids:
                g = self.group_of_id.get(id_, "<ungrouped>")
                counts[g] = counts.get(g, 0) + 1
            out[split_name] = counts
        return out

    def absent_groups(self, split_name: str) -> set[str]:
        """Groups with zero ids in `split_name` but >= 1 id somewhere else.

        Used to implement ROADMAP 5.6 rule 3: report (or merge upstream)
        classes absent from a split, in particular the test split.
        """
        all_groups = set(self.group_of_id.values())
        present = set(self.coverage().get(split_name, {}))
        return all_groups - present


def stratified_split(
    ids: Sequence[Hashable],
    rng: np.random.Generator,
    fractions: Mapping[str, float],
    group_of_id: Mapping[Hashable, str] | None = None,
    held_out_groups: Sequence[str] = (),
    held_out_split: str = "ood",
) -> SplitResult:
    """Split `ids` into named buckets, class/family-balanced if `group_of_id` given.

    - ids whose group is in `held_out_groups` go entirely to `held_out_split`
      (used for OOD motion families / cross-family generalisation, E12).
    - the remaining ids are split per-group using `fractions` (must sum to 1)
      with a largest-remainder apportionment, so counts are exact per group.
    - `rng` must be passed explicitly (CLAUDE.md rule 5: no global seeds).
    - raises `SplitOverlapError` if, by construction or a caller bug, an id
      ends up in two splits.
    """
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate id in input")
    total = sum(fractions.values())
    if not np.isclose(total, 1.0, atol=1e-9):
        raise ValueError(f"fractions must sum to 1.0, got {total}")
    names = list(fractions.keys())

    resolved_groups: dict[Hashable, str]
    if group_of_id is None:
        resolved_groups = {id_: "<all>" for id_ in ids}
    else:
        resolved_groups = dict(group_of_id)
        missing = [id_ for id_ in ids if id_ not in resolved_groups]
        if missing:
            raise ValueError(f"group_of_id missing entries for ids: {missing[:5]}")

    buckets: dict[str, list[Hashable]] = {n: [] for n in names}
    buckets.setdefault(held_out_split, [])

    groups: dict[str, list[Hashable]] = {}
    for id_ in ids:
        groups.setdefault(resolved_groups[id_], []).append(id_)

    for group, group_ids in groups.items():
        if group in held_out_groups:
            buckets[held_out_split].extend(group_ids)
            continue
        order = rng.permutation(len(group_ids))
        shuffled = [group_ids[i] for i in order]
        counts = _apportion(len(shuffled), [fractions[n] for n in names])
        start = 0
        for name, count in zip(names, counts, strict=True):
            buckets[name].extend(shuffled[start : start + count])
            start += count

    frozen = {name: tuple(v) for name, v in buckets.items()}
    return SplitResult(splits=frozen, group_of_id=resolved_groups)


def split_scenario_ids(
    scenario_ids: Sequence[str],
    rng: np.random.Generator,
    fractions: Mapping[str, float] | None = None,
    family_of_id: Mapping[str, str] | None = None,
    ood_families: Sequence[str] = (),
) -> SplitResult:
    """Synthetic split by `scenario_id` (`ScenarioSpec.scenario_id`).

    Optionally stratified by motion family (`ScenarioSpec.family`), with
    `ood_families` held out entirely for the OOD / cross-family
    generalisation test (ROADMAP 8.9, E12).
    """
    fractions = fractions or {"train": 0.8, "val": 0.1, "test": 0.1}
    return stratified_split(
        scenario_ids,
        rng,
        fractions,
        group_of_id=family_of_id,
        held_out_groups=ood_families,
        held_out_split="ood",
    )


def split_kth_recordings(
    recording_ids: Sequence[int],
    rng: np.random.Generator,
    label_of_recording: Mapping[int, str],
    fractions: Mapping[str, float] | None = None,
) -> SplitResult:
    """KTH recording-level, class-balanced split (ROADMAP 5.6, ADR-002).

    `recording_ids` are row indices `0..129` of the KTH cell matrix;
    `label_of_recording` maps each to its post-label-map project class
    (e.g. "drone" / "bird" / "human"). Raises if a `recording_id` is outside
    `[0, KTH_N_RECORDINGS)` or appears more than once.
    """
    recording_ids = list(recording_ids)
    for rid in recording_ids:
        if not 0 <= rid < KTH_N_RECORDINGS:
            raise ValueError(f"recording_id {rid} outside KTH range [0, {KTH_N_RECORDINGS})")
    fractions = fractions or {"train": 0.7, "val": 0.15, "test": 0.15}
    return stratified_split(recording_ids, rng, fractions, group_of_id=label_of_recording)
