"""Tests for the frozen KTH recording-level split (T-6-11).

Three kinds of test:

- **Freeze regression.** The committed manifest's lists are asserted literally.
  If any of these fail, the split changed; the fix is a new `_v2` manifest and
  a handoff line, never an edit to `_v1` (ADR-002 Section 3, CLAUDE.md rule 6).
- **Property tests on the design**, run on synthetic label tables so they need
  no data on disk.
- **Real-cache agreement** (skipped unless the local cache exists): the
  manifest's labels and segment counts equal what T-6-10 measured.

None of these opens a recording's samples: the manifest and the cache
*index* carry metadata only, so the test recordings' signal stays unread
(CLAUDE.md rule 11).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from airews.data.kth import KthDataMissingError, KthUnknownLabelError, cache_dir_for
from airews.eval.kth_split import (
    MANIFEST_PATH,
    MANIFEST_VERSION,
    SPLIT_FRACTIONS,
    SPLIT_NAMES,
    SPLIT_SEED,
    KthSplitError,
    build_manifest,
    build_split,
    load_excluded_recordings,
    load_kth_split,
    load_manifest,
    recordings_by_raw_label,
    verify_manifest_reproduces,
    write_manifest,
)
from airews.eval.splits import SplitOverlapError, assert_no_overlap
from contracts.signal import KTH_N_RECORDINGS

# --------------------------------------------------------------------------- #
# The frozen numbers. Measured in T-6-10, split in T-6-11 with SPLIT_SEED.
# --------------------------------------------------------------------------- #

FROZEN_TEST_IDS = (3, 5, 13, 30, 39, 40, 74, 75, 79, 82, 83, 86, 92, 107)
FROZEN_VAL_IDS = (12, 14, 18, 24, 34, 35, 36, 59, 61, 69, 77, 89, 105, 108, 110)
FROZEN_SIZES = {"train": 71, "val": 15, "test": 14}
FROZEN_SEGMENTS = {"train": 50439, "val": 10109, "test": 6012}
FROZEN_RECORDINGS_BY_CLASS = {
    "train": {"bird": 40, "drone": 31},
    "val": {"bird": 8, "drone": 7},
    "test": {"bird": 8, "drone": 6},
}
FROZEN_ABSENT_RAW_LABELS = {
    "train": [],
    "val": ["D1", "D5", "pigeon", "raven", "seagull and black-headed gull"],
    "test": ["D3", "D4", "D5", "black-headed gull", "pigeon", "raven"],
}
HUMAN_IDS = tuple(range(44, 55))
CR_IDS = tuple(range(111, 130))
#: pigeon (recording 67) and raven (68) have one recording each.
SINGLETON_IDS = (67, 68)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_manifest()


# --------------------------------------------------------------------------- #
# Freeze regression
# --------------------------------------------------------------------------- #


def test_manifest_is_committed_and_readable(manifest: dict) -> None:
    assert MANIFEST_PATH.is_file(), f"frozen manifest missing: {MANIFEST_PATH}"
    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert manifest["task"] == "T-6-11"
    assert manifest["frozen"] is True
    assert manifest["seed"] == SPLIT_SEED
    assert manifest["split_unit"] == "recording_id"
    assert manifest["split_fractions"] == SPLIT_FRACTIONS
    assert manifest["source"]["md5"] == "5d4f212f27811a0b86049701894e1d46"


def test_frozen_split_lists_are_unchanged() -> None:
    assert load_kth_split("test") == FROZEN_TEST_IDS
    assert load_kth_split("val") == FROZEN_VAL_IDS
    for name, size in FROZEN_SIZES.items():
        assert len(load_kth_split(name)) == size


def test_frozen_counts_are_unchanged(manifest: dict) -> None:
    for name in SPLIT_NAMES:
        counts = manifest["counts"][name]
        assert counts["recordings"] == FROZEN_SIZES[name]
        assert counts["segments"] == FROZEN_SEGMENTS[name]
        assert counts["by_class"] == FROZEN_RECORDINGS_BY_CLASS[name]
        assert (
            counts["segments_excluding_edge"]
            == counts["segments"] - counts["edge_segments"]
        )


def test_split_segments_sum_to_the_eligible_population(manifest: dict) -> None:
    # 75,868 total - 6,028 human - 3,280 CR = 66,560 drone+bird segments.
    assert sum(FROZEN_SEGMENTS.values()) == 66_560
    assert manifest["source"]["n_segments"] == 75_868
    excluded = sum(
        v["segments"] for v in manifest["excluded_recordings"].values()
    )
    assert sum(FROZEN_SEGMENTS.values()) + excluded == 75_868


# --------------------------------------------------------------------------- #
# Rule 6: no overlap, nothing lost, recording-level only
# --------------------------------------------------------------------------- #


def test_no_recording_appears_in_two_splits(manifest: dict) -> None:
    splits = {name: load_kth_split(name) for name in SPLIT_NAMES}
    assert_no_overlap(splits)  # raises SplitOverlapError if violated
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        assert not set(splits[a]) & set(splits[b]), f"{a}/{b} overlap"
    # and no split id is also an excluded id
    assert_no_overlap({**splits, **load_excluded_recordings()})


def test_every_recording_is_accounted_for_exactly_once(manifest: dict) -> None:
    ids: list[int] = []
    for name in SPLIT_NAMES:
        ids.extend(load_kth_split(name))
    for excluded in load_excluded_recordings().values():
        ids.extend(excluded)
    assert sorted(ids) == list(range(KTH_N_RECORDINGS))
    assert len(ids) == len(set(ids))


def test_all_ids_are_valid_recording_ids() -> None:
    for name in SPLIT_NAMES:
        for rid in load_kth_split(name):
            assert isinstance(rid, int)
            assert 0 <= rid < KTH_N_RECORDINGS


def test_the_overlap_check_actually_fires_on_a_bad_manifest(tmp_path: Path) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    leaked = int(manifest["splits"]["test"][0])
    manifest["splits"]["train"] = list(manifest["splits"]["train"]) + [leaked]
    bad = tmp_path / f"{MANIFEST_VERSION}.json"
    bad.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SplitOverlapError):
        load_manifest(bad)


# --------------------------------------------------------------------------- #
# Loader contract
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["ood", "human", "Test", "TRAIN", "", "valid"])
def test_loader_refuses_an_unknown_split_name(name: str) -> None:
    with pytest.raises(KthSplitError):
        load_kth_split(name)  # type: ignore[arg-type]


def test_loader_reports_a_missing_manifest_with_the_freeze_command(
    tmp_path: Path,
) -> None:
    with pytest.raises(KthSplitError, match="freeze"):
        load_manifest(tmp_path / "absent.json")


def test_loader_refuses_a_different_manifest_version(tmp_path: Path) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["manifest_version"] = "kth_split_v9"
    path = tmp_path / "other.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(KthSplitError, match="manifest_version"):
        load_manifest(path)


def test_excluded_sets_are_the_human_and_cr_recordings() -> None:
    excluded = load_excluded_recordings()
    assert set(excluded) == {"human_frozen_ood", "reflector_calibration"}
    assert excluded["human_frozen_ood"] == HUMAN_IDS
    assert excluded["reflector_calibration"] == CR_IDS
    for name in SPLIT_NAMES:
        ids = set(load_kth_split(name))
        assert not ids & set(HUMAN_IDS)
        assert not ids & set(CR_IDS)


def test_excluded_entries_carry_their_adr_reason(manifest: dict) -> None:
    for entry in manifest["excluded_recordings"].values():
        assert "ADR-002" in entry["reason"]


# --------------------------------------------------------------------------- #
# Reproducibility (SC1 / SC5)
# --------------------------------------------------------------------------- #


def test_manifest_round_trips_from_its_own_seed() -> None:
    report = verify_manifest_reproduces()
    assert report["reproduced"] is True
    assert report["seed"] == SPLIT_SEED
    for name in SPLIT_NAMES:
        assert report["splits"][name] == load_kth_split(name)


def test_config_hash_is_recorded_and_ignores_bookkeeping_fields(
    manifest: dict, tmp_path: Path
) -> None:
    from airews.eval.kth_split import _config_hash

    assert manifest["config_hash"] == _config_hash(manifest)
    moved = {**manifest, "created_utc": "1999-01-01T00:00:00Z", "git_commit": "deadbeef"}
    assert _config_hash(moved) == manifest["config_hash"]
    changed = {**manifest, "seed": SPLIT_SEED + 1}
    assert _config_hash(changed) != manifest["config_hash"]


def test_build_split_is_deterministic_and_order_independent(manifest: dict) -> None:
    labels = {int(k): v for k, v in manifest["raw_label_of_recording"].items()}
    first = build_split(labels, seed=SPLIT_SEED)
    second = build_split(labels, seed=SPLIT_SEED)
    shuffled = dict(
        sorted(labels.items(), key=lambda kv: (kv[1], -kv[0]))
    )  # a different insertion order, same content
    third = build_split(shuffled, seed=SPLIT_SEED)
    assert first.splits == second.splits == third.splits


def test_a_different_seed_gives_a_different_split(manifest: dict) -> None:
    labels = {int(k): v for k, v in manifest["raw_label_of_recording"].items()}
    other = build_split(labels, seed=SPLIT_SEED + 1)
    assert other.splits["test"] != load_kth_split("test")
    # but the design invariants still hold
    assert len(other.splits["test"]) == FROZEN_SIZES["test"]
    assert_no_overlap(other.splits)


def test_rewriting_the_same_manifest_is_allowed_but_changing_it_is_not(
    tmp_path: Path, manifest: dict
) -> None:
    path = tmp_path / f"{MANIFEST_VERSION}.json"
    write_manifest(manifest, path)
    write_manifest(manifest, path)  # idempotent
    changed = {**manifest, "splits": {**manifest["splits"], "test": [0, 1, 2]}}
    with pytest.raises(KthSplitError, match="never edited in place"):
        write_manifest(changed, path)


# --------------------------------------------------------------------------- #
# The design: class balance, singletons, absences, controls
# --------------------------------------------------------------------------- #


def test_both_classes_are_present_in_every_split(manifest: dict) -> None:
    for name in SPLIT_NAMES:
        assert manifest["absent_classes"][name] == []
        assert set(manifest["counts"][name]["by_class"]) == {"bird", "drone"}


def test_class_balance_is_within_one_recording_of_the_nominal_fraction(
    manifest: dict,
) -> None:
    totals = {"drone": 44, "bird": 56}
    for cls, total in totals.items():
        for name, frac in SPLIT_FRACTIONS.items():
            got = manifest["counts"][name]["by_class"][cls]
            assert abs(got - frac * total) <= 1.0 + 1e-9, (cls, name, got)


def test_singleton_raw_labels_are_in_train_only(manifest: dict) -> None:
    forced = manifest["singleton_raw_labels_forced_to_split"]
    assert forced["split"] == "train"
    assert set(forced["labels"]) == {"pigeon", "raven"}
    assert sorted(r for ids in forced["labels"].values() for r in ids) == list(
        SINGLETON_IDS
    )
    train = set(load_kth_split("train"))
    assert set(SINGLETON_IDS) <= train
    for name in ("val", "test"):
        assert not set(SINGLETON_IDS) & set(load_kth_split(name))
        assert "pigeon" in manifest["absent_raw_labels"][name]
        assert "raven" in manifest["absent_raw_labels"][name]


def test_absent_raw_labels_are_recorded_not_silent(manifest: dict) -> None:
    assert manifest["absent_raw_labels"] == FROZEN_ABSENT_RAW_LABELS
    # the recorded absences agree with the per-split label counts
    present_anywhere = {
        lab
        for name in SPLIT_NAMES
        for lab in manifest["counts"][name]["by_raw_label"]
    }
    for name in SPLIT_NAMES:
        here = set(manifest["counts"][name]["by_raw_label"])
        assert sorted(present_anywhere - here) == manifest["absent_raw_labels"][name]


def test_raw_labels_support_leave_one_drone_type_out(manifest: dict) -> None:
    by_label = recordings_by_raw_label()
    for dtype in ("D1", "D2", "D3", "D4", "D5", "D6"):
        assert len(by_label[dtype]) >= 4, dtype
        # a leave-one-type-out split is derivable without re-splitting:
        held_out = set(by_label[dtype])
        rest = {
            rid
            for lab, ids in by_label.items()
            if lab != dtype and lab.startswith("D")
            for rid in ids
        }
        assert not held_out & rest
    assert set(recordings_by_raw_label("test")) <= set(by_label)


def test_mixed_species_recordings_are_flagged(manifest: dict) -> None:
    # ADR-002 S2a: the mixed-gull label is kept, flagged, and E4 reports a
    # sensitivity analysis with and without it.
    assert manifest["mixed_species_recordings"] == [91, 92, 93, 94]
    labels = {int(k): v for k, v in manifest["raw_label_of_recording"].items()}
    for rid in manifest["mixed_species_recordings"]:
        assert labels[rid] == "seagull and black-headed gull"


def test_paper_split_is_recorded_as_unusable(manifest: dict) -> None:
    ref = manifest["paper_split_reference"]
    assert ref["used_as_our_split"] is False
    assert ref["column"] == 5
    assert ref["n_recordings"] == KTH_N_RECORDINGS
    # measured in T-6-10: every recording's segments span >1 paper split value
    assert ref["n_recordings_spanning_multiple_splits"] == KTH_N_RECORDINGS
    assert ref["segments_per_split_value"] == {"1": 57868, "2": 9000, "3": 9000}


def test_rules_and_derived_split_notes_are_present(manifest: dict) -> None:
    joined = " ".join(manifest["rules"])
    for needle in ("recording_id", "ADR-002", "rule 6", "frozen"):
        assert needle in joined
    assert "leave-one-drone-type-out" in manifest["derived_splits_note"]


# --------------------------------------------------------------------------- #
# Property tests on synthetic label tables (no data on disk)
# --------------------------------------------------------------------------- #


def _synthetic_labels() -> dict[int, str]:
    """A small 0..129 label table with the same structural features."""
    labels: dict[int, str] = {}
    rid = 0
    for lab, n in (
        ("D1", 10), ("D2", 10), ("D6", 10),
        ("seagull", 20), ("heron", 6),
        ("pigeon", 1), ("raven", 1),
        ("human_walk", 5), ("CR", 7),
    ):
        for _ in range(n):
            labels[rid] = lab
            rid += 1
    return labels


def test_synthetic_split_puts_singletons_in_train_and_excludes_human_and_cr() -> None:
    plan = build_split(_synthetic_labels(), seed=7)
    singles = [rid for ids in plan.singleton_recordings.values() for rid in ids]
    assert set(plan.singleton_recordings) == {"pigeon", "raven"}
    assert set(singles) <= set(plan.splits["train"])
    excluded = {rid for ids in plan.excluded.values() for rid in ids}
    assert len(excluded) == 12  # 5 human + 7 CR
    for name in SPLIT_NAMES:
        assert not set(plan.splits[name]) & excluded


def test_synthetic_split_covers_the_eligible_population_exactly() -> None:
    labels = _synthetic_labels()
    plan = build_split(labels, seed=7)
    eligible = {
        rid for rid, lab in labels.items() if lab not in ("human_walk", "CR")
    }
    assert {rid for name in SPLIT_NAMES for rid in plan.splits[name]} == eligible


def test_build_split_raises_on_a_raw_label_outside_the_adr_map() -> None:
    labels = {**_synthetic_labels(), 0: "quadcopter_X"}
    with pytest.raises(KthUnknownLabelError):
        build_split(labels, seed=7)


def test_build_split_never_touches_the_global_rng() -> None:
    """CLAUDE.md rule 5: the generator is passed a local `Generator`.

    The legacy global state is only *observed* here, never seeded, so this
    test does not itself violate the rule it checks.
    """
    labels = _synthetic_labels()
    # noqa NPY002 is deliberate: the legacy global state is the only thing
    # that can show a global seed was consumed, and it is read, never set.
    before = np.random.get_state()[1][:5]  # type: ignore[index] # noqa: NPY002
    build_split(labels, seed=7)
    after = np.random.get_state()[1][:5]  # type: ignore[index] # noqa: NPY002
    assert (before == after).all(), "build_split consumed the global RNG"


def test_build_manifest_counts_match_its_inputs() -> None:
    labels = _synthetic_labels()
    segs = {rid: (10, 1) for rid in labels}
    manifest = build_manifest(labels, segs, seed=7)
    total = sum(manifest["counts"][n]["segments"] for n in SPLIT_NAMES)
    excluded = sum(v["segments"] for v in manifest["excluded_recordings"].values())
    assert total + excluded == 10 * len(labels)
    for name in SPLIT_NAMES:
        c = manifest["counts"][name]
        assert c["segments"] == 10 * c["recordings"]
        assert c["edge_segments"] == c["recordings"]
        assert sum(c["segments_by_class"].values()) == c["segments"]


def test_the_split_module_never_reads_a_recordings_samples() -> None:
    """Freezing the split must not open any recording's signal (rule 11)."""
    import airews.eval.kth_split as module

    assert module.__file__ is not None
    source = Path(module.__file__).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("#")
    )
    for forbidden in ("iter_segments", "open_recording", "np.load", "loadmat"):
        assert forbidden not in code, (
            f"{forbidden} appears in airews.eval.kth_split: the split is built "
            "from metadata only"
        )


# --------------------------------------------------------------------------- #
# Real cache: the manifest agrees with what T-6-10 measured
# --------------------------------------------------------------------------- #


def _real_cache() -> Path | None:
    from airews.data.kth import resolve_data_root

    try:
        root = resolve_data_root()
    except KthDataMissingError:
        return None
    cache = cache_dir_for(root)
    return cache if (cache / "index.json").is_file() else None


needs_real_cache = pytest.mark.skipif(
    _real_cache() is None,
    reason="KTH per-recording cache not built locally (see docs/data_cards/kth_77ghz.md)",
)


@needs_real_cache
def test_manifest_labels_and_counts_match_the_cache_index(manifest: dict) -> None:
    from airews.data.kth import load_index
    from airews.eval.kth_split import raw_labels_from_index, segment_counts_from_index

    cache = _real_cache()
    assert cache is not None
    index = load_index(cache)
    assert raw_labels_from_index(index) == {
        int(k): v for k, v in manifest["raw_label_of_recording"].items()
    }
    counts = segment_counts_from_index(index)
    for rid, (n_seg, n_edge) in counts.items():
        recorded = manifest["segments_of_recording"][str(rid)]
        assert recorded == {"segments": n_seg, "edge": n_edge}


@needs_real_cache
def test_rebuilding_from_the_real_cache_reproduces_the_frozen_manifest() -> None:
    from airews.data.kth import load_index
    from airews.eval.kth_split import raw_labels_from_index

    cache = _real_cache()
    assert cache is not None
    plan = build_split(raw_labels_from_index(load_index(cache)), seed=SPLIT_SEED)
    for name in SPLIT_NAMES:
        assert plan.splits[name] == load_kth_split(name)
