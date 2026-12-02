"""Unit tests for the split generator (CLAUDE.md rule 6, ROADMAP 5.6, A5 exam)."""

from __future__ import annotations

import numpy as np
import pytest

from airews.eval.splits import (
    SplitOverlapError,
    assert_no_overlap,
    split_kth_recordings,
    split_scenario_ids,
    stratified_split,
)

# ---------------------------------------------------------------------------
# assert_no_overlap: must raise, not warn, in both id domains
# ---------------------------------------------------------------------------


def test_assert_no_overlap_raises_on_scenario_id_overlap():
    with pytest.raises(SplitOverlapError):
        assert_no_overlap({"train": ["s1", "s2"], "test": ["s2", "s3"]})


def test_assert_no_overlap_raises_on_recording_id_overlap():
    with pytest.raises(SplitOverlapError):
        assert_no_overlap({"train": [0, 1, 2], "val": [2, 3]})


def test_assert_no_overlap_accepts_disjoint_splits():
    assert_no_overlap({"train": [0, 1], "val": [2], "test": [3]})


# ---------------------------------------------------------------------------
# scenario_id split (synthetic)
# ---------------------------------------------------------------------------


def test_scenario_split_has_no_overlap_and_covers_all_ids():
    rng = np.random.default_rng(0)
    ids = [f"scn{i}" for i in range(100)]
    result = split_scenario_ids(ids, rng, fractions={"train": 0.8, "val": 0.1, "test": 0.1})
    all_ids = sorted(result["train"] + result["val"] + result["test"])
    assert all_ids == sorted(ids)
    assert_no_overlap(result.splits)


def test_scenario_split_is_deterministic_given_same_generator_seed():
    ids = [f"scn{i}" for i in range(100)]
    fractions = {"train": 0.8, "val": 0.1, "test": 0.1}
    result1 = split_scenario_ids(ids, np.random.default_rng(0), fractions=fractions)
    result2 = split_scenario_ids(ids, np.random.default_rng(0), fractions=fractions)
    assert result1.splits == result2.splits


def test_scenario_split_held_out_family_goes_entirely_to_ood():
    rng = np.random.default_rng(1)
    ids = [f"scn{i}" for i in range(20)]
    family_of_id = {f"scn{i}": ("S7" if i < 5 else "S1") for i in range(20)}
    result = split_scenario_ids(
        ids,
        rng,
        fractions={"train": 0.8, "val": 0.1, "test": 0.1},
        family_of_id=family_of_id,
        ood_families=["S7"],
    )
    assert set(result["ood"]) == {f"scn{i}" for i in range(5)}
    assert_no_overlap(result.splits)


# ---------------------------------------------------------------------------
# generic stratified_split validation
# ---------------------------------------------------------------------------


def test_stratified_split_rejects_duplicate_ids():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stratified_split(["a", "a"], rng, fractions={"train": 1.0})


def test_stratified_split_rejects_bad_fractions():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stratified_split(["a", "b"], rng, fractions={"train": 0.5, "val": 0.4})


def test_stratified_split_rejects_missing_group_label():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stratified_split(["a", "b"], rng, fractions={"train": 1.0}, group_of_id={"a": "x"})


# ---------------------------------------------------------------------------
# hand-computed apportionment (largest-remainder)
# ---------------------------------------------------------------------------


def test_tiny_hand_computed_apportionment():
    # 10 ids of one class, 70/15/15: raw = [7.0, 1.5, 1.5] -> floor [7, 1, 1]
    # (sum 9), remainder 1 goes to the first of the tied 0.5 fractions (val),
    # giving the exact split train=7, val=2, test=1.
    rng = np.random.default_rng(0)
    ids = list(range(10))
    labels = {i: "x" for i in ids}
    result = split_kth_recordings(
        ids, rng, labels, fractions={"train": 0.7, "val": 0.15, "test": 0.15}
    )
    assert len(result["train"]) == 7
    assert len(result["val"]) == 2
    assert len(result["test"]) == 1


# ---------------------------------------------------------------------------
# KTH recording-level split
# ---------------------------------------------------------------------------


def test_kth_split_is_class_balanced_and_in_range():
    rng = np.random.default_rng(2)
    label_of_recording = {i: ("drone" if i < 90 else "bird") for i in range(130)}
    result = split_kth_recordings(
        list(range(130)),
        rng,
        label_of_recording,
        fractions={"train": 0.7, "val": 0.15, "test": 0.15},
    )
    assert_no_overlap(result.splits)
    coverage = result.coverage()
    for split_name in ("train", "val", "test"):
        assert "drone" in coverage[split_name]
        assert "bird" in coverage[split_name]
    assert result.absent_groups("test") == set()


def test_kth_split_rejects_out_of_range_recording_id():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        split_kth_recordings([0, 130], rng, {0: "drone", 130: "drone"})


def test_kth_split_reports_absent_class_from_test():
    # a class with a single recording cannot appear in every split; it is
    # surfaced via absent_groups rather than silently dropped or raised.
    rng = np.random.default_rng(0)
    label_of_recording = {0: "raven"}
    label_of_recording.update({i: "drone" for i in range(1, 20)})
    result = split_kth_recordings(
        list(label_of_recording),
        rng,
        label_of_recording,
        fractions={"train": 0.7, "val": 0.15, "test": 0.15},
    )
    assert "raven" in result.absent_groups("test") | result.absent_groups("val")
