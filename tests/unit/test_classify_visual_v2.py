"""Unit tests for the v2 visual-classifier recipe (T-6-21).

No real data is needed: synthetic crops exercise the cache, the guards, the
augmentation, the balance options and the split audit. The real-data numbers
are produced by `scripts/train_visual_classifier_v2.py` and quoted in
`docs/reports/visual-classifier-v2.md`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from airews.classify.visual_data_v2 import (
    CACHE_SIDE_PX,
    SOURCE_AOD4,
    SOURCE_HALMSTAD,
    CropRecord,
    _check_guards,
    build_crop_cache,
    cache_paths,
    cache_to_items,
    load_crop_cache,
    stratified_subsample,
)
from airews.classify.visual_trainer import CLASS_NAMES
from airews.classify.visual_trainer import CropDataset as CropDatasetShim
from airews.classify.visual_trainer_v2 import (
    SilhouetteOnSky,
    V2Config,
    _sampler,
    assert_disjoint_groups,
    build_v2_transforms,
    select_indices,
)

# --------------------------------------------------------------------- helpers


def _fake_samples(n_per_class: int = 4):
    """Yield `(crop, CropRecord)` pairs like `iter_combined_samples` does."""
    rng = np.random.default_rng(7)
    out = []
    for source, labels in (
        (SOURCE_HALMSTAD, ("airplane", "background", "bird", "drone", "helicopter")),
        (SOURCE_AOD4, ("airplane", "bird", "drone", "helicopter")),
    ):
        for label in labels:
            for i in range(n_per_class):
                side = int(rng.integers(20, 70))
                img = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
                out.append((img, CropRecord(label, source, f"{source}_{label}_{i % 2}")))
    return out


def _records(n_per_class: int = 4) -> list[CropRecord]:
    return [r for _img, r in _fake_samples(n_per_class)]


# ----------------------------------------------------------------- the guards


class TestContaminationGuards:
    def test_defaults_are_allowed(self):
        _check_guards(False, None, True, True)  # must not raise

    def test_halmstad_like_family_is_refused(self):
        with pytest.raises(ValueError, match="contamination guard"):
            _check_guards(False, ("youtube8m", "halmstad_like"), True, True)

    def test_all_families_is_refused(self):
        from airews.data.visual_extra import ALL_FAMILIES

        with pytest.raises(ValueError, match="contamination guard"):
            _check_guards(False, ALL_FAMILIES, True, True)

    def test_disabling_the_valtest_filter_is_refused(self):
        with pytest.raises(ValueError, match="contamination guard"):
            _check_guards(False, None, False, True)

    def test_disabling_the_video_set_filter_is_refused(self):
        with pytest.raises(ValueError, match="contamination guard"):
            _check_guards(False, None, True, False)

    def test_explicit_contaminated_flag_allows_it(self):
        _check_guards(True, ("halmstad_like",), False, False)  # deliberate experiment

    def test_guard_is_not_vacuous(self):
        """The refusal must come from the flags, not from an unconditional raise."""
        from airews.data.visual_extra import DEFAULT_FAMILIES

        assert "halmstad_like" not in DEFAULT_FAMILIES
        _check_guards(False, DEFAULT_FAMILIES, True, True)


class TestSplitAudit:
    def test_halmstad_manifest_has_no_video_in_two_splits(self):
        from airews.classify.visual_data_v2 import assert_no_source_group_overlap

        summary = assert_no_source_group_overlap(check_aod4=False)
        assert summary["halmstad_entries"] > 0

    def test_aod4_manifest_audit(self):
        from airews.classify.visual_data_v2 import assert_no_source_group_overlap

        summary = assert_no_source_group_overlap(check_aod4=True)
        # 185 Halmstad videos are re-exported by AOD-4 and their groups must all
        # sit in a guarded family (T-6-20).
        assert summary["aod4_groups_in_guarded_families"] == 185
        assert summary["total_keys"] == summary["halmstad_entries"] + summary["aod4_groups"]

    def test_disjoint_groups_passes_for_disjoint_sets(self):
        tr = [CropRecord("bird", SOURCE_AOD4, "g1")]
        va = [CropRecord("bird", SOURCE_AOD4, "g2")]
        assert_disjoint_groups(tr, va)

    def test_disjoint_groups_raises_on_a_shared_group(self):
        tr = [CropRecord("bird", SOURCE_AOD4, "g1")]
        va = [CropRecord("bird", SOURCE_AOD4, "g1")]
        with pytest.raises(AssertionError, match="both train and val"):
            assert_disjoint_groups(tr, va)

    def test_a_group_name_shared_across_sources_is_not_a_clash(self):
        """The same string under two sources is two different groups."""
        tr = [CropRecord("bird", SOURCE_AOD4, "V_BIRD_001")]
        va = [CropRecord("bird", SOURCE_HALMSTAD, "V_BIRD_001")]
        assert_disjoint_groups(tr, va)


# ---------------------------------------------------------------- crop cache


class TestCropCache:
    def test_roundtrip(self, tmp_path: Path, monkeypatch):
        samples = _fake_samples(3)
        monkeypatch.setattr(
            "airews.classify.visual_data_v2.iter_combined_samples",
            lambda split, **kw: iter(samples),
        )
        meta = build_crop_cache("train", tmp_path)
        assert meta["n"] == len(samples)
        assert meta["side_px"] == CACHE_SIDE_PX
        arr, records = load_crop_cache(tmp_path, "train")
        assert arr.shape == (len(samples), CACHE_SIDE_PX, CACHE_SIDE_PX, 3)
        assert arr.dtype == np.uint8
        assert [r.label for r in records] == [r.label for _i, r in samples]
        assert [r.source for r in records] == [r.source for _i, r in samples]

    def test_pixels_survive_the_roundtrip(self, tmp_path: Path, monkeypatch):
        """A constant crop must come back as the same constant, not shuffled."""
        marks = [
            (np.full((40, 40, 3), v, dtype=np.uint8), CropRecord("bird", SOURCE_AOD4, "g"))
            for v in (10, 90, 200)
        ]
        monkeypatch.setattr(
            "airews.classify.visual_data_v2.iter_combined_samples",
            lambda split, **kw: iter(marks),
        )
        build_crop_cache("val", tmp_path)
        arr, _ = load_crop_cache(tmp_path, "val")
        assert [int(arr[i].mean()) for i in range(3)] == [10, 90, 200]

    def test_counts_by_source_label(self, tmp_path: Path, monkeypatch):
        samples = _fake_samples(3)
        monkeypatch.setattr(
            "airews.classify.visual_data_v2.iter_combined_samples",
            lambda split, **kw: iter(samples),
        )
        meta = build_crop_cache("train", tmp_path)
        assert meta["counts_by_source_label"][SOURCE_AOD4]["bird"] == 3
        assert "background" not in meta["counts_by_source_label"][SOURCE_AOD4]
        assert meta["counts_by_source_label"][SOURCE_HALMSTAD]["background"] == 3

    def test_second_call_reuses_the_cache(self, tmp_path: Path, monkeypatch):
        calls = {"n": 0}

        def _iter(split, **kw):
            calls["n"] += 1
            return iter(_fake_samples(2))

        monkeypatch.setattr("airews.classify.visual_data_v2.iter_combined_samples", _iter)
        build_crop_cache("train", tmp_path)
        build_crop_cache("train", tmp_path)
        assert calls["n"] == 1

    def test_missing_cache_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_crop_cache(tmp_path, "train")

    def test_cache_paths_are_side_specific(self, tmp_path: Path):
        bin_p, meta_p = cache_paths(tmp_path, "train")
        assert str(CACHE_SIDE_PX) in bin_p.name and meta_p.suffix == ".json"

    def test_cache_to_items_tags_the_source(self):
        arr = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        recs = [CropRecord("bird", SOURCE_AOD4, "g1"), CropRecord("drone", SOURCE_HALMSTAD, "v2")]
        items = cache_to_items(arr, recs)
        assert items[0].video_id == f"{SOURCE_AOD4}:g1"
        assert items[1].video_id == f"{SOURCE_HALMSTAD}:v2"


class TestSplitSeed:
    def test_is_deterministic_and_matches_a_known_value(self):
        from airews.classify.visual_data_v2 import split_seed

        # Hard-coded so a future refactor cannot silently change the cache.
        assert split_seed(42, "train") == split_seed(42, "train")
        assert split_seed(42, "train") == (42 + 1550247075) % (2**31)

    def test_splits_differ(self):
        from airews.classify.visual_data_v2 import split_seed

        seeds = {split_seed(42, s) for s in ("train", "val", "test")}
        assert len(seeds) == 3

    def test_does_not_use_the_randomized_builtin_hash(self, monkeypatch):
        """`hash()` is per-process randomized (PEP 456); this must not use it."""
        from airews.classify import visual_data_v2

        def _boom(_obj):
            raise AssertionError("split_seed must not call the builtin hash()")

        # Shadow `hash` in the module's own namespace only: patching `builtins.hash`
        # process-wide made pytest 9.2's own reporting (which hashes) crash.
        monkeypatch.setattr(visual_data_v2, "hash", _boom, raising=False)
        assert isinstance(visual_data_v2.split_seed(42, "train"), int)


class TestStratifiedSubsample:
    def test_returns_everything_when_target_is_large(self):
        recs = _records(3)
        idx = stratified_subsample(recs, 10_000, np.random.default_rng(0))
        assert sorted(idx) == list(range(len(recs)))

    def test_keeps_every_stratum(self):
        recs = _records(8)
        idx = stratified_subsample(recs, len(recs) // 4, np.random.default_rng(1))
        keys = {(recs[i].source, recs[i].label) for i in idx}
        assert keys == {(r.source, r.label) for r in recs}

    def test_no_duplicate_indices(self):
        recs = _records(8)
        idx = stratified_subsample(recs, 20, np.random.default_rng(2))
        assert len(idx) == len(set(idx))


# ------------------------------------------------------------------- config


class TestV2Config:
    def test_hash_is_deterministic(self):
        assert V2Config().config_hash() == V2Config().config_hash()

    def test_hash_changes_with_the_recipe(self):
        assert V2Config(aug="v1").config_hash() != V2Config(aug="strong").config_hash()

    def test_rejects_an_unknown_aug(self):
        with pytest.raises(ValueError, match="aug="):
            V2Config(aug="mystery")

    def test_rejects_an_unknown_balance(self):
        with pytest.raises(ValueError, match="balance="):
            V2Config(balance="magic")

    def test_rejects_an_input_larger_than_the_cache(self):
        with pytest.raises(ValueError, match="crop cache"):
            V2Config(input_size_px=256)

    def test_config_is_json_serialisable(self):
        from dataclasses import asdict

        json.dumps(asdict(V2Config()))


class TestSelectIndices:
    def test_both_keeps_everything(self):
        recs = _records(3)
        idx = select_indices(recs, V2Config(sources="both"), np.random.default_rng(0))
        assert len(idx) == len(recs)

    def test_halmstad_only(self):
        recs = _records(3)
        idx = select_indices(recs, V2Config(sources="halmstad"), np.random.default_rng(0))
        assert {recs[i].source for i in idx} == {SOURCE_HALMSTAD}

    def test_aod4_only_keeps_halmstad_background(self):
        """AOD-4 has no background class, so the rejection class must come along."""
        recs = _records(3)
        idx = select_indices(recs, V2Config(sources="aod4"), np.random.default_rng(0))
        sources = {recs[i].source for i in idx}
        assert sources == {SOURCE_AOD4, SOURCE_HALMSTAD}
        halmstad_labels = {recs[i].label for i in idx if recs[i].source == SOURCE_HALMSTAD}
        assert halmstad_labels == {"background"}

    def test_subsample_shrinks_the_index(self):
        recs = _records(8)
        idx = select_indices(recs, V2Config(train_subsample=20), np.random.default_rng(0))
        assert len(idx) < len(recs)


# ------------------------------------------------------------ augmentation


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestTransforms:
    def test_eval_transform_shape(self):
        img = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        out = build_v2_transforms(96, aug="strong", train=False)(img)
        assert tuple(out.shape) == (3, 96, 96)

    @pytest.mark.parametrize("aug", ["v1", "strong", "strong_silhouette"])
    def test_train_transform_shape(self, aug):
        import torch

        torch.manual_seed(0)
        img = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        out = build_v2_transforms(96, aug=aug, train=True)(img)
        assert tuple(out.shape) == (3, 96, 96)
        assert torch.isfinite(out).all()

    def test_eval_transform_is_deterministic(self):
        import torch

        img = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        tf = build_v2_transforms(96, aug="strong_silhouette", train=False)
        assert torch.allclose(tf(img), tf(img))

    def test_strong_augmentation_actually_varies(self):
        import torch

        img = np.random.default_rng(2).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        tf = build_v2_transforms(96, aug="strong", train=True)
        torch.manual_seed(0)
        a = tf(img)
        b = tf(img)
        assert not torch.allclose(a, b)

    def test_input_size_is_honoured(self):
        img = np.random.default_rng(3).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        out = build_v2_transforms(128, aug="strong_silhouette", train=True)(img)
        assert tuple(out.shape) == (3, 128, 128)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestSilhouetteOnSky:
    def test_p_zero_is_a_no_op(self):
        import torch

        x = torch.rand(3, 32, 32)
        assert torch.allclose(SilhouetteOnSky(p=0.0)(x), x)

    def test_p_one_changes_the_image(self):
        import torch

        torch.manual_seed(0)
        x = torch.rand(3, 32, 32)
        assert not torch.allclose(SilhouetteOnSky(p=1.0)(x), x)

    def test_output_stays_in_range(self):
        import torch

        torch.manual_seed(1)
        t = SilhouetteOnSky(p=1.0)
        for _ in range(10):
            out = t(torch.rand(3, 24, 24))
            assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    def test_bright_region_gets_brighter_and_dark_region_darker(self):
        """A dark blob on a bright field must become a stronger silhouette."""
        import torch

        torch.manual_seed(3)
        x = torch.full((3, 32, 32), 0.6)
        x[:, 12:20, 12:20] = 0.4
        t = SilhouetteOnSky(p=1.0, q_range=(0.5, 0.5), sky_range=(1.0, 1.0),
                            dark_range=(0.0, 0.0), blend_range=(1.0, 1.0),
                            desat_range=(0.0, 0.0))
        out = t(x)
        assert float(out[:, 14:18, 14:18].mean()) < float(x[:, 14:18, 14:18].mean())
        assert float(out[:, 0:4, 0:4].mean()) > float(x[:, 0:4, 0:4].mean())

    def test_shape_is_preserved(self):
        import torch

        torch.manual_seed(2)
        out = SilhouetteOnSky(p=1.0)(torch.rand(3, 40, 40))
        assert tuple(out.shape) == (3, 40, 40)


# ----------------------------------------------------------------- sampler


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestOnePassValidation:
    def test_metrics_from_pairs_matches_evaluate(self):
        """One validation pass must give exactly what the two-pass helper gave."""
        import torch
        from torch.utils.data import DataLoader

        from airews.classify.visual_trainer import CropItem, build_model, evaluate
        from airews.classify.visual_trainer_v2 import metrics_from_pairs, validate_once

        rng = np.random.default_rng(5)
        items = [
            CropItem(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8), c, "v", i)
            for c in CLASS_NAMES
            for i in range(4)
        ]
        tf = build_v2_transforms(64, aug="v1", train=False)
        loader = DataLoader(CropDatasetShim(items, CLASS_NAMES, tf), batch_size=8, shuffle=False)
        torch.manual_seed(0)
        model = build_model(len(CLASS_NAMES), "mobilenet_v2", pretrained=False)
        model.eval()
        expected = evaluate(model, loader, CLASS_NAMES, "cpu")
        _loss, got = validate_once(model, loader, torch.nn.CrossEntropyLoss(), "cpu")
        assert got == expected
        assert metrics_from_pairs([0, 1], [0, 1], CLASS_NAMES)["accuracy"] == 1.0

    def test_perfect_and_worst_case(self):
        from airews.classify.visual_trainer_v2 import metrics_from_pairs

        perfect = metrics_from_pairs([0, 1, 2], [0, 1, 2], CLASS_NAMES)
        assert perfect["accuracy"] == 1.0
        wrong = metrics_from_pairs([0, 1, 2], [1, 2, 0], CLASS_NAMES)
        assert wrong["accuracy"] == 0.0
        assert wrong["macro_f1"] == 0.0


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestBalancedSampler:
    def test_sampler_equalises_an_imbalanced_set(self):
        from airews.classify.visual_trainer import CropItem

        items = (
            [CropItem(np.zeros((4, 4, 3), np.uint8), "drone", "v", i) for i in range(900)]
            + [CropItem(np.zeros((4, 4, 3), np.uint8), "bird", "v", i) for i in range(100)]
        )
        drawn = list(_sampler(items, seed=0))
        n_bird = sum(1 for i in drawn if items[i].label == "bird")
        # Perfectly balanced would be 50%; allow sampling noise.
        assert 0.4 < n_bird / len(drawn) < 0.6

    def test_sampler_length_equals_the_dataset(self):
        from airews.classify.visual_trainer import CropItem

        items = [CropItem(np.zeros((4, 4, 3), np.uint8), c, "v", 0) for c in CLASS_NAMES]
        assert len(list(_sampler(items, seed=1))) == len(items)
