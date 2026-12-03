"""Unit tests for src/airews/classify/visual_trainer.py (T-5-04).

These tests do not require real data -- they use synthetic crops to verify
the training pipeline mechanics. The real data training is exercised via
the script and reports actual metrics.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from airews.classify.visual_trainer import (
    CLASS_NAMES,
    CropDataset,
    CropItem,
    TrainConfig,
    _build_transforms,
    build_model,
    compute_class_weights,
    evaluate,
    handcrafted_features,
    trivial_baseline_metrics,
)


def _make_dummy_items(n_per_class: int = 10) -> list[CropItem]:
    """Create tiny synthetic crops for testing."""
    rng = np.random.default_rng(42)
    items = []
    for cls in CLASS_NAMES:
        for i in range(n_per_class):
            img = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
            items.append(CropItem(image=img, label=cls, video_id=f"test_{cls}", frame_idx=i))
    return items


class TestClassNames:
    def test_class_names_sorted(self):
        assert CLASS_NAMES == tuple(sorted(CLASS_NAMES))

    def test_five_classes(self):
        assert len(CLASS_NAMES) == 5

    def test_contains_background(self):
        assert "background" in CLASS_NAMES

    def test_visual_classes_present(self):
        for c in ("airplane", "helicopter", "drone", "bird"):
            assert c in CLASS_NAMES


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestBuildModel:
    def test_mobilenet_v2_output_shape(self):
        import torch

        model = build_model(5, "mobilenet_v2", pretrained=False)
        x = torch.randn(2, 3, 96, 96)
        out = model(x)
        assert out.shape == (2, 5)

    def test_resnet18_output_shape(self):
        import torch

        model = build_model(5, "resnet18", pretrained=False)
        x = torch.randn(2, 3, 96, 96)
        out = model(x)
        assert out.shape == (2, 5)

    def test_unknown_backbone_raises(self):
        with pytest.raises(ValueError, match="unknown backbone"):
            build_model(5, "vgg16")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestCropDataset:
    def test_len(self):
        items = _make_dummy_items(5)
        transform = _build_transforms(96, augment=False)
        ds = CropDataset(items, CLASS_NAMES, transform)
        assert len(ds) == 25  # 5 classes * 5 items

    def test_getitem_shape(self):
        items = _make_dummy_items(3)
        transform = _build_transforms(96, augment=False)
        ds = CropDataset(items, CLASS_NAMES, transform)
        img, label = ds[0]
        assert img.shape == (3, 96, 96)
        assert 0 <= label.item() < 5


class TestClassWeights:
    def test_weights_sum(self):
        items = _make_dummy_items(10)
        weights = compute_class_weights(items, CLASS_NAMES)
        # With equal counts, all weights should be equal
        assert all(abs(w - weights[0]) < 0.01 for w in weights)

    def test_imbalanced_weights(self):
        items = _make_dummy_items(10)
        # Add many more drone items
        rng = np.random.default_rng(99)
        for i in range(100):
            img = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
            items.append(CropItem(image=img, label="drone", video_id="extra", frame_idx=i))
        weights = compute_class_weights(items, CLASS_NAMES)
        drone_idx = CLASS_NAMES.index("drone")
        # Drone weight should be lower than the others
        for i, w in enumerate(weights):
            if i != drone_idx:
                assert w > weights[drone_idx]


class TestTrivialBaseline:
    def test_trivial_accuracy(self):
        items = _make_dummy_items(10)
        result = trivial_baseline_metrics(items, CLASS_NAMES)
        # With equal class counts, accuracy = 1/5 = 0.2
        assert abs(result["accuracy"] - 0.2) < 0.01

    def test_majority_class(self):
        items = _make_dummy_items(10)
        # Add extra drones
        rng = np.random.default_rng(99)
        for i in range(100):
            img = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
            items.append(CropItem(image=img, label="drone", video_id="extra", frame_idx=i))
        result = trivial_baseline_metrics(items, CLASS_NAMES)
        assert result["majority_class"] == "drone"


class TestHandcraftedFeatures:
    def test_feature_dim(self):
        img = np.random.default_rng(42).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        feat = handcrafted_features(img)
        assert feat.ndim == 1
        assert feat.shape[0] == 68
        assert feat.dtype == np.float32

    def test_no_nan(self):
        img = np.random.default_rng(42).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        feat = handcrafted_features(img)
        assert not np.isnan(feat).any()


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the video-classifier extra (torch)"
)
class TestEvaluate:
    def test_evaluate_returns_metrics(self):
        from torch.utils.data import DataLoader

        items = _make_dummy_items(5)
        transform = _build_transforms(96, augment=False)
        ds = CropDataset(items, CLASS_NAMES, transform)
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        model = build_model(5, "mobilenet_v2", pretrained=False)
        model.eval()
        metrics = evaluate(model, loader, CLASS_NAMES, "cpu")
        assert "accuracy" in metrics
        assert "balanced_accuracy" in metrics
        assert "macro_f1" in metrics
        assert "per_class" in metrics
        assert "confusion_matrix" in metrics
        assert len(metrics["confusion_matrix"]) == 5
        assert metrics["n_total"] == 25


class TestConfigHash:
    def test_deterministic(self):
        c1 = TrainConfig(seed=42)
        c2 = TrainConfig(seed=42)
        assert c1.config_hash() == c2.config_hash()

    def test_different_seed_different_hash(self):
        c1 = TrainConfig(seed=42)
        c2 = TrainConfig(seed=43)
        assert c1.config_hash() != c2.config_hash()
