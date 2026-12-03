from __future__ import annotations

from typing import get_args

import numpy as np
import pytest

from airews.video.classifier import (
    _VALID_VISUAL_CLASSES,
    BACKGROUND_CLASS,
    TARGET_CLASSES,
    VisualClassifier,
    make_synthetic_crop_dataset,
)
from airews.video.config import ClassifierConfig
from contracts._base import VisualClass


def test_disabled_or_unweighted_classifier_is_unavailable_and_never_raises():
    clf = VisualClassifier(ClassifierConfig(enabled=True, weights_path=None))
    assert not clf.available
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    outcome = clf.predict(crop)
    assert outcome.status == "unavailable"
    assert outcome.visual_class is None


def test_explicitly_disabled_classifier_is_unavailable():
    clf = VisualClassifier(ClassifierConfig(enabled=False))
    assert not clf.available


def test_unavailable_reason_disabled():
    clf = VisualClassifier(ClassifierConfig(enabled=False))
    assert clf.unavailable_reason == "disabled"


def test_unavailable_reason_torch_missing(monkeypatch):
    import airews.video.classifier as mod

    def _no_torch():
        raise ImportError("no torch")

    monkeypatch.setattr(mod, "_lazy_import_torch", _no_torch)
    clf = VisualClassifier(ClassifierConfig(enabled=True, weights_path="whatever.pth"))
    assert not clf.available
    assert clf.unavailable_reason == "torch not installed"


def test_unavailable_reason_weights_missing(tmp_path):
    pytest.importorskip("torch")
    clf = VisualClassifier(
        ClassifierConfig(enabled=True, weights_path=str(tmp_path / "missing.pth"))
    )
    assert not clf.available
    assert clf.unavailable_reason == "weights missing"


def test_unreadable_weights_degrade_not_crash(tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"not a checkpoint")
    clf = VisualClassifier(ClassifierConfig(enabled=True, weights_path=str(bad)))
    assert not clf.available
    assert clf.unavailable_reason.startswith("weights unreadable")


def test_degenerate_crop_is_unavailable_not_a_crash():
    clf = VisualClassifier(ClassifierConfig(enabled=True, weights_path=None))
    outcome = clf.predict(np.zeros((0, 0, 3), dtype=np.uint8))
    assert outcome.status == "unavailable"


def test_make_synthetic_crop_dataset_builds_expected_folders(tmp_path):
    rng = np.random.default_rng(0)
    make_synthetic_crop_dataset(tmp_path, rng, n_per_class=3, size=32)
    expected_classes = {*TARGET_CLASSES, BACKGROUND_CLASS}
    found_classes = {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert found_classes == expected_classes
    for cls in expected_classes:
        files = list((tmp_path / cls).glob("*.png"))
        assert len(files) == 3


def test_torchvision_build_model_smoke():
    """Only runs if torch/torchvision are actually importable in this
    environment; skipped otherwise (airews.video.classifier is designed to
    degrade gracefully without them -- see its module docstring)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from airews.video.classifier import build_model

    model = build_model(num_classes=5, backbone="mobilenet_v2", pretrained=False)
    x = torch.zeros(1, 3, 96, 96)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 5)


def test_train_then_predict_end_to_end_on_synthetic_placeholder(tmp_path):
    """Full train -> save -> load -> predict loop on the synthetic
    placeholder dataset. This is a *code-path* smoke test only -- the
    dataset is hand-drawn shapes, not real imagery, so no accuracy number
    from this test may ever be reported as a validation result (module
    docstring / CLAUDE.md rule on self-described synthetic sets)."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from airews.video.classifier import train_classifier

    data_dir = tmp_path / "data"
    rng = np.random.default_rng(0)
    make_synthetic_crop_dataset(data_dir, rng, n_per_class=6, size=48)

    cfg = ClassifierConfig(backbone="mobilenet_v2", input_size_px=48, device="cpu")
    weights_path = tmp_path / "model" / "visual_classifier.pt"
    metrics = train_classifier(
        data_dir,
        config=cfg,
        epochs=1,
        batch_size=4,
        val_fraction=0.3,
        rng=np.random.default_rng(1),
        output_path=weights_path,
    )
    assert weights_path.exists()
    assert 0.0 <= metrics["train_accuracy"] <= 1.0
    assert 0.0 <= metrics["val_accuracy"] <= 1.0

    clf = VisualClassifier(ClassifierConfig(weights_path=str(weights_path), device="cpu",
                                             input_size_px=48, backbone="mobilenet_v2"))
    assert clf.available
    crop = np.zeros((48, 48, 3), dtype=np.uint8)
    outcome = clf.predict(crop)
    assert outcome.status in ("classified", "background")
    # When classified, the visual_class must be a valid VisualClass contract value.
    if outcome.status == "classified":
        assert outcome.visual_class in get_args(VisualClass)


def test_target_classes_match_visual_class_contract():
    """TARGET_CLASSES in the classifier must exactly equal the VisualClass
    literal values from contracts._base, so the classifier can only emit
    contract-valid class names."""
    assert set(TARGET_CLASSES) == set(get_args(VisualClass))
    assert _VALID_VISUAL_CLASSES == frozenset(get_args(VisualClass))


def _decider(min_margin=0.10):
    clf = VisualClassifier(ClassifierConfig(enabled=False, min_class_margin=min_margin))
    clf._class_names = ["airplane", "helicopter", "drone", "bird", BACKGROUND_CLASS]
    return clf


def test_close_top_two_abstains_but_keeps_the_target():
    out = _decider()._decide_from_probs([0.52, 0.01, 0.01, 0.45, 0.01])
    assert out.status == "ambiguous"
    assert out.visual_class is None  # the name is withheld ...
    assert out.status != "background"  # ... and the target is NOT dropped
    assert out.margin == pytest.approx(0.07)


def test_clear_winner_is_named_and_carries_the_full_distribution():
    out = _decider()._decide_from_probs([0.80, 0.02, 0.02, 0.10, 0.06])
    assert out.status == "classified" and out.visual_class == "airplane"
    assert out.margin == pytest.approx(0.70)
    assert dict(out.probs)["bird"] == pytest.approx(0.10)
    assert len(out.probs) == 5


def test_margin_abstention_is_off_at_zero():
    out = _decider(min_margin=0.0)._decide_from_probs([0.52, 0.01, 0.01, 0.45, 0.01])
    assert out.status == "classified" and out.visual_class == "airplane"


def test_margin_never_makes_detection_stricter_than_the_old_rule():
    """Every input the old top-1 rule rejected as background is still background,
    and every input it classified is either still classified or merely unnamed."""
    clf = _decider()
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = rng.dirichlet(np.ones(5)).tolist()
        out = clf._decide_from_probs(p)
        old_rejects = max(p) < 0.5 or p.index(max(p)) == 4
        assert (out.status == "background") == old_rejects
        if not old_rejects:
            assert out.status in ("classified", "ambiguous")  # never dropped


def test_unavailable_classifier_has_no_checkpoint_meta():
    assert VisualClassifier(ClassifierConfig(enabled=False)).checkpoint_meta == {}
