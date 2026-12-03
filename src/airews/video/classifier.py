"""Visual (RGB) object classifier over detection crops (ADR-005 Section 3).

A transfer-learning CNN (torchvision `mobilenet_v2` or `resnet18`; **never
Ultralytics**) over `VisualClass` = `airplane`/`helicopter`/`drone`/`bird`,
plus an internal `background` class used only to reject a detection before
it ever becomes a `VideoDetection` -- the second of two defenses against
classifying a cloud as a target (the first is `detector.py`'s own
size/aspect/motion filtering).

This is **strictly separate** from the KTH micro-Doppler classifier owned
by `classifier-ml` (`src/airews/classify/`): different input (RGB crops vs.
micro-Doppler spectrograms), different class set (`VisualClass` vs.
`ProjectClass`), different training data, different module. ADR-003 Section
4's "the KTH classifier is never applied to video" is unchanged; this
module never imports anything from `src/airews/classify/` or `contracts`'s
`ProjectClass`.

[A] `torch`/`torchvision` are imported lazily (inside functions, not at
module import time) so the rest of `airews.video` (ego-motion, detector,
tracker, risk, pipeline) stays usable in an environment without them
installed. If they are missing, `VisualClassifier` degrades to "classifier
unavailable": every detection is passed through unclassified
(`visual_class=None`) rather than the pipeline crashing or silently
dropping targets -- this is also the documented ADR-005 Section 6 kill-
criterion state ("ship with classification disabled").

Training data (ADR-005 Section 5) is `data-curator`'s responsibility
(Halmstad drone dataset + this project's own `video_set.md` `cloud` class).
Until that lands, `make_synthetic_crop_dataset` below builds a tiny,
clearly-synthetic placeholder dataset (drawn shapes, not real images) so
`build_model`/`train_classifier`/`VisualClassifier` have a real code path to
run and test end to end. Per CLAUDE.md's rule on self-described synthetic
sets: this placeholder is a smoke test only, never used to claim validation
accuracy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from airews.video.config import ClassifierConfig
from contracts._base import VisualClass

BACKGROUND_CLASS = "background"
TARGET_CLASSES: tuple[str, ...] = get_args(VisualClass)  # ("airplane", "helicopter", "drone", "bird")

ClassifierStatus = Literal["classified", "background", "ambiguous", "unavailable"]

# The set of valid VisualClass values, for fast membership checking when the
# classifier returns a predicted class name that must be a contract-valid value.
_VALID_VISUAL_CLASSES: frozenset[str] = frozenset(TARGET_CLASSES)


@dataclass(frozen=True)
class ClassifierOutcome:
    """Result of classifying one detection crop.

    - `status="classified"`: `visual_class`/`confidence` are a real class
      (a valid `contracts._base.VisualClass` value) and its probability;
      the pipeline attaches them to the `VideoDetection`.
    - `status="background"`: the classifier rejected this crop (e.g. a
      cloud, or low confidence in every real class); the pipeline must drop
      the detection entirely, never construct a `VideoDetection` for it.
    - `status="ambiguous"`: a real class won, but by too small a margin over
      the runner-up to be worth naming (`margin < min_class_margin`). The
      pipeline **keeps** the detection with `visual_class=None`. This is
      deliberately *not* `"background"`: in an early-warning aid, dropping a
      target you cannot name is worse than carrying it as an unknown target,
      because an unknown target still gets tracked, still gets the
      conservative size assumption and can still raise an alert. Abstention
      withholds the *name*, never the target.
    - `status="unavailable"`: the classifier could not run (missing
      `torch`/`torchvision`, or no weights loaded and the caller chose not
      to run an untrained model); the pipeline keeps the detection with
      `visual_class=None` -- "unclassified", a valid contract state.

    When `status="classified"`, `visual_class` is guaranteed to be one of
    the `VisualClass` literal values from `contracts._base`; the classifier
    validates this before returning (a model checkpoint that includes class
    names not in the contract set will have those classes treated as
    background and rejected).

    `probs` carries the **full** softmax distribution over the checkpoint's
    class names (background included), in checkpoint order, so a caller can
    accumulate evidence across frames instead of re-deciding per frame --
    which is what `airews.video.tracking` does to commit a class per track
    rather than per box. It is a tuple of pairs, not a dict, to keep the
    dataclass frozen and hashable. `margin` is top-1 minus top-2 over that
    same full distribution, so it captures both class-vs-class ambiguity
    (airplane against bird) and class-vs-background ambiguity.
    """

    status: ClassifierStatus
    visual_class: VisualClass | None
    confidence: float | None
    probs: tuple[tuple[str, float], ...] = ()
    margin: float | None = None


def _lazy_import_torch():
    try:
        import torch
        import torch.nn as nn
        import torchvision
    except ImportError as exc:  # pragma: no cover - exercised when torchvision is absent
        raise ImportError(
            "the visual classifier needs 'torch' and 'torchvision' installed; "
            "neither is required for the rest of airews.video (ego-motion, detector, "
            "tracker, risk). Install them to enable video object classification, or "
            "leave ClassifierConfig.enabled=False to run the pipeline without it."
        ) from exc
    return torch, nn, torchvision


def build_model(num_classes: int, backbone: str = "mobilenet_v2", pretrained: bool = True):
    """Build a torchvision transfer-learning classifier head.

    [A] `pretrained=True` uses torchvision's ImageNet weights as a feature
    backbone; only the final classifier layer is replaced for our
    `num_classes` (4 target classes + 1 background class, by convention of
    this module, but the function itself is agnostic to what `num_classes`
    means).
    """
    torch, nn, torchvision = _lazy_import_torch()
    if backbone == "mobilenet_v2":
        weights = torchvision.models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown backbone '{backbone}', expected 'mobilenet_v2' or 'resnet18'")
    return model


def _preprocess(crop_rgb: np.ndarray, input_size_px: int):
    """uint8 (H, W, 3) RGB crop -> normalized float tensor (1, 3, S, S)."""
    import cv2

    torch, _, _ = _lazy_import_torch()
    resized = cv2.resize(crop_rgb, (input_size_px, input_size_px), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    # [A] ImageNet mean/std, matching the pretrained torchvision backbones.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))  # (3, S, S)
    tensor = torch.from_numpy(arr).unsqueeze(0)
    return tensor


class VisualClassifier:
    """Inference wrapper. One instance per video stream is fine (stateless
    forward passes; cheap to share across frames too)."""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self._config = config or ClassifierConfig()
        self._available = False
        self._unavailable_reason: str | None = "disabled"
        self._model = None
        self._class_names: list[str] = []
        self._checkpoint_meta: dict[str, str] = {}
        if self._config.enabled:
            self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def checkpoint_meta(self) -> dict[str, str]:
        """`experiment_id` / `config_hash` / `run_id` read from the loaded
        checkpoint (empty when none is loaded). Lets the UI name the model that
        is actually running instead of printing a static string."""
        return dict(self._checkpoint_meta)

    @property
    def unavailable_reason(self) -> str | None:
        """Why the classifier is not available, or `None` when it is.

        One of `"disabled"`, `"torch not installed"`, `"weights missing"`,
        `"weights unreadable: <error>"`. Lets a UI say exactly why detections
        stay unclassified instead of guessing from the weights file alone.
        """
        return self._unavailable_reason

    def _try_load(self) -> None:
        try:
            torch, _nn, _tv = _lazy_import_torch()
        except ImportError:
            self._available = False
            self._unavailable_reason = "torch not installed"
            return

        weights = self._config.weights_path
        if weights is None or not Path(weights).is_file():
            # [A] No trained weights: do not pretend an untrained head is a
            # real classifier. Stay "unavailable" until weights are supplied,
            # per ADR-005 Section 6's documented fallback state.
            self._available = False
            self._unavailable_reason = "weights missing"
            return

        try:
            checkpoint = torch.load(weights, map_location=self._config.device)
            self._class_names = list(checkpoint["class_names"])
            self._checkpoint_meta = {
                k: str(checkpoint[k])
                for k in ("experiment_id", "config_hash", "run_id")
                if checkpoint.get(k) is not None
            }
            model = build_model(
                num_classes=len(self._class_names), backbone=self._config.backbone, pretrained=False
            )
            model.load_state_dict(checkpoint["state_dict"])
        except Exception as exc:  # noqa: BLE001 - a bad checkpoint degrades, never crashes
            self._available = False
            self._unavailable_reason = f"weights unreadable: {exc}"
            return
        model.eval()
        model.to(self._config.device)
        self._model = model
        self._available = True
        self._unavailable_reason = None

    def predict(self, crop_rgb: np.ndarray) -> ClassifierOutcome:
        """Classify one detection crop. Never raises."""
        return self.predict_batch([crop_rgb])[0]

    def predict_batch(self, crops_rgb: list[np.ndarray]) -> list[ClassifierOutcome]:
        """Classify several crops in one forward pass (one per frame is far
        cheaper on CPU than one pass per crop). Same rules as `predict`,
        same output order. Never raises."""
        unavailable = ClassifierOutcome("unavailable", None, None)
        if not self._available or self._model is None:
            return [unavailable] * len(crops_rgb)
        valid = [
            i for i, c in enumerate(crops_rgb)
            if c.size > 0 and c.shape[0] >= 2 and c.shape[1] >= 2
        ]
        outcomes = [unavailable] * len(crops_rgb)
        if not valid:
            return outcomes

        torch, _nn, _tv = _lazy_import_torch()
        batch = torch.cat(
            [_preprocess(crops_rgb[i], self._config.input_size_px) for i in valid]
        ).to(self._config.device)
        with torch.no_grad():
            probs = torch.softmax(self._model(batch), dim=1)
        for row, i in enumerate(valid):
            outcomes[i] = self._decide_from_probs([float(v) for v in probs[row].tolist()])
        return outcomes

    def _decide_from_probs(self, probs: list[float]) -> ClassifierOutcome:
        """Decide from the full softmax row; see `ClassifierOutcome`."""
        order = sorted(range(len(probs)), key=lambda k: probs[k], reverse=True)
        top_idx = order[0]
        top_prob = probs[top_idx]
        margin = top_prob - (probs[order[1]] if len(order) > 1 else 0.0)
        named = tuple(zip(self._class_names, probs, strict=True))
        top_name = self._class_names[top_idx]
        if top_name == BACKGROUND_CLASS or top_prob < self._config.background_rejection_threshold:
            return ClassifierOutcome("background", None, top_prob, named, margin)
        # Validate the predicted class name is a valid VisualClass value from
        # contracts._base.  A model checkpoint that was trained with extra class
        # names not in the contract set (or a misspelled class name) is treated
        # the same as background: rejected, not propagated as an invalid string
        # into VideoDetection.visual_class.
        if top_name not in _VALID_VISUAL_CLASSES:
            return ClassifierOutcome("background", None, top_prob, named, margin)
        if margin < self._config.min_class_margin:
            # A real class won, but not clearly: keep the target, withhold the name.
            return ClassifierOutcome("ambiguous", None, top_prob, named, margin)
        return ClassifierOutcome(  # type: ignore[arg-type]
            "classified", top_name, top_prob, named, margin
        )


def train_classifier(
    data_dir: str | Path,
    *,
    config: ClassifierConfig | None = None,
    epochs: int = 5,
    batch_size: int = 16,
    val_fraction: float = 0.2,
    rng: np.random.Generator,
    output_path: str | Path,
) -> dict:
    """Train the visual classifier from an `ImageFolder`-style directory tree.

    `data_dir` must contain one subfolder per class, including `background`
    (e.g. `data_dir/drone/*.png`, `data_dir/background/*.png`, ...). This is
    the shape `data-curator`'s combined Halmstad + `video_set.md` dataset is
    expected to land in (ADR-005 Section 5); `make_synthetic_crop_dataset`
    below builds a placeholder in the same shape for testing now.

    `rng` controls the train/validation split (shared-rules.md rule 5: no
    global seeding). Saves `{"state_dict": ..., "class_names": [...]}` to
    `output_path` and returns a metrics dict with final train/val accuracy.
    """
    torch, nn, torchvision = _lazy_import_torch()
    from torch.utils.data import DataLoader, Subset

    cfg = config or ClassifierConfig()
    data_dir = Path(data_dir)

    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize((cfg.input_size_px, cfg.input_size_px)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    dataset = torchvision.datasets.ImageFolder(str(data_dir), transform=transform)
    class_names = dataset.classes
    if BACKGROUND_CLASS not in class_names:
        raise ValueError(
            f"'{data_dir}' has no '{BACKGROUND_CLASS}' subfolder; the classifier needs a "
            "background/rejection class (ADR-005 Section 3)."
        )

    n = len(dataset)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_set = Subset(dataset, train_idx.tolist())
    val_set = Subset(dataset, val_idx.tolist())
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = build_model(len(class_names), backbone=cfg.backbone, pretrained=True)
    model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    for _epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(cfg.device), labels.to(cfg.device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    def _accuracy(loader) -> float:
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(cfg.device), labels.to(cfg.device)
                preds = model(images).argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += labels.size(0)
        return correct / total if total else 0.0

    train_acc = _accuracy(train_loader)
    val_acc = _accuracy(val_loader)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "class_names": class_names}, output_path)

    metrics = {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "class_names": class_names,
    }
    metrics_path = output_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def make_synthetic_crop_dataset(
    root: str | Path, rng: np.random.Generator, n_per_class: int = 8, size: int = 96
) -> None:
    """Build a tiny, clearly-synthetic placeholder crop dataset for smoke
    testing `train_classifier`/`VisualClassifier` before real data lands.

    [A] This is drawn shapes (rectangles, crosses, X marks, V marks) on noisy
    backgrounds, not real imagery. It must never be used to report a
    validation accuracy number -- the CLAUDE.md rule on self-described
    synthetic "aerial" sets ("smoke tests only, never validation") applies
    here by the same logic, even though this placeholder is in-house rather
    than a downloaded set.
    """
    import cv2

    root = Path(root)
    classes = (*TARGET_CLASSES, BACKGROUND_CLASS)
    for cls in classes:
        out_dir = root / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = _draw_synthetic_crop(cls, size, rng)
            cv2.imwrite(str(out_dir / f"{cls}_{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _draw_synthetic_crop(cls: str, size: int, rng: np.random.Generator) -> np.ndarray:
    import cv2

    bg = int(rng.integers(150, 220))
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    noise = rng.normal(0, 8, size=(size, size, 3))
    img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    cx, cy = size // 2, size // 2
    color = (30, 30, 30)
    if cls == "airplane":
        cv2.line(img, (cx - size // 3, cy), (cx + size // 3, cy), color, 2)
        cv2.line(img, (cx, cy - size // 6), (cx, cy + size // 6), color, 2)
    elif cls == "helicopter":
        cv2.line(img, (cx - size // 3, cy), (cx + size // 3, cy), color, 2)
        cv2.line(img, (cx - size // 6, cy - size // 3), (cx - size // 6, cy + size // 3), color, 2)
    elif cls == "drone":
        cv2.line(img, (cx - size // 6, cy - size // 6), (cx + size // 6, cy + size // 6), color, 2)
        cv2.line(img, (cx - size // 6, cy + size // 6), (cx + size // 6, cy - size // 6), color, 2)
    elif cls == "bird":
        cv2.line(img, (cx - size // 6, cy - size // 8), (cx, cy + size // 8), color, 2)
        cv2.line(img, (cx, cy + size // 8), (cx + size // 6, cy - size // 8), color, 2)
    # "background": no shape drawn, just the noisy sky-coloured patch.
    return img
