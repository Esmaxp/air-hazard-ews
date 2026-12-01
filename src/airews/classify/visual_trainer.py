"""Train and evaluate the RGB visual classifier on the Halmstad+cloud dataset (T-5-04).

This module lives in ``src/airews/classify/`` (ownership: classifier-ml).
It uses the data loader from ``src/airews/data/visual_dataset`` (ownership:
data-curator) and produces weights compatible with the inference wrapper in
``src/airews/video/classifier.py`` (ownership: signal-processing).

Architecture: transfer-learning MobileNetV2 or ResNet18 from torchvision
(no Ultralytics, ever). 5 classes: airplane, helicopter, drone, bird,
background. The final model maps the first 4 to contracts ``VisualClass``
values; background means "reject this detection".

Assumptions:
- [A] ImageNet mean/std normalization (matching pretrained torchvision backbones).
- [A] Input size 96x96 px (matching ``ClassifierConfig.input_size_px`` default).
- [A] Training augmentation: random horizontal flip, random rotation +-15 deg,
  color jitter. Val/test: resize only.
- [A] Class weighting: inverse frequency, capped at 10x to avoid instability.
- [A] Early stopping patience 5 epochs on val loss.
- [A] Crops loaded into memory (all splits combined are < 2 GB at 96x96).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CLASS_NAMES: tuple[str, ...] = ("airplane", "background", "bird", "drone", "helicopter")
"""Sorted alphabetically for deterministic index assignment."""


@dataclass(frozen=True)
class TrainConfig:
    """All tuneable knobs for one training run."""

    seed: int = 42
    backbone: str = "mobilenet_v2"  # "mobilenet_v2" | "resnet18"
    input_size_px: int = 96
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 20
    patience: int = 5  # early-stopping patience on val loss
    freeze_backbone_epochs: int = 2  # train only the head for this many epochs first
    num_workers: int = 0  # Windows: 0 avoids multiprocessing issues
    frame_step: int = 5
    halmstad_negatives_per_frame: int = 1
    background_crops_per_frame: int = 2
    device: str = "cpu"
    class_weight_cap: float = 10.0  # max inverse-frequency weight

    def config_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@dataclass
class CropItem:
    image: np.ndarray  # (H, W, 3) uint8 RGB
    label: str
    video_id: str
    frame_idx: int


def load_crops(
    split: str,
    config: TrainConfig,
    *,
    data_root: str | Path | None = None,
) -> list[CropItem]:
    """Load all crops for one split into memory."""
    from airews.data.visual_dataset import iter_split_samples

    rng = np.random.default_rng(config.seed + hash(split) % (2**31))
    items: list[CropItem] = []
    for s in iter_split_samples(
        split,
        rng,
        data_root=data_root,
        frame_step=config.frame_step,
        background_crops_per_frame=config.background_crops_per_frame,
        halmstad_negatives_per_frame=config.halmstad_negatives_per_frame,
    ):
        items.append(CropItem(
            image=s.image,
            label=s.label,
            video_id=s.video_id,
            frame_idx=s.frame_idx,
        ))
    return items


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

def _build_transforms(input_size: int, augment: bool):
    """Return a torchvision transform pipeline."""
    import torchvision.transforms as T

    if augment:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((input_size, input_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return T.Compose([
        T.ToPILImage(),
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class CropDataset:
    """Wraps a list of CropItem into a PyTorch-compatible map-style dataset."""

    def __init__(self, items: list[CropItem], class_names: tuple[str, ...], transform):
        self.items = items
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import torch

        item = self.items[idx]
        img = self.transform(item.image)
        label = torch.tensor(self.class_to_idx[item.label], dtype=torch.long)
        return img, label


# ---------------------------------------------------------------------------
# Model building (reuses video/classifier.py's build_model)
# ---------------------------------------------------------------------------

def build_model(num_classes: int, backbone: str = "mobilenet_v2", pretrained: bool = True):
    """Build a torchvision transfer-learning classifier."""
    import torch.nn as nn
    import torchvision.models as models

    if backbone == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown backbone '{backbone}'")
    return model


def _freeze_backbone(model, backbone: str):
    """Freeze all parameters except the final classifier head."""
    if backbone == "mobilenet_v2":
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
    elif backbone == "resnet18":
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False


def _unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


# ---------------------------------------------------------------------------
# Compute class weights
# ---------------------------------------------------------------------------

def compute_class_weights(items: list[CropItem], class_names: tuple[str, ...],
                          cap: float = 10.0) -> list[float]:
    """Inverse-frequency weights, capped at `cap`."""
    counts = Counter(item.label for item in items)
    n = len(items)
    weights = []
    for c in class_names:
        freq = counts.get(c, 1) / n
        w = min(1.0 / (freq * len(class_names)), cap)
        weights.append(w)
    return weights


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    """All outputs of one training run."""

    config: TrainConfig
    config_hash: str
    git_commit: str
    experiment_id: str
    class_names: tuple[str, ...]
    best_epoch: int
    train_losses: list[float]
    val_losses: list[float]
    val_metrics: dict[str, Any]
    train_counts: dict[str, int]
    val_counts: dict[str, int]
    weights_path: str
    cpu_latency_ms: float
    trivial_baseline: dict[str, Any] = field(default_factory=dict)


def _get_git_commit() -> str:
    import subprocess
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def train(
    config: TrainConfig,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path = "models",
    experiment_id: str = "E-visual-v1",
    train_items: list[CropItem] | None = None,
    val_items: list[CropItem] | None = None,
) -> TrainResult:
    """Full training run: load data, train, evaluate, save weights.

    If ``train_items`` and ``val_items`` are provided, data loading is skipped
    (useful when the caller already loaded them for multiple models).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)  # noqa: NPY002 - as-is for E-visual-v1 reproducibility
    git_commit = _get_git_commit()
    cfg_hash = config.config_hash()

    if train_items is None:
        logger.info("Loading training crops (frame_step=%d)...", config.frame_step)
        train_items = load_crops("train", config, data_root=data_root)
    if val_items is None:
        logger.info("Loading validation crops...")
        val_items = load_crops("val", config, data_root=data_root)

    train_counts = Counter(item.label for item in train_items)
    val_counts = Counter(item.label for item in val_items)
    logger.info("Train: %d crops %s", len(train_items), dict(train_counts))
    logger.info("Val:   %d crops %s", len(val_items), dict(val_counts))

    # Build datasets
    train_transform = _build_transforms(config.input_size_px, augment=True)
    val_transform = _build_transforms(config.input_size_px, augment=False)
    train_ds = CropDataset(train_items, CLASS_NAMES, train_transform)
    val_ds = CropDataset(val_items, CLASS_NAMES, val_transform)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              num_workers=config.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers)

    # Class weights
    weights = compute_class_weights(train_items, CLASS_NAMES, config.class_weight_cap)
    logger.info("Class weights: %s",
                {c: f"{w:.2f}" for c, w in zip(CLASS_NAMES, weights, strict=True)})
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=config.device)

    # Model
    model = build_model(len(CLASS_NAMES), config.backbone, pretrained=True)
    model.to(config.device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                 weight_decay=config.weight_decay)

    # Training
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    train_losses: list[float] = []
    val_losses: list[float] = []
    patience_counter = 0

    for epoch in range(config.epochs):
        # Freeze backbone for the first N epochs
        if epoch < config.freeze_backbone_epochs:
            _freeze_backbone(model, config.backbone)
        elif epoch == config.freeze_backbone_epochs:
            _unfreeze_all(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.lr * 0.1,
                                         weight_decay=config.weight_decay)

        # Train
        model.train()
        running_loss = 0.0
        n_batches = 0
        for images, labels in train_loader:
            images = images.to(config.device)
            labels = labels.to(config.device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        train_loss = running_loss / max(n_batches, 1)
        train_losses.append(train_loss)

        # Validate
        model.eval()
        running_vloss = 0.0
        n_vbatches = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(config.device)
                labels = labels.to(config.device)
                logits = model(images)
                vloss = criterion(logits, labels)
                running_vloss += vloss.item()
                n_vbatches += 1
        val_loss = running_vloss / max(n_vbatches, 1)
        val_losses.append(val_loss)

        logger.info("Epoch %02d: train_loss=%.4f val_loss=%.4f", epoch + 1, train_loss, val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch + 1, config.patience)
                break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Evaluate on val
    val_metrics = evaluate(model, val_loader, CLASS_NAMES, config.device)

    # Trivial baseline: always predict the majority class
    trivial = trivial_baseline_metrics(val_items, CLASS_NAMES)

    # CPU latency
    latency = measure_cpu_latency(model, config.input_size_px)

    # Save checkpoint
    weights_path = output_dir / "visual_classifier.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "config": asdict(config),
        "config_hash": cfg_hash,
        "git_commit": git_commit,
        "experiment_id": experiment_id,
        "best_epoch": best_epoch + 1,
        "val_metrics": val_metrics,
    }, weights_path)
    logger.info("Saved weights to %s", weights_path)

    # Save metrics JSON
    result = TrainResult(
        config=config,
        config_hash=cfg_hash,
        git_commit=git_commit,
        experiment_id=experiment_id,
        class_names=CLASS_NAMES,
        best_epoch=best_epoch + 1,
        train_losses=train_losses,
        val_losses=val_losses,
        val_metrics=val_metrics,
        train_counts=dict(train_counts),
        val_counts=dict(val_counts),
        weights_path=str(weights_path),
        cpu_latency_ms=latency,
        trivial_baseline=trivial,
    )
    metrics_path = output_dir / "visual_classifier.metrics.json"
    _save_metrics(result, metrics_path)
    logger.info("Saved metrics to %s", metrics_path)

    return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, loader, class_names: tuple[str, ...], device: str) -> dict[str, Any]:
    """Compute confusion matrix and per-class precision/recall/F1."""
    import torch

    all_preds: list[int] = []
    all_labels: list[int] = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    n_classes = len(class_names)
    cm = [[0] * n_classes for _ in range(n_classes)]
    for true, pred in zip(all_labels, all_preds, strict=True):
        cm[true][pred] += 1

    # Per-class metrics
    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n_classes)) - tp
        fn = sum(cm[i][j] for j in range(n_classes)) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(cm[i])
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    # Overall metrics
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(n_classes))
    accuracy = correct / total if total > 0 else 0.0

    # Macro averages
    macro_precision = sum(v["precision"] for v in per_class.values()) / n_classes
    macro_recall = sum(v["recall"] for v in per_class.values()) / n_classes
    macro_f1 = sum(v["f1"] for v in per_class.values()) / n_classes

    # Balanced accuracy = mean per-class recall
    balanced_accuracy = macro_recall

    return {
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_labels": list(class_names),
        "n_total": total,
    }


def trivial_baseline_metrics(val_items: list[CropItem], class_names: tuple[str, ...]) -> dict:
    """Always-predict-majority-class baseline."""
    counts = Counter(item.label for item in val_items)
    majority_class = counts.most_common(1)[0][0]
    n = len(val_items)

    correct = counts[majority_class]
    accuracy = correct / n if n > 0 else 0.0

    per_class: dict[str, dict[str, float]] = {}
    for name in class_names:
        true_count = counts.get(name, 0)
        if name == majority_class:
            tp = true_count
            fp = n - true_count
            fn = 0
        else:
            tp = 0
            fp = 0
            fn = true_count
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": true_count,
        }

    n_classes = len(class_names)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / n_classes

    return {
        "strategy": f"always predict '{majority_class}'",
        "majority_class": majority_class,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def measure_cpu_latency(model, input_size: int, n_warmup: int = 10, n_measure: int = 50) -> float:
    """Return mean CPU inference latency per crop in milliseconds."""
    import torch

    model = model.cpu()
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)

    # Measure
    times: list[float] = []
    with torch.no_grad():
        for _ in range(n_measure):
            t0 = time.perf_counter()
            model(dummy)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

    return round(float(np.mean(times)), 2)


# ---------------------------------------------------------------------------
# Handcrafted baseline (aspect ratio + color histogram + SVM)
# ---------------------------------------------------------------------------

def handcrafted_features(image: np.ndarray) -> np.ndarray:
    """Extract simple handcrafted features from an RGB crop.

    Features (68-dim):
    - Aspect ratio of the original crop (1 dim)
    - Mean and std of each RGB channel (6 dims)
    - Normalized color histogram per channel, 16 bins each (48 dims)
    - Hu moments (7 dims) on the grayscale
    - Fraction of dark pixels (threshold 60) (1 dim)
    - Fraction of bright pixels (threshold 200) (1 dim)
    - Edge density via Canny (1 dim)
    - Texture: Laplacian variance (1 dim)
    - Mean saturation from HSV (1 dim)
    - Mean hue from HSV (1 dim)
    """
    import cv2

    h, w = image.shape[:2]
    aspect = w / max(h, 1)

    # Channel stats
    means = image.mean(axis=(0, 1)) / 255.0
    stds = image.std(axis=(0, 1)) / 255.0

    # Color histograms
    hists = []
    for c in range(3):
        hist = cv2.calcHist([image], [c], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        hists.append(hist)

    # Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Hu moments
    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments).flatten()
    # Log-transform for better scale
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    # Dark/bright pixel fractions
    dark_frac = (gray < 60).sum() / max(gray.size, 1)
    bright_frac = (gray > 200).sum() / max(gray.size, 1)

    # Edge density
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.sum() / (255.0 * max(gray.size, 1))

    # Texture: Laplacian variance
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0

    # HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mean_hue = hsv[:, :, 0].mean() / 180.0
    mean_sat = hsv[:, :, 1].mean() / 255.0

    return np.concatenate([
        [aspect],
        means, stds,
        *hists,
        hu,
        [dark_frac, bright_frac, edge_density, lap_var, mean_hue, mean_sat],
    ]).astype(np.float32)


def train_handcrafted_baseline(
    train_items: list[CropItem],
    val_items: list[CropItem],
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Train an SVM on handcrafted features and evaluate on val."""
    import cv2
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    logger.info("Extracting handcrafted features for %d train crops...", len(train_items))

    # Resize all to 96x96 for consistent features
    def _resize(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (96, 96), interpolation=cv2.INTER_LINEAR)

    class_to_idx = {c: i for i, c in enumerate(class_names)}

    X_train = np.array([handcrafted_features(_resize(item.image)) for item in train_items])
    y_train = np.array([class_to_idx[item.label] for item in train_items])

    logger.info("Extracting handcrafted features for %d val crops...", len(val_items))
    X_val = np.array([handcrafted_features(_resize(item.image)) for item in val_items])
    y_val = np.array([class_to_idx[item.label] for item in val_items])

    # Replace NaN/inf
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=1e6, neginf=-1e6)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    logger.info("Training SVM (class_weight='balanced')...")
    svm = SVC(kernel="rbf", class_weight="balanced", C=10.0, gamma="scale",
              random_state=42, max_iter=5000)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_val)

    # Confusion matrix
    n_classes = len(class_names)
    cm = [[0] * n_classes for _ in range(n_classes)]
    for true, pred in zip(y_val, y_pred, strict=True):
        cm[true][pred] += 1

    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n_classes)) - tp
        fn = sum(cm[i][j] for j in range(n_classes)) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(cm[i])
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    total = len(y_val)
    correct = int((y_pred == y_val).sum())
    accuracy = correct / total if total > 0 else 0.0
    macro_f1 = sum(v["f1"] for v in per_class.values()) / n_classes
    balanced_acc = sum(v["recall"] for v in per_class.values()) / n_classes

    return {
        "strategy": "handcrafted features (68-dim) + RBF SVM (balanced)",
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_labels": list(class_names),
        "n_total": total,
    }


# ---------------------------------------------------------------------------
# Label-shuffle control
# ---------------------------------------------------------------------------

def label_shuffle_control(
    train_items: list[CropItem],
    val_items: list[CropItem],
    config: TrainConfig,
    *,
    output_dir: str | Path = "models",
) -> dict[str, Any]:
    """Train with randomly shuffled labels; should achieve near-chance accuracy."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    rng = np.random.default_rng(config.seed + 999)
    shuffled_train = []
    all_labels = [item.label for item in train_items]
    rng.shuffle(all_labels)
    for item, lbl in zip(train_items, all_labels, strict=True):
        shuffled_train.append(CropItem(image=item.image, label=lbl,
                                       video_id=item.video_id, frame_idx=item.frame_idx))

    # Train for fewer epochs
    train_transform = _build_transforms(config.input_size_px, augment=True)
    val_transform = _build_transforms(config.input_size_px, augment=False)
    train_ds = CropDataset(shuffled_train, CLASS_NAMES, train_transform)
    val_ds = CropDataset(val_items, CLASS_NAMES, val_transform)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers)

    torch.manual_seed(config.seed + 999)
    model = build_model(len(CLASS_NAMES), config.backbone, pretrained=True)
    model.to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    for _epoch in range(min(5, config.epochs)):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(config.device), labels.to(config.device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    val_metrics = evaluate(model, val_loader, CLASS_NAMES, config.device)
    chance = 1.0 / len(CLASS_NAMES)

    return {
        "strategy": "label-shuffle control (5 epochs, shuffled train labels)",
        "val_accuracy": val_metrics["accuracy"],
        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "chance_level": round(chance, 4),
        "per_class": val_metrics["per_class"],
    }


# ---------------------------------------------------------------------------
# Save/format
# ---------------------------------------------------------------------------

def _save_metrics(result: TrainResult, path: Path):
    out = {
        "experiment_id": result.experiment_id,
        "config_hash": result.config_hash,
        "git_commit": result.git_commit,
        "seed": result.config.seed,
        "backbone": result.config.backbone,
        "best_epoch": result.best_epoch,
        "cpu_latency_ms": result.cpu_latency_ms,
        "train_counts": result.train_counts,
        "val_counts": result.val_counts,
        "val_metrics": result.val_metrics,
        "trivial_baseline": result.trivial_baseline,
        "train_losses": [round(x, 4) for x in result.train_losses],
        "val_losses": [round(x, 4) for x in result.val_losses],
    }
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def format_report(result: TrainResult, handcrafted: dict | None = None,
                  shuffle_ctrl: dict | None = None) -> str:
    """Format a human-readable experiment report."""
    lines = []
    lines.append("=== Visual Classifier Training Report ===")
    lines.append(f"Experiment ID: {result.experiment_id}")
    lines.append(f"Config hash:   {result.config_hash}")
    lines.append(f"Git commit:    {result.git_commit}")
    lines.append(f"Backbone:      {result.config.backbone}")
    lines.append(f"Best epoch:    {result.best_epoch}/{result.config.epochs}")
    lines.append(f"CPU latency:   {result.cpu_latency_ms} ms/crop")
    lines.append("")

    # Data counts
    lines.append("--- Data Counts ---")
    lines.append(f"Train: {sum(result.train_counts.values())} crops {result.train_counts}")
    lines.append(f"Val:   {sum(result.val_counts.values())} crops {result.val_counts}")
    lines.append("")

    # CNN val metrics
    lines.append("--- CNN (MobileNetV2) Val Metrics ---")
    vm = result.val_metrics
    lines.append(f"Accuracy:          {vm['accuracy']:.4f}")
    lines.append(f"Balanced accuracy: {vm['balanced_accuracy']:.4f}")
    lines.append(f"Macro F1:          {vm['macro_f1']:.4f}")
    lines.append("")
    lines.append(f"{'Class':<14} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Support':>8}")
    lines.append("-" * 44)
    for name in result.class_names:
        pc = vm["per_class"][name]
        lines.append(f"{name:<14} {pc['precision']:6.4f} {pc['recall']:6.4f} "
                     f"{pc['f1']:6.4f} {pc['support']:8d}")
    lines.append("")

    # Confusion matrix
    lines.append("--- Confusion Matrix (rows=true, cols=pred) ---")
    header = f"{'':>14} " + " ".join(f"{c[:5]:>7}" for c in result.class_names)
    lines.append(header)
    for i, name in enumerate(result.class_names):
        row = " ".join(f"{vm['confusion_matrix'][i][j]:7d}" for j in range(len(result.class_names)))
        lines.append(f"{name:>14} {row}")
    lines.append("")

    # Trivial baseline
    tb = result.trivial_baseline
    lines.append("--- Trivial Baseline ---")
    lines.append(f"Strategy:  {tb['strategy']}")
    lines.append(f"Accuracy:  {tb['accuracy']:.4f}")
    lines.append(f"Macro F1:  {tb['macro_f1']:.4f}")
    lines.append("")

    # Handcrafted baseline
    if handcrafted:
        lines.append("--- Handcrafted Feature Baseline (SVM) ---")
        lines.append(f"Strategy:          {handcrafted['strategy']}")
        lines.append(f"Accuracy:          {handcrafted['accuracy']:.4f}")
        lines.append(f"Balanced accuracy: {handcrafted['balanced_accuracy']:.4f}")
        lines.append(f"Macro F1:          {handcrafted['macro_f1']:.4f}")
        lines.append("")
        lines.append(f"{'Class':<14} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Support':>8}")
        lines.append("-" * 44)
        for name in result.class_names:
            pc = handcrafted["per_class"][name]
            lines.append(f"{name:<14} {pc['precision']:6.4f} {pc['recall']:6.4f} "
                         f"{pc['f1']:6.4f} {pc['support']:8d}")
        lines.append("")

    # Label-shuffle control
    if shuffle_ctrl:
        lines.append("--- Label-Shuffle Control ---")
        lines.append(f"Val accuracy:          {shuffle_ctrl['val_accuracy']:.4f}")
        lines.append(f"Val balanced accuracy: {shuffle_ctrl['val_balanced_accuracy']:.4f}")
        lines.append(f"Val macro F1:          {shuffle_ctrl['val_macro_f1']:.4f}")
        lines.append(f"Chance level:          {shuffle_ctrl['chance_level']:.4f}")
        lines.append("")

    # Verdict
    lines.append("--- Verdict ---")
    cnn_macro_f1 = vm["macro_f1"]
    trivial_f1 = tb["macro_f1"]
    if cnn_macro_f1 > trivial_f1:
        lines.append(f"CNN macro-F1 ({cnn_macro_f1:.4f}) > trivial "
                     f"baseline ({trivial_f1:.4f}): PASS")
    else:
        lines.append(f"CNN macro-F1 ({cnn_macro_f1:.4f}) <= trivial "
                     f"baseline ({trivial_f1:.4f}): FAIL")
        lines.append("Kill criterion met: ship with classification disabled (ADR-005 s6).")

    if handcrafted:
        hc_f1 = handcrafted["macro_f1"]
        lines.append(f"CNN macro-F1 ({cnn_macro_f1:.4f}) vs handcrafted ({hc_f1:.4f}): "
                     f"{'CNN wins' if cnn_macro_f1 > hc_f1 else 'Handcrafted wins'}")

    if shuffle_ctrl:
        lines.append(f"Label-shuffle accuracy ({shuffle_ctrl['val_accuracy']:.4f}) "
                     f"vs chance ({shuffle_ctrl['chance_level']:.4f}): "
                     f"{'near chance (expected)' if shuffle_ctrl['val_accuracy'] < 0.35
                        else 'above chance (unexpected)'}")

    return "\n".join(lines)
