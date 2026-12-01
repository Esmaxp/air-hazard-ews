"""v2 recipe for the RGB visual classifier (task T-6-21).

Why a v2: `E-visual-v1` (`visual_trainer.py`) was trained on Halmstad crops
only and does not transfer -- on dev clip `4457089` the front end boxes real
birds but the classifier calls most of them "helicopter". Two hypotheses are
tested here, each measurable on its own: **more varied data** (AOD-4, added by
T-6-20) and **a stronger recipe** (this module).

Everything in `visual_trainer.py` that is recipe-independent is reused
unchanged: `CLASS_NAMES`, `build_model`, `evaluate`, `trivial_baseline_metrics`,
`handcrafted_features`, `train_handcrafted_baseline`, `measure_cpu_latency`.
The checkpoint format is unchanged too, so `src/airews/video/classifier.py`
(owned by `signal-processing`) loads a v2 checkpoint with no code change as
long as `input_size_px` matches `ClassifierConfig.input_size_px`.

What is new, as separately switchable knobs so each can be ablated:

* `sources`: Halmstad only / AOD-4 only / both.
* `aug`: `"v1"` (flip + 15 deg rotation + mild jitter), `"strong"`
  (`RandomResizedCrop`, 20 deg rotation, strong jitter, `RandomGrayscale`,
  Gaussian blur, slight perspective, random erasing) or `"strong_silhouette"`
  (`"strong"` + `SilhouetteOnSky`).
* `balance`: inverse-frequency class weights (v1), a class-balanced sampler,
  or neither.
* `schedule`: v1's two-phase step (head-only, then x0.1 on everything) or
  cosine annealing with a head-only warmup.
* `select_on`: val loss (v1) or val macro-F1.
* `input_size_px`, `backbone`, `label_smoothing`.

Assumptions:
- [A] Pixels always come from the T-6-21 crop cache
  (`visual_data_v2.build_crop_cache`, 128 px squares), never from the archives
  directly, so every run and every ablation sees identical input pixels.
- [A] `torch.manual_seed(config.seed)` seeds the augmentation and the shuffle
  (`num_workers=0`, so there is one RNG stream). This is the one place the
  project's "no global seeds" rule is relaxed, as in v1: torchvision's
  transforms have no generator argument. The seed is logged in the checkpoint
  and the metrics JSON.
- [A] ImageNet mean/std normalization, matching the pretrained backbones and
  `airews.video.classifier._preprocess`.
- [A] `SilhouetteOnSky` models the observed failure mode directly: sky pixels
  (above a random luminance quantile) are pushed towards white and target
  pixels towards black, then blended back with the original. It is an
  *approximation* of backlit footage, not a physical model.
- [A] Class weights keep v1's cap of 10x inverse frequency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from airews.classify.visual_data_v2 import (
    SOURCES,
    CropRecord,
    cache_to_items,
)
from airews.classify.visual_trainer import (
    CLASS_NAMES,
    CropDataset,
    CropItem,
    _get_git_commit,
    build_model,
    compute_class_weights,
    evaluate,
    measure_cpu_latency,
)

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

AUG_CHOICES = ("v1", "strong", "strong_silhouette")
BALANCE_CHOICES = ("class_weights", "sampler", "none")
SCHEDULE_CHOICES = ("v1_step", "cosine")
SELECT_CHOICES = ("val_loss", "val_macro_f1")
SOURCE_CHOICES = ("both", "halmstad", "aod4")

#: Fixed seed of the ablation-stage validation subsample, so every ablation is
#: scored on exactly the same crops whatever its own training seed is. [A]
VAL_SUBSAMPLE_SEED = 12345


@dataclass(frozen=True)
class V2Config:
    """All tuneable knobs of one v2 run (hashed into `config_hash`)."""

    seed: int = 42
    backbone: str = "mobilenet_v2"  # "mobilenet_v2" | "resnet18"
    input_size_px: int = 96
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 8
    patience: int = 3
    freeze_backbone_epochs: int = 1
    label_smoothing: float = 0.05
    aug: str = "strong_silhouette"
    balance: str = "class_weights"
    schedule: str = "cosine"
    select_on: str = "val_macro_f1"
    sources: str = "both"
    train_subsample: int | None = None
    #: Label-shuffle control (mandatory per docs/knowledge/classifier-ml.md):
    #: permute the training labels, expect chance-level balanced accuracy.
    shuffle_labels: bool = False
    class_weight_cap: float = 10.0
    # Provenance of the input pixels, hashed so an ablation cannot silently
    # compare runs built on different caches.
    halmstad_frame_step: int = 10
    cache_side_px: int = 128
    device: str = "cpu"
    num_workers: int = 0

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("aug", self.aug, AUG_CHOICES),
            ("balance", self.balance, BALANCE_CHOICES),
            ("schedule", self.schedule, SCHEDULE_CHOICES),
            ("select_on", self.select_on, SELECT_CHOICES),
            ("sources", self.sources, SOURCE_CHOICES),
        ):
            if value not in allowed:
                raise ValueError(f"{name}={value!r} not in {allowed}")
        if self.input_size_px > self.cache_side_px:
            raise ValueError(
                f"input_size_px={self.input_size_px} exceeds the crop cache side "
                f"{self.cache_side_px}: the cache cannot supply those pixels"
            )

    def config_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# ------------------------------------------------------------- augmentation
class SilhouetteOnSky:
    """Backlit-silhouette augmentation on a float tensor in [0, 1].

    The motivating failure (T-6-21): real birds filmed against a bright sky
    are dark, almost textureless silhouettes; Halmstad has few such crops, so
    the v1 model sends them to "helicopter". This transform turns a normal
    crop into (a blend towards) that appearance:

    1. partial desaturation towards luminance;
    2. a luminance quantile `q` splits the crop into "sky" (>= the quantile)
       and "target" (below it);
    3. sky goes to `sky_val` (near white), target to `dark_val` (near black);
    4. the result is blended back with the original with weight `blend`.

    `q`, `sky_val`, `dark_val` and `blend` are drawn per call from the ranges
    below ([A], no physical model), and the transform fires with probability
    `p`. Applied **before** normalization.

    [A] `q_range` is (0.15, 0.45) because the training crop is a square of side
    1.5 x the box, so the target covers roughly 15-45% of its pixels; a higher
    quantile would darken part of the sky instead of the target. The split uses
    `>=` so that a crop of almost constant sky luminance (the common case)
    keeps its sky as sky rather than flipping wholesale to black.
    """

    def __init__(
        self,
        p: float = 0.25,
        q_range: tuple[float, float] = (0.15, 0.45),
        sky_range: tuple[float, float] = (0.80, 1.0),
        dark_range: tuple[float, float] = (0.0, 0.25),
        blend_range: tuple[float, float] = (0.4, 0.95),
        desat_range: tuple[float, float] = (0.4, 1.0),
    ) -> None:
        self.p = p
        self.q_range = q_range
        self.sky_range = sky_range
        self.dark_range = dark_range
        self.blend_range = blend_range
        self.desat_range = desat_range

    @staticmethod
    def _u(lo: float, hi: float) -> float:
        import torch

        return float(lo + (hi - lo) * torch.rand(1).item())

    def __call__(self, img):
        import torch

        if torch.rand(1).item() >= self.p:
            return img
        lum = img.mean(dim=0, keepdim=True)
        a = self._u(*self.desat_range)
        img = (1.0 - a) * img + a * lum.expand_as(img)
        q = self._u(*self.q_range)
        thr = torch.quantile(lum.flatten(), q)
        hard = torch.where(
            lum >= thr,
            torch.full_like(lum, self._u(*self.sky_range)),
            torch.full_like(lum, self._u(*self.dark_range)),
        ).expand_as(img)
        b = self._u(*self.blend_range)
        return ((1.0 - b) * img + b * hard).clamp_(0.0, 1.0)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SilhouetteOnSky(p={self.p})"


def metrics_from_pairs(
    all_labels: list[int], all_preds: list[int], class_names: tuple[str, ...]
) -> dict[str, Any]:
    """Same metrics dict as `visual_trainer.evaluate`, from stored predictions.

    Needed so one validation pass yields both the loss and the metrics; two
    passes over the val split dominated the epoch time on CPU.
    `tests/unit/test_classify_visual_v2.py` asserts this agrees with
    `evaluate` exactly.
    """
    n = len(class_names)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(all_labels, all_preds, strict=True):
        cm[t][p] += 1
    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n)) - tp
        fn = sum(cm[i][j] for j in range(n)) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(cm[i]),
        }
    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(n))
    macro_recall = sum(v["recall"] for v in per_class.values()) / n
    return {
        "accuracy": round(correct / total if total else 0.0, 4),
        "balanced_accuracy": round(macro_recall, 4),
        "macro_precision": round(sum(v["precision"] for v in per_class.values()) / n, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(sum(v["f1"] for v in per_class.values()) / n, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_labels": list(class_names),
        "n_total": total,
    }


def validate_once(model, loader, criterion, device: str) -> tuple[float, dict[str, Any]]:
    """One pass over a loader: mean loss and the full metrics dict."""
    import torch

    model.eval()
    total_loss, nb = 0.0, 0
    labels_all: list[int] = []
    preds_all: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            nb += 1
            preds_all.extend(logits.argmax(dim=1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
    return total_loss / max(nb, 1), metrics_from_pairs(labels_all, preds_all, CLASS_NAMES)


def build_v2_transforms(input_size: int, *, aug: str, train: bool):
    """Transform pipeline for one split. `aug` is ignored when `train=False`."""
    import torchvision.transforms as T

    norm = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if not train:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((input_size, input_size)),
            T.ToTensor(),
            norm,
        ])
    if aug == "v1":
        return T.Compose([
            T.ToPILImage(),
            T.Resize((input_size, input_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            T.ToTensor(),
            norm,
        ])
    steps = [
        T.ToPILImage(),
        T.RandomResizedCrop(
            (input_size, input_size), scale=(0.35, 1.0), ratio=(0.75, 1.333),
            antialias=True,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.RandomRotation(20)], p=0.5),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
        T.RandomGrayscale(p=0.15),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.3, 2.0))], p=0.3),
        T.RandomPerspective(distortion_scale=0.2, p=0.25),
        T.ToTensor(),
    ]
    if aug == "strong_silhouette":
        steps.append(SilhouetteOnSky(p=0.25))
    steps.append(norm)
    steps.append(T.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return T.Compose(steps)


# -------------------------------------------------------------- data helpers
def select_indices(
    records: list[CropRecord], config: V2Config, rng: np.random.Generator
) -> list[int]:
    """Indices of the cached crops one config trains on.

    `sources="halmstad"` keeps Halmstad crops only; `"aod4"` keeps AOD-4 crops
    **plus Halmstad's background crops**, because AOD-4 has no background
    class at all and a 4-class model could not be compared with the others.
    `train_subsample` then takes a (source, label)-stratified subsample.
    """
    from airews.classify.visual_data_v2 import SOURCE_AOD4, SOURCE_HALMSTAD, stratified_subsample

    if config.sources == "both":
        idx = list(range(len(records)))
    elif config.sources == "halmstad":
        idx = [i for i, r in enumerate(records) if r.source == SOURCE_HALMSTAD]
    else:
        idx = [
            i for i, r in enumerate(records)
            if r.source == SOURCE_AOD4
            or (r.source == SOURCE_HALMSTAD and r.label == "background")
        ]
    if config.train_subsample is not None and config.train_subsample < len(idx):
        sub = stratified_subsample([records[i] for i in idx], config.train_subsample, rng)
        idx = [idx[j] for j in sub]
    return idx


def assert_disjoint_groups(
    train_records: list[CropRecord], val_records: list[CropRecord]
) -> None:
    """Assert no `(source, group)` is used by both the train and the val set."""
    tr = {(r.source, r.group) for r in train_records}
    va = {(r.source, r.group) for r in val_records}
    shared = tr & va
    assert not shared, f"{len(shared)} source groups in both train and val: {sorted(shared)[:5]}"


def _sampler(items: list[CropItem], seed: int):
    """Class-balanced `WeightedRandomSampler` (one epoch = len(items) draws)."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = Counter(i.label for i in items)
    w = [1.0 / counts[i.label] for i in items]
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(w, num_samples=len(items), replacement=True, generator=g)


# ------------------------------------------------------------------ training
@dataclass
class V2Result:
    run_id: str
    experiment_id: str
    config: V2Config
    config_hash: str
    git_commit: str
    best_epoch: int
    epochs_run: int
    train_losses: list[float]
    val_losses: list[float]
    val_macro_f1_per_epoch: list[float]
    val_metrics: dict[str, Any]
    val_metrics_by_source: dict[str, dict[str, Any]]
    train_counts: dict[str, int]
    train_counts_by_source: dict[str, dict[str, int]]
    val_counts: dict[str, int]
    cpu_latency_ms: float
    train_seconds: float
    n_train: int
    n_val: int

    def summary(self) -> dict[str, Any]:
        vm = self.val_metrics
        return {
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "macro_f1": vm["macro_f1"],
            "balanced_accuracy": vm["balanced_accuracy"],
            "accuracy": vm["accuracy"],
            "bird_recall": vm["per_class"]["bird"]["recall"],
            "bird_f1": vm["per_class"]["bird"]["f1"],
            "helicopter_precision": vm["per_class"]["helicopter"]["precision"],
            "best_epoch": self.best_epoch,
            "train_seconds": round(self.train_seconds, 1),
            "cpu_latency_ms": self.cpu_latency_ms,
        }


def train_v2(
    config: V2Config,
    *,
    train_arr: np.ndarray,
    train_records: list[CropRecord],
    val_arr: np.ndarray,
    val_records: list[CropRecord],
    run_id: str,
    experiment_id: str = "E-visual-v2",
    output_dir: str | Path | None = None,
    save_weights: bool = False,
    per_source_metrics: bool = True,
    val_subsample: int | None = None,
) -> V2Result:
    """One v2 training run on the cached crops. Returns metrics, never prints.

    `val_subsample` evaluates on a (source, label)-stratified subsample of the
    validation split. The ablation stage uses it to cut the per-epoch cost; the
    final runs always use the full split (`None`). `per_source_metrics=False`
    skips the two extra passes over the per-source val subsets.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    torch.manual_seed(config.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = np.random.default_rng(config.seed)

    from airews.classify.visual_data_v2 import stratified_subsample

    train_idx = select_indices(train_records, config, rng)
    train_items = cache_to_items(train_arr, train_records, train_idx)
    if val_subsample is not None and val_subsample < len(val_records):
        val_idx = sorted(stratified_subsample(
            val_records, val_subsample, np.random.default_rng(VAL_SUBSAMPLE_SEED)))
    else:
        val_idx = list(range(len(val_records)))
    val_items = cache_to_items(val_arr, val_records, val_idx)
    assert_disjoint_groups(
        [train_records[i] for i in train_idx], [val_records[i] for i in val_idx]
    )

    if config.shuffle_labels:
        shuffled = [i.label for i in train_items]
        rng.shuffle(shuffled)
        train_items = [
            CropItem(image=it.image, label=lbl, video_id=it.video_id, frame_idx=it.frame_idx)
            for it, lbl in zip(train_items, shuffled, strict=True)
        ]

    train_counts = Counter(i.label for i in train_items)
    val_counts = Counter(i.label for i in val_items)
    by_source: dict[str, dict[str, int]] = {}
    for s in SOURCES:
        c = Counter(
            train_records[i].label for i in train_idx if train_records[i].source == s
        )
        by_source[s] = dict(sorted(c.items()))

    train_ds = CropDataset(
        train_items, CLASS_NAMES, build_v2_transforms(config.input_size_px, aug=config.aug,
                                                      train=True))
    val_tf = build_v2_transforms(config.input_size_px, aug=config.aug, train=False)
    val_ds = CropDataset(val_items, CLASS_NAMES, val_tf)

    if config.balance == "sampler":
        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  sampler=_sampler(train_items, config.seed),
                                  num_workers=config.num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                                  num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=max(64, config.batch_size), shuffle=False,
                            num_workers=config.num_workers)

    if config.balance == "class_weights":
        w = compute_class_weights(train_items, CLASS_NAMES, config.class_weight_cap)
    else:
        w = [1.0] * len(CLASS_NAMES)
    weight_tensor = torch.tensor(w, dtype=torch.float32, device=config.device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor,
                                    label_smoothing=config.label_smoothing)

    model = build_model(len(CLASS_NAMES), config.backbone, pretrained=True)
    model.to(config.device)

    head_names = ("classifier",) if config.backbone == "mobilenet_v2" else ("fc",)

    def _set_frozen(frozen: bool) -> None:
        for name, p in model.named_parameters():
            p.requires_grad = (not frozen) or any(h in name for h in head_names)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = None
    if config.schedule == "cosine":
        n_cosine = max(1, config.epochs - config.freeze_backbone_epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_cosine)

    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    train_losses: list[float] = []
    val_losses: list[float] = []
    val_f1s: list[float] = []
    patience_counter = 0
    t_start = time.perf_counter()
    epochs_run = 0

    for epoch in range(config.epochs):
        if epoch < config.freeze_backbone_epochs:
            _set_frozen(True)
        elif epoch == config.freeze_backbone_epochs:
            _set_frozen(False)
            lr = config.lr if config.schedule == "cosine" else config.lr * 0.1
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                          weight_decay=config.weight_decay)
            if config.schedule == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, config.epochs - config.freeze_backbone_epochs))

        model.train()
        running, nb = 0.0, 0
        for images, labels in train_loader:
            images = images.to(config.device)
            labels = labels.to(config.device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
            nb += 1
        train_losses.append(running / max(nb, 1))
        if scheduler is not None and epoch >= config.freeze_backbone_epochs:
            scheduler.step()

        vloss, vm_epoch = validate_once(model, val_loader, criterion, config.device)
        val_losses.append(vloss)
        val_f1s.append(vm_epoch["macro_f1"])
        epochs_run = epoch + 1
        logger.info(
            "%s epoch %02d: train=%.4f val=%.4f macroF1=%.4f bird_rec=%.4f",
            run_id, epoch + 1, train_losses[-1], val_losses[-1], vm_epoch["macro_f1"],
            vm_epoch["per_class"]["bird"]["recall"],
        )

        score = -val_losses[-1] if config.select_on == "val_loss" else vm_epoch["macro_f1"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                logger.info("%s: early stop at epoch %d", run_id, epoch + 1)
                break

    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    val_metrics = evaluate(model, val_loader, CLASS_NAMES, config.device)
    by_src_metrics = {}
    if per_source_metrics:
        for s in SOURCES:
            sub = [i for i in val_idx if val_records[i].source == s]
            if not sub:
                continue
            sub_ds = CropDataset(cache_to_items(val_arr, val_records, sub), CLASS_NAMES, val_tf)
            sub_loader = DataLoader(sub_ds, batch_size=64, shuffle=False)
            by_src_metrics[s] = evaluate(model, sub_loader, CLASS_NAMES, config.device)

    latency = measure_cpu_latency(model, config.input_size_px)

    if save_weights:
        assert output_dir is not None
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "config": asdict(config),
            "config_hash": config.config_hash(),
            "git_commit": _get_git_commit(),
            "experiment_id": experiment_id,
            "run_id": run_id,
            "input_size_px": config.input_size_px,
            "best_epoch": best_epoch + 1,
            "val_metrics": val_metrics,
        }, out / "visual_classifier.pth")

    return V2Result(
        run_id=run_id,
        experiment_id=experiment_id,
        config=config,
        config_hash=config.config_hash(),
        git_commit=_get_git_commit(),
        best_epoch=best_epoch + 1,
        epochs_run=epochs_run,
        train_losses=[round(x, 4) for x in train_losses],
        val_losses=[round(x, 4) for x in val_losses],
        val_macro_f1_per_epoch=val_f1s,
        val_metrics=val_metrics,
        val_metrics_by_source=by_src_metrics,
        train_counts=dict(sorted(train_counts.items())),
        train_counts_by_source=by_source,
        val_counts=dict(sorted(val_counts.items())),
        cpu_latency_ms=latency,
        train_seconds=train_seconds,
        n_train=len(train_items),
        n_val=len(val_items),
    )


# ------------------------------------------------- evaluating a saved model
def load_checkpoint_model(weights_path: str | Path, device: str = "cpu"):
    """Load a v1 or v2 checkpoint into its model. Returns `(model, meta)`."""
    import torch

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    class_names = list(ckpt["class_names"])
    backbone = ckpt.get("config", {}).get("backbone", "mobilenet_v2")
    model = build_model(len(class_names), backbone, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)
    meta = {
        "class_names": class_names,
        "backbone": backbone,
        "input_size_px": ckpt.get("input_size_px")
        or ckpt.get("config", {}).get("input_size_px", 96),
        "experiment_id": ckpt.get("experiment_id"),
        "config_hash": ckpt.get("config_hash"),
        "git_commit": ckpt.get("git_commit"),
        "best_epoch": ckpt.get("best_epoch"),
        "run_id": ckpt.get("run_id"),
    }
    return model, meta


def evaluate_checkpoint(
    weights_path: str | Path,
    arr: np.ndarray,
    records: list[CropRecord],
    *,
    device: str = "cpu",
    input_size_px: int | None = None,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on cached crops, overall and per source."""
    from torch.utils.data import DataLoader

    model, meta = load_checkpoint_model(weights_path, device)
    size = int(input_size_px or meta["input_size_px"])
    tf = build_v2_transforms(size, aug="v1", train=False)
    items = cache_to_items(arr, records)
    loader = DataLoader(CropDataset(items, CLASS_NAMES, tf), batch_size=64, shuffle=False)
    overall = evaluate(model, loader, CLASS_NAMES, device)
    by_source = {}
    for s in SOURCES:
        sub = [i for i, r in enumerate(records) if r.source == s]
        if not sub:
            continue
        sub_loader = DataLoader(
            CropDataset(cache_to_items(arr, records, sub), CLASS_NAMES, tf),
            batch_size=64, shuffle=False,
        )
        by_source[s] = evaluate(model, sub_loader, CLASS_NAMES, device)
    return {
        "weights_path": str(weights_path),
        "meta": meta,
        "input_size_px": size,
        "cpu_latency_ms": measure_cpu_latency(model, size),
        "val_metrics": overall,
        "val_metrics_by_source": by_source,
    }
