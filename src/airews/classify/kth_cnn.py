"""A small CNN on KTH spectrogram images -- the gated stretch of T-6-13.

ADR-006 Section 4a: the handcrafted baseline in `kth_baseline` is the
deliverable and this is the stretch. It exists to answer one question with a
number: **does a learned model on the image beat the handcrafted features
under the SNR sweep?** If it does not, CLAUDE.md rule 9 and ADR-005 Section 6
say the handcrafted model goes into the surrogate and the negative result is
the reported outcome. There is deliberately no second, bigger architecture
here: the card forbids retrying after a loss.

Design, and why it is this small
--------------------------------
The input is one normalized time-Doppler image, 64 Doppler bins x 11 time
frames at T-6-12's defaults - 704 pixels, 11 frames. That is a very small
image with a strongly anisotropic shape, so the architecture is two
convolution blocks with max-pooling **only along Doppler** (pooling time would
throw away 9 of the 11 frames in two steps), then pooling and a linear layer:
about 5k parameters. A ResNet18 would have 11M parameters for 704-pixel inputs
and 9,511 training images, which is not a baseline-beating experiment but an
overfitting demonstration.

A design flaw worth knowing about, found by this module's own unit test
-----------------------------------------------------------------------
The head originally used `AdaptiveAvgPool2d(1)`, i.e. a global average over
**both** axes. That makes the classifier blind to *where* in Doppler the
energy sits: a bright body line at +2 kHz and one at -2 kHz produce the same
pooled vector. The handcrafted arm uses exactly that information -
`doppler_centroid_hz` is its third most important feature by permutation
importance - so the comparison was handicapping the CNN on one of the three
features that carry the decision. `test_global_average_pooling_cannot_see_
doppler_position` pins the behaviour, and `pooling="time_avg_keep_doppler"`
is the corrected variant of the same size (it averages over time only and
keeps the 16 pooled Doppler rows). Both are reported: the original because it
is what `E4-kth-cnn-v1`'s first numbers came from, the corrected one because a
negative result obtained with a self-inflicted handicap is not evidence.

Assumptions
-----------
[A] Input standardisation uses the **train split's** global mean and standard
    deviation over all pixels, computed once and stored in the checkpoint, so
    validation and any later test run are transformed by train statistics only.
[A] The same per-recording cap (200) as the baseline, so the two arms see the
    same segments. Comparability is the point; a CNN trained on all 50,377
    rows would not answer the card's question.
[A] Class imbalance is handled by a weighted cross-entropy with weights
    `n / (2 * n_class)`, matching the baseline's `class_weight="balanced"`.
    T-6-21 measured that a balanced sampler did not help the visual
    classifier, so the cheaper and more faithful option is used here.
[A] No augmentation. There is no label-preserving transform of a time-Doppler
    image that is physically defensible without an ADR: a Doppler flip changes
    the sign of radial velocity, a time flip reverses the dwell, and a
    translation moves the body line to a velocity the target did not have.
    T-6-21's silhouette augmentation is the cautionary example -- it did not
    help even where the transform was plausible.
[A] Model selection is on validation macro-F1 at the end of each epoch, with
    the best epoch's weights kept. This spends validation, which is why the
    unbiased number is still T-6-14's test run.

Randomness (CLAUDE.md rule 5)
-----------------------------
`torch.manual_seed(seed)` is called on an explicit `torch.Generator` where the
API allows one (the `DataLoader` shuffle) and on the global torch RNG for
weight initialisation, because `torch.nn` module constructors take no
generator argument. numpy randomness goes through explicit
`numpy.random.Generator` objects only. **`np.random.seed` is never called**,
so no entry is added to `tests/planted_bugs/`'s accepted-global-seed list.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from airews.classify import kth_baseline as kb
from airews.classify.kth_images import ImageTable

__all__ = [
    "CnnConfig",
    "SmallSpectrogramCnn",
    "evaluate_cnn",
    "predict_drone_proba",
    "shuffle_image_labels",
    "train_cnn",
]


@dataclass(frozen=True)
class CnnConfig:
    """Everything that shapes a run; hashed into the evidence file."""

    seed: int = 11
    epochs: int = 12
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    channels: tuple[int, int] = (16, 32)
    dropout: float = 0.2
    max_per_recording: int = 200
    class_weighted_loss: bool = True
    label_smoothing: float = 0.0
    augmentation: str = "none"
    #: "global_avg" averages over both axes before the classifier, which
    #: **discards where in Doppler the energy sits**; "time_avg_keep_doppler"
    #: averages over time only and keeps the 16 pooled Doppler positions. The
    #: first was the architecture originally run and is kept as the default so
    #: that `E4-kth-cnn-v1`'s numbers reproduce; the second is the corrected
    #: variant of the same size. See the module notes.
    pooling: str = "global_avg"
    architecture: str = "SmallSpectrogramCnn(2 conv blocks, Doppler-only pooling)"

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["channels"] = list(self.channels)
        return d


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "the CNN stretch needs torch; install the project's "
            "`video-classifier` extra (`make setup-demo`). The handcrafted "
            "baseline in kth_baseline needs no torch and is the deliverable."
        ) from exc
    return torch


def build_model(config: CnnConfig) -> Any:
    """The CNN, with its weights initialised from `config.seed`."""
    torch = _torch()
    torch.manual_seed(config.seed)
    return SmallSpectrogramCnn(config)


def SmallSpectrogramCnn(config: CnnConfig) -> Any:  # noqa: N802 - factory
    """Two conv blocks, pooling along Doppler only, global average pool, linear.

    Pooling only along Doppler is the one deliberate architectural choice:
    the image is 64 x 11, so two time-pooling steps would leave 2 frames.
    """
    torch = _torch()
    nn = torch.nn
    c1, c2 = config.channels

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, c1, kernel_size=3, padding=1),
                nn.BatchNorm2d(c1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=(2, 1)),  # Doppler only
                nn.Conv2d(c1, c2, kernel_size=3, padding=1),
                nn.BatchNorm2d(c2),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
            )
            if config.pooling == "global_avg":
                self.head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Dropout(config.dropout),
                    nn.Linear(c2, 2),
                )
            elif config.pooling == "time_avg_keep_doppler":
                # Average over time (axis -1) only, keep the 16 pooled Doppler
                # rows, so absolute Doppler position survives into the
                # classifier. Same order of parameter count as global_avg.
                self.head = nn.Sequential(
                    nn.AdaptiveAvgPool2d((16, 1)),
                    nn.Flatten(),
                    nn.Dropout(config.dropout),
                    nn.Linear(c2 * 16, 2),
                )
            else:
                raise ValueError(
                    f"unknown pooling {config.pooling!r}; known: "
                    "'global_avg', 'time_avg_keep_doppler'"
                )

        def forward(self, x: Any) -> Any:
            return self.head(self.features(x))

    return Net()


def _standardisation(train: ImageTable) -> tuple[float, float]:
    mean = float(train.x.mean())
    std = float(train.x.std())
    return mean, (std if std > 0 else 1.0)


def _tensors(table: ImageTable, mean: float, std: float) -> tuple[Any, Any]:
    torch = _torch()
    x = (np.asarray(table.x, dtype=np.float32) - mean) / std
    return (
        torch.from_numpy(x).unsqueeze(1),
        torch.from_numpy(np.asarray(table.y, dtype=np.int64)),
    )


@dataclass
class CnnRun:
    """A fitted CNN plus the numbers needed to reproduce and judge it."""

    config: CnnConfig
    state_dict: dict[str, Any]
    mean: float
    std: float
    history: list[dict[str, float]]
    best_epoch: int
    best_val_macro_f1: float
    train_seconds: float
    n_parameters: int


def train_cnn(
    train: ImageTable,
    val: ImageTable,
    config: CnnConfig,
    *,
    verbose: bool = True,
) -> CnnRun:
    """Train the CNN, selecting the epoch by validation macro-F1."""
    torch = _torch()
    torch.manual_seed(config.seed)
    torch.set_num_threads(4)

    capped = train.subsample_per_recording(config.max_per_recording)
    mean, std = _standardisation(capped)
    xtr, ytr = _tensors(capped, mean, std)
    xva, yva = _tensors(val, mean, std)

    model = build_model(config)
    n_params = sum(p.numel() for p in model.parameters())

    counts = np.array([float(np.sum(capped.y == i)) for i in range(2)])
    weights = (
        torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
        if config.class_weighted_loss
        else None
    )
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=weights, label_smoothing=config.label_smoothing
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xtr, ytr),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    history: list[dict[str, float]] = []
    best = (-1.0, 0, None)
    t0 = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * xb.shape[0]
        sched.step()
        model.eval()
        with torch.no_grad():
            logits = model(xva)
            pred = logits.argmax(dim=1).numpy()
        m = kb.segment_metrics(yva.numpy(), pred)
        row = {
            "epoch": epoch,
            "train_loss": total / max(len(xtr), 1),
            "val_segment_macro_f1": float(m["macro_f1"] or 0.0),
            "val_balanced_accuracy": float(m["balanced_accuracy"] or 0.0),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        history.append(row)
        if verbose:
            print(
                f"  epoch {epoch:2d} loss {row['train_loss']:.4f} "
                f"val macro-F1 {row['val_segment_macro_f1']:.4f} "
                f"bal acc {row['val_balanced_accuracy']:.4f}",
                flush=True,
            )
        if row["val_segment_macro_f1"] > best[0]:
            best = (
                row["val_segment_macro_f1"],
                epoch,
                {k: v.clone() for k, v in model.state_dict().items()},
            )

    assert best[2] is not None
    return CnnRun(
        config=config,
        state_dict=best[2],
        mean=mean,
        std=std,
        history=history,
        best_epoch=int(best[1]),
        best_val_macro_f1=float(best[0]),
        train_seconds=round(time.perf_counter() - t0, 2),
        n_parameters=int(n_params),
    )


def predict_drone_proba(run: CnnRun, table: ImageTable) -> np.ndarray:
    """`P(drone)` per image from the selected epoch's weights."""
    torch = _torch()
    model = build_model(run.config)
    model.load_state_dict(run.state_dict)
    model.eval()
    x, _ = _tensors(table, run.mean, run.std)
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 512):
            out.append(torch.softmax(model(x[i : i + 512]), dim=1)[:, 1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


class _ProbaModel:
    """Adapter so `kb.evaluate` can score a CNN unchanged."""

    def __init__(self, proba: np.ndarray) -> None:
        self._p = np.asarray(proba, dtype=float)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        n = np.asarray(x).shape[0]
        if n != self._p.size:
            raise ValueError(
                f"cached probabilities are for {self._p.size} rows, asked for {n}"
            )
        return np.column_stack([1.0 - self._p, self._p])


def evaluate_cnn(
    name: str,
    run: CnnRun,
    table: ImageTable,
    rng: np.random.Generator,
    *,
    n_resamples: int = 2000,
) -> dict[str, Any]:
    """Score a CNN with exactly the same metric code as the baseline.

    The image table is wrapped in a `FeatureTable` whose feature matrix is the
    probability itself, so `kb.evaluate` -- the same per-segment and
    per-recording metrics, the same recording-level bootstrap, the same ECE --
    runs over both arms. Using one metric implementation for both arms is the
    point: a comparison across two metric implementations is not a comparison.
    """
    from airews.classify.kth_features import FEATURE_NAMES, FeatureTable

    p = predict_drone_proba(run, table)
    proxy = FeatureTable(
        x=np.tile(p.reshape(-1, 1), (1, len(FEATURE_NAMES))),
        y=np.asarray(table.y, dtype=np.int8),
        recording_id=np.asarray(table.recording_id, dtype=np.int32),
        segment_idx=np.asarray(table.segment_idx, dtype=np.int32),
        raw_label=np.asarray(table.raw_label, dtype=object),
        mixed_species=np.zeros(len(table), dtype=bool),
        meta=dict(table.meta),
    )
    ev = kb.evaluate(
        name, _ProbaModel(p), proxy, rng, n_resamples=n_resamples
    ).as_dict()
    ev["n_parameters"] = run.n_parameters
    ev["best_epoch"] = run.best_epoch
    ev["train_seconds"] = run.train_seconds
    return ev


def shuffle_image_labels(
    table: ImageTable, rng: np.random.Generator
) -> ImageTable:
    """Permute labels **between recordings**, as `kb.label_shuffle` does."""
    ids = np.array(table.recordings)
    truth = table.label_of_recording()
    labels = np.array([truth[int(r)] for r in ids], dtype=np.int8)
    permuted = labels[rng.permutation(len(labels))]
    mapping = {int(r): int(v) for r, v in zip(ids, permuted, strict=True)}
    out = ImageTable(
        x=table.x,
        y=np.array([mapping[int(r)] for r in table.recording_id], dtype=np.int8),
        recording_id=table.recording_id,
        segment_idx=table.segment_idx,
        raw_label=table.raw_label,
        meta=dict(table.meta),
    )
    out.meta["label_shuffle"] = {
        "unit": "recording",
        "n_recordings_relabelled": int(np.sum(labels != permuted)),
    }
    return out
