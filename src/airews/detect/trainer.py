"""Fine-tune / evaluate the whole-frame detector (torchvision Faster R-CNN, COCO weights).

Modes
- `--zero-shot`: the unmodified COCO model with a disclosed class map (baseline).
- default: replace the box head with 4 classes + background and fine-tune on the
  Halmstad TRAIN videos; the score threshold is chosen on VALIDATION and frozen.
- `--aod4-stride N` (E-detector-v2): also train on AOD-4 TRAIN images and choose epoch and
  threshold on the union of Halmstad val + AOD-4 val (caches must exist, see
  `airews.detect.data_aod4`). Reports are also given per source, because the AOD-4 part carries
  a known capture-session leakage and the Halmstad part does not.
The test split is never read here (rule 11); a separate frozen run does that once.

Assumptions:
- [A] `torch.manual_seed` is used for weight-init/augmentation reproducibility
  (disclosed rule-5 deviation, same as the classifier trainers); data order and the
  bootstrap use explicit `numpy.random.Generator`s.
- [A] COCO zero-shot map: airplane->airplane, bird->bird, kite->drone, no helicopter.
- [A] Score thresholds swept on validation: 0.1 ... 0.9.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights as MobileWeights,
)
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights as R50Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from airews.detect import metrics as M
from airews.detect.data import CLASS_TO_ID, CLASSES, cache_dir, load_index
from airews.detect.data_aod4 import load_aod4_index
from airews.detect.data_owner import load_owner_index
from experiments.runner import config_hash, git_commit

REPO_ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
COCO_ZERO_SHOT = {5: "airplane", 16: "bird", 38: "drone"}


def build_model(arch: str, *, pretrained_head: bool, min_size: int, max_size: int):
    kw = {
        "min_size": min_size,
        "max_size": max_size,
        "box_score_thresh": 0.05,
        "box_detections_per_img": 30,
    }
    if arch == "mobilenet":
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=MobileWeights.COCO_V1, **kw
        )
    elif arch == "r50v2":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=R50Weights.COCO_V1, **kw
        )
    else:
        raise ValueError(arch)
    if not pretrained_head:
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, len(CLASSES) + 1)
    return model


def _load_img(rel: str) -> torch.Tensor:
    import cv2

    bgr = cv2.imread(str(cache_dir() / rel))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


class FrameDataset(torch.utils.data.Dataset):
    def __init__(self, frames: list[dict], train: bool, rng: np.random.Generator):
        self.frames, self.train, self.rng = frames, train, rng

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        fr = self.frames[i]
        img = _load_img(fr["path"])
        h, w = img.shape[1:]
        boxes = torch.tensor(
            [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in fr["boxes"]], dtype=torch.float32
        ).reshape(-1, 4)
        labels = torch.tensor([CLASS_TO_ID[b[4]] for b in fr["boxes"]], dtype=torch.int64)
        if self.train:
            if self.rng.random() < 0.5:  # horizontal flip
                img = img.flip(-1)
                boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor(
                    [w, 0, w, 0]
                )
            gain = float(self.rng.uniform(0.8, 1.2))
            bias = float(self.rng.uniform(-0.08, 0.08))
            img = (img * gain + bias).clamp(0, 1)
        return img, {"boxes": boxes, "labels": labels}


@torch.no_grad()
def predict(model, frames: list[dict], device: str, zero_shot: bool, batch=None):
    """Boxes per frame. Default batch: 8, or 2 above 800 px input (4 GB GPU, v3)."""
    model.eval()
    if batch is None:
        batch = 2 if model.transform.min_size[0] > 800 else 8
    if device.startswith("cuda"):
        torch.cuda.empty_cache()  # training leaves a cache the inference batch needs
    out: list[list] = []
    t0 = time.time()
    for s in range(0, len(frames), batch):
        chunk = frames[s : s + batch]
        imgs = [_load_img(f["path"]).to(device) for f in chunk]
        for r in model(imgs):
            preds = []
            for b, lab, sc in zip(
                r["boxes"].cpu().numpy(),
                r["labels"].cpu().numpy(),
                r["scores"].cpu().numpy(),
                strict=True,
            ):
                name = COCO_ZERO_SHOT.get(int(lab)) if zero_shot else CLASSES[int(lab) - 1]
                if name is None:
                    continue
                preds.append(
                    (
                        float(b[0]),
                        float(b[1]),
                        float(b[2] - b[0]),
                        float(b[3] - b[1]),
                        name,
                        float(sc),
                    )
                )
            out.append(preds)
    if device == "cuda":
        torch.cuda.synchronize()
    return out, (time.time() - t0) / max(len(frames), 1)


def sweep(frames, preds):
    rows = {}
    for thr in THRESHOLDS:
        conf, _, _ = M.evaluate(frames, preds, thr)
        rows[f"{thr:g}"] = {"macro_f1": M.macro_f1(conf), "per_class": M.prf(conf)}
    best = max(rows, key=lambda k: rows[k]["macro_f1"])
    return rows, best


def _sources(a) -> tuple[str, ...]:
    """Which data sources to report separately. Reporting the owner clips apart from the rest
    is not cosmetic: they are a droppable arm, so their contribution must stay measurable."""
    if not (a.aod4_stride or a.owner):
        return ()
    return ("halmstad",) + (("aod4",) if a.aod4_stride else ()) + (("owner",) if a.owner else ())


def by_source(frames, preds, source: str):
    """(frames, preds) restricted to one data source (`source` key; Halmstad frames have none)."""
    idx = [i for i, f in enumerate(frames) if f.get("source", "halmstad") == source]
    return [frames[i] for i in idx], [preds[i] for i in idx]


def report(frames, preds, thr: float, seed: int) -> dict:
    conf, per_video, bin_of = M.evaluate(frames, preds, thr)
    rng = np.random.default_rng(seed)
    videos = sorted(per_video)
    boots = []
    for _ in range(500):
        pick = rng.choice(len(videos), size=len(videos), replace=True)
        c: dict[tuple[str, str], int] = {}
        for i in pick:
            for k, n in per_video[videos[i]].items():
                c[k] = c.get(k, 0) + n
        boots.append(M.macro_f1(c))
    by_bin = {}
    for b in sorted(set(bin_of.values())):
        cb: dict[tuple[str, str], int] = {}
        for v in videos:
            if bin_of[v] == b:
                for k, n in per_video[v].items():
                    cb[k] = cb.get(k, 0) + n
        by_bin[b] = M.prf(cb)
    return {
        "threshold": thr,
        "macro_f1": M.macro_f1(conf),
        "macro_f1_ci95_over_videos": [
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)),
        ],
        "per_class": M.prf(conf),
        "confusion": M.confusion_table(conf),
        "by_distance_bin": by_bin,
        "ghost_boxes_per_frame": sum(n for (g, _p), n in conf.items() if g == M.NONE)
        / max(len(frames), 1),
    }


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet", choices=["mobilenet", "r50v2"])
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-train-frames", type=int, default=None)
    ap.add_argument("--exp-id", default="E-detector-v1")
    ap.add_argument("--aod4-stride", type=int, default=0, help="0 = Halmstad only")
    ap.add_argument(
        "--aod4-val-stride", type=int, default=3, help="kept at 3 so val sets compare across runs"
    )
    ap.add_argument("--ckpt-name", default="detector_v1.pth")
    # The owner's hand-labelled clips (`airews.detect.data_owner`). Off by default, so every
    # existing frozen run reproduces unchanged. Their cache carries a duplicate-audit record;
    # a run that trains on them must say so in its pre-registration, because three of them are
    # almost certainly AI-generated (docs/data_cards/video_set.md, addition 2026-12-05).
    ap.add_argument("--owner", action="store_true", help="add the owner's hand-labelled clips")
    a = ap.parse_args()
    out_dir = REPO_ROOT / "experiments" / a.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    val = load_index("val")
    if a.aod4_stride:
        val = val + load_aod4_index("val", a.aod4_val_stride)
    if a.owner:
        val = val + load_owner_index("val")
    cfg = {k: v for k, v in vars(a).items()}
    cfg["classes"] = list(CLASSES)
    log: dict = {
        "config": cfg,
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "device": a.device,
        "epochs": [],
    }

    model = build_model(
        a.arch, pretrained_head=a.zero_shot, min_size=a.min_size, max_size=a.max_size
    )
    model.to(a.device)
    if not a.zero_shot:
        train = load_index("train")
        if a.aod4_stride:
            train = train + load_aod4_index("train", a.aod4_stride)
        if a.owner:
            train = train + load_owner_index("train")
        if a.max_train_frames:
            train = [train[i] for i in rng.permutation(len(train))[: a.max_train_frames]]
        dl = torch.utils.data.DataLoader(
            FrameDataset(train, True, rng),
            batch_size=a.batch,
            shuffle=True,
            num_workers=0,
            collate_fn=lambda b: tuple(zip(*b, strict=True)),
        )
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl))
        scaler = torch.amp.GradScaler(enabled=a.device == "cuda")
        best_f1 = -1.0
        for ep in range(a.epochs):
            model.train()
            t0, run = time.time(), 0.0
            for imgs, tgts in dl:
                imgs = [i.to(a.device) for i in imgs]
                tgts = [{k: v.to(a.device) for k, v in t.items()} for t in tgts]
                with torch.amp.autocast(
                    device_type=a.device.split(":")[0], enabled=a.device == "cuda"
                ):
                    loss = sum(model(imgs, tgts).values())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += float(loss)
            preds, _ = predict(model, val, a.device, False)
            rows, best = sweep(val, preds)
            f1 = rows[best]["macro_f1"]
            per_src = {}
            for src in _sources(a):
                sf, sp = by_source(val, preds, src)
                conf, _, _ = M.evaluate(sf, sp, float(best))
                per_src[src] = M.macro_f1(conf)
            log["epochs"].append(
                {
                    "epoch": ep,
                    "val_macro_f1_by_source": per_src,
                    "train_loss": run / len(dl),
                    "val_best_thr": best,
                    "val_macro_f1": f1,
                    "seconds": round(time.time() - t0, 1),
                }
            )
            print(
                f"epoch {ep}: loss {run / len(dl):.4f} val macro-F1 {f1:.4f} @ {best} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
            if f1 > best_f1:
                best_f1 = f1
                (REPO_ROOT / "models").mkdir(exist_ok=True)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "arch": a.arch,
                        "classes": list(CLASSES),
                        "experiment_id": a.exp_id,
                        "config_hash": log["config_hash"],
                        "score_threshold": float(best),
                        "min_size": a.min_size,
                        "max_size": a.max_size,
                    },
                    REPO_ROOT / "models" / a.ckpt_name,
                )
        ckpt = torch.load(REPO_ROOT / "models" / a.ckpt_name, map_location=a.device)
        model.load_state_dict(ckpt["model"])
    preds, sec = predict(model, val, a.device, a.zero_shot)
    rows, best = sweep(val, preds)
    log["val_sweep"] = rows
    log["val_chosen_threshold"] = float(best)
    log["val_report"] = report(val, preds, float(best), a.seed)
    log["val_seconds_per_frame_incl_decode"] = sec
    if _sources(a):
        log["val_report_by_source"] = {}
        for src in _sources(a):
            sf, sp = by_source(val, preds, src)
            log["val_report_by_source"][src] = report(sf, sp, float(best), a.seed)
    (out_dir / ("zero_shot_val.json" if a.zero_shot else "final_val.json")).write_text(
        json.dumps(log, indent=2)
    )
    r = log["val_report"]
    print(f"VAL @thr {best}: macro-F1 {r['macro_f1']:.3f} CI {r['macro_f1_ci95_over_videos']}")
    for c, v in r["per_class"].items():
        print(f"  {c:10s} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f}")


if __name__ == "__main__":  # pragma: no cover
    main()
