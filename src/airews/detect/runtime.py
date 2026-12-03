"""Run the frozen fine-tuned detector on one RGB frame (torch, loaded lazily).

The score floor is the validation-chosen threshold stored in the checkpoint
(`score_threshold`, 0.7 for E-detector-v1); nothing here re-tunes it.
"""

from __future__ import annotations

from pathlib import Path

from airews.detect.data import CLASSES, REPO_ROOT

DEFAULT_WEIGHTS = REPO_ROOT / "models" / "detector_v1.pth"


class FixedCameraDetector:
    def __init__(self, weights: Path = DEFAULT_WEIGHTS, device: str | None = None) -> None:
        import torch

        from airews.detect.trainer import build_model

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(weights, map_location=self.device)
        self.score_threshold = float(ck["score_threshold"])
        self.experiment_id = ck["experiment_id"]
        self.config_hash = ck["config_hash"]
        self.model = build_model(
            ck["arch"], pretrained_head=False, min_size=ck["min_size"], max_size=ck["max_size"]
        )
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()

    def detect(self, rgb_uint8) -> list[tuple[float, float, float, float, str, float]]:
        """(x, y, w, h, class, score) for every box at or above the frozen threshold."""
        t = self._torch
        with t.no_grad():
            img = t.from_numpy(rgb_uint8).permute(2, 0, 1).float().div(255.0).to(self.device)
            r = self.model([img])[0]
        out = []
        for b, lab, sc in zip(
            r["boxes"].cpu().numpy(),
            r["labels"].cpu().numpy(),
            r["scores"].cpu().numpy(),
            strict=True,
        ):
            if sc >= self.score_threshold:
                out.append(
                    (
                        float(b[0]),
                        float(b[1]),
                        float(b[2] - b[0]),
                        float(b[3] - b[1]),
                        CLASSES[int(lab) - 1],
                        float(sc),
                    )
                )
        return out
