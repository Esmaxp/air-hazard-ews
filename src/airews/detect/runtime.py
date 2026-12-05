"""Run the frozen fine-tuned detector on one RGB frame (torch, loaded lazily).

The score floor is the validation-chosen threshold stored in the checkpoint
(`score_threshold`, 0.7 for E-detector-v1 and for E-detector-v3); nothing here re-tunes it.
The input size also comes from the checkpoint, so v3 runs at 960 px and costs about twice v1
per frame (0.056 s against 0.028 s on a GTX 1650).
"""

from __future__ import annotations

from pathlib import Path

from airews.detect.data import CLASSES, REPO_ROOT

# E-detector-v3 (Halmstad + AOD-4 at 960 px). It loses 0.033 of Halmstad test macro-F1 against v1
# (0.792 against 0.825) and wins everywhere off Halmstad: AOD-4 test 0.668 against 0.102, and on the
# unlabelled clips it is the first version to call flocks of birds `bird` and quadcopters `drone`.
# See experiments/E-detector-v3/RESULTS.md. Roll back by naming detector_v1.pth here.
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "detector_v3.pth"


_SHARED: dict[str, FixedCameraDetector] = {}


class FixedCameraDetector:
    @classmethod
    def shared(cls, weights: Path = DEFAULT_WEIGHTS) -> FixedCameraDetector:
        """One loaded model per process: reloading the weights per session costs seconds."""
        key = str(weights)
        if key not in _SHARED:
            _SHARED[key] = cls(weights)
        return _SHARED[key]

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
        import numpy as np

        self.detect(np.zeros((64, 64, 3), np.uint8))  # warm-up: first CUDA call costs seconds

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
