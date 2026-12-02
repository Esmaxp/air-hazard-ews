"""CPU inference latency of the KTH CNN stretch, for the arm comparison.

Forward-pass cost does not depend on the weights, only on the architecture and
the input shape, so this uses a freshly initialised `CnnConfig()` model rather
than re-training one. That is stated in the output so nobody reads it as a
measurement of the trained checkpoint's accuracy.

Reported next to `experiments/E4-kth-baseline-v1/addenda.json`'s figures for
the handcrafted arm, so the demo can compare like with like: the image chain
is shared, the difference is the classifier head and, for the CNN, the fact
that it needs no feature extraction (only the spectrogram).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from airews.classify import kth_cnn as kc  # noqa: E402
from airews.classify.kth_images import load_image_table  # noqa: E402
from experiments.runner import git_commit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument(
        "--results-dir", default=str(REPO_ROOT / "experiments" / "E4-kth-cnn-v1")
    )
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args(argv)

    torch.set_num_threads(4)
    val = load_image_table(Path(args.work_dir) / "images_val.npz")
    cfg = kc.CnnConfig()
    model = kc.build_model(cfg)
    model.eval()

    raw = np.asarray(val.x[: args.n], dtype=np.float32)
    standardised = (raw - float(val.x.mean())) / float(val.x.std())
    x = torch.from_numpy(standardised).unsqueeze(1)

    with torch.no_grad():
        model(x[:1])  # warm up
        t0 = time.perf_counter()
        for i in range(x.shape[0]):
            model(x[i : i + 1])
        single = (time.perf_counter() - t0) / x.shape[0] * 1000.0
        t0 = time.perf_counter()
        model(x)
        batched = (time.perf_counter() - t0) / x.shape[0] * 1000.0

    payload = {
        "experiment_id": "E4-kth-cnn-v1",
        "git_commit": git_commit(REPO_ROOT),
        "question": "CPU inference cost of the CNN arm, per segment",
        "weights": "freshly initialised; forward-pass timing is weight-independent",
        "n_parameters": int(sum(q.numel() for q in model.parameters())),
        "input_shape": list(x.shape[1:]),
        "n_samples": int(x.shape[0]),
        "torch_threads": int(torch.get_num_threads()),
        "ms_per_sample_batch1": single,
        "ms_per_sample_batched": batched,
        "preprocessing_note": (
            "the CNN needs only the spectrogram, not the CFAR/morphology/CCL "
            "feature stage; the handcrafted arm's 5.74 ms/segment image chain "
            "in E4-kth-baseline-v1/addenda.json includes that stage"
        ),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    out = Path(args.results_dir) / "cnn_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
