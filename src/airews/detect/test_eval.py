"""One frozen evaluation of the detectors on the Halmstad TEST split (rule 11).

Thresholds come from validation and are fixed here, never swept on test:
  fine-tuned detector: 0.7 (experiments/E-detector-v1/final_val.json)
  zero-shot COCO baseline: 0.9 (experiments/E-detector-v1/zero_shot_val.json)
The test cache is built here, on first run. Run once; the output is the evidence.
"""

from __future__ import annotations

import json
import sys

import torch

from airews.detect import trainer as T
from airews.detect.data import build_split_cache, load_index
from experiments.runner import config_hash, git_commit

FRAME_STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SEED = 20261203


def main() -> None:
    exp = T.REPO_ROOT / "experiments" / "E-detector-v1"
    fine_thr = json.loads((exp / "final_val.json").read_text())["val_chosen_threshold"]
    zero_thr = json.loads((exp / "zero_shot_val.json").read_text())["val_chosen_threshold"]
    build_split_cache("test", FRAME_STEP)
    test = load_index("test")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(T.REPO_ROOT / "models" / "detector_v1.pth", map_location=dev)
    out = {"frames": len(test), "frame_step": FRAME_STEP, "git_commit": git_commit()}
    for name, zs, thr in (("fine_tuned", False, fine_thr), ("coco_zero_shot", True, zero_thr)):
        m = T.build_model(
            ck["arch"], pretrained_head=zs, min_size=ck["min_size"], max_size=ck["max_size"]
        )
        if not zs:
            m.load_state_dict(ck["model"])
        m.to(dev)
        preds, sec = T.predict(m, test, dev, zs)
        out[name] = {
            "threshold_from_val": thr,
            "report": T.report(test, preds, thr, SEED),
            "seconds_per_frame": sec,
        }
    out["config_hash"] = config_hash({"fine": fine_thr, "zero": zero_thr, "step": FRAME_STEP})
    (exp / "final_test.json").write_text(json.dumps(out, indent=2))
    for name in ("fine_tuned", "coco_zero_shot"):
        r = out[name]["report"]
        print(
            f"{name} @ {out[name]['threshold_from_val']}: macro-F1 {r['macro_f1']:.3f} "
            f"CI {[round(x, 3) for x in r['macro_f1_ci95_over_videos']]} "
            f"ghost/frame {r['ghost_boxes_per_frame']:.3f}"
        )
        for c, v in r["per_class"].items():
            print(f"  {c:10s} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f}")


if __name__ == "__main__":
    main()
