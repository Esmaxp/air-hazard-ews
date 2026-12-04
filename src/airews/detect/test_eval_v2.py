"""ONE frozen test evaluation of E-detector-v2 (rule 11); pre-registered in
`experiments/E-detector-v2/PREREGISTRATION.md`.

The threshold is read from `experiments/E-detector-v2/final_val.json` (chosen on validation) and
never swept here. Two test sets: Halmstad test (same frames as E-detector-v1's single run, step 12;
the clean estimate) and AOD-4 test (stride 3; an UPPER bound because of the known capture-session
leakage). v1 is scored on the AOD-4 test at ITS frozen threshold (0.7) only as a comparison; its
Halmstad test result already exists in `experiments/E-detector-v1/final_test.json`.

Refuses to run twice (the output file is the evidence).
"""

from __future__ import annotations

import json
import sys

import torch

from airews.detect import trainer as T
from airews.detect.data import build_split_cache, load_index
from airews.detect.data_aod4 import build_aod4_cache, load_aod4_index
from experiments.runner import config_hash, git_commit

HALMSTAD_STEP = 12
AOD4_STRIDE = 3
SEED = 20261203
# usage: python -m airews.detect.test_eval_v2 [EXP_ID CKPT_NAME]; default E-detector-v2 / v2.pth
EXP_ID = sys.argv[1] if len(sys.argv) > 1 else "E-detector-v2"
CKPT = sys.argv[2] if len(sys.argv) > 2 else "detector_v2.pth"


def _score(weights: str, thr: float, sets: dict[str, list[dict]], dev: str) -> dict:
    ck = torch.load(T.REPO_ROOT / "models" / weights, map_location=dev)
    m = T.build_model(
        ck["arch"], pretrained_head=False, min_size=ck["min_size"], max_size=ck["max_size"]
    )
    m.load_state_dict(ck["model"])
    m.to(dev)
    out = {}
    for name, frames in sets.items():
        preds, sec = T.predict(m, frames, dev, False)
        out[name] = {
            "frames": len(frames),
            "threshold_from_val": thr,
            "report": T.report(frames, preds, thr, SEED),
            "seconds_per_frame": sec,
        }
    return out


def main() -> None:
    exp = T.REPO_ROOT / "experiments" / EXP_ID
    dest = exp / "final_test.json"
    if dest.exists():
        raise SystemExit(f"{dest} exists: the test split is scored exactly once")
    thr2 = json.loads((exp / "final_val.json").read_text())["val_chosen_threshold"]
    thr1 = json.loads(
        (T.REPO_ROOT / "experiments" / "E-detector-v1" / "final_val.json").read_text()
    )["val_chosen_threshold"]
    build_split_cache("test", HALMSTAD_STEP)
    aod4_meta = build_aod4_cache("test", AOD4_STRIDE)
    sets = {"halmstad_test": load_index("test"), "aod4_test": load_aod4_index("test")}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {
        "git_commit": git_commit(),
        "aod4_test_cache": aod4_meta,
        "candidate": _score(CKPT, thr2, sets, dev),
        "v1_comparison_on_aod4_test_only": _score(
            "detector_v1.pth", thr1, {"aod4_test": sets["aod4_test"]}, dev
        ),
        "config_hash": config_hash(
            {"thr2": thr2, "thr1": thr1, "h": HALMSTAD_STEP, "a": AOD4_STRIDE}
        ),
    }
    dest.write_text(json.dumps(out, indent=2))
    for label, block in (
        ("candidate", out["candidate"]),
        ("v1", out["v1_comparison_on_aod4_test_only"]),
    ):
        for name, r in block.items():
            rep = r["report"]
            print(
                f"{label} {name} @ {r['threshold_from_val']}: macro-F1 {rep['macro_f1']:.3f} "
                f"CI {[round(x, 3) for x in rep['macro_f1_ci95_over_videos']]}"
            )
            for c, v in rep["per_class"].items():
                print(f"  {c:10s} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f}")


if __name__ == "__main__":
    main()
