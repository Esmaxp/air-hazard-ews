"""Turn operator marks into a labelled set, and refuse to let test-clip marks tune anything.

    python experiments/E-marks/marks_to_labels.py
    python experiments/E-marks/marks_to_labels.py --out experiments/E-marks/labels_v1.json

Walks every `data/snapshots/<session>/marks.jsonl`, reduces it (latest mark per event wins),
and splits the result into three buckets by the clip's split role, resolved through
`eval.video_roles`:

- `usable`      role `dev` / `val`: the project's validation roles. A threshold may be chosen
                here (CLAUDE.md rule 11 allows exactly this).
- `seen_in_training`  role `train`: usable, but the detector was fitted on these frames, so a
                number read off them is optimistic, not an estimate.
- `quarantined` role `test` (rule 11: scored once, never tuned on) and role `unrecorded` (no
                data-card row, so it cannot be shown to be outside the test set). These marks
                are **kept and reported**, never deleted - the same treatment KTH recording 3
                got when it was read by accident.

What this script deliberately does NOT do: choose a threshold, write
`configs/radar/demo_operating_point.json`, or touch the detector. Re-freezing is a separate
step with its own experiment id and a pre-registration written first; this script only
produces the labelled set and an honest count.

It also prints the numbers marks CAN support and refuses to print the one they cannot:

- **detection precision** = (correct + wrong_class) / (correct + wrong_class + false_alarm):
  of the marked events, how many had a real object in them at all.
- **class precision** = correct / (correct + wrong_class): of the real objects, how many were
  given the right name.
- a false-alert RATE per hour is NOT computed. The operator marks what they notice, so misses
  are under-counted by an unknown amount and a rate from marks is systematically optimistic.
  `missed` marks are counted and reported as "noticed misses", which is a lower bound on
  misses and not a recall denominator.

**Why the two precisions are separate** (forced by the owner's first 15 marks, 2026-12-05):
6 of 8 marks stored as `false_alarm` named a `true_class` that is itself a detector class -
"it IS a drone, you called it an airplane". One number mixing those with real false positives
would push a future threshold UP and suppress the drones this project exists to warn about.
Marks written before the `wrong_class` verdict existed are re-read by `effective_verdict`
below; the stored verdict is never rewritten.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from airews.detect.data import CLASSES
from airews.eval.video_roles import resolve_role
from airews.stream.marks import read_marks, reduce_marks

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshots"
USABLE_ROLES = ("dev", "val")
TRAINING_ROLES = ("train",)


def effective_verdict(mark: dict[str, Any]) -> str:
    """Read a mark's verdict, repairing the one case the old vocabulary could not express.

    The panel offered only "correct / false alarm" until 2026-12-05, so an operator who meant
    "the object is real, the NAME is wrong" had to press "false alarm" and set the true class.
    A stored `false_alarm` whose `true_class` is itself a detector class is therefore read as
    `wrong_class`. `cloud`, `other`, `nothing` and a missing class stay `false_alarm` - those
    are the real false positives.

    The stored line is never modified: this is a read-time interpretation, and the output keeps
    `verdict` (as written) beside `effective_verdict` (as read) so the rule is auditable.
    """
    v = mark.get("verdict")
    if v == "false_alarm" and mark.get("true_class") in set(CLASSES):
        return "wrong_class"
    return str(v)


def collect(snapshot_root: Path) -> list[dict[str, Any]]:
    """Every reduced mark from every session, each stamped with its session and clip role."""
    out: list[dict[str, Any]] = []
    for session in sorted(Path(snapshot_root).glob("*/marks.jsonl")):
        records = list(read_marks(session))
        header = next((r for r in records if r.get("record") == "marks_header"), {})
        video = header.get("video") or ""
        # The role is re-resolved HERE rather than trusted from the log: the data card may have
        # gained the clip's row since the mark was made, and a stale "unrecorded" would
        # quarantine a label that is now provably fine (or the reverse, which matters more).
        role = resolve_role(video) if video else None
        for mark in reduce_marks(records):
            out.append(
                {
                    **mark,
                    "effective_verdict": effective_verdict(mark),
                    "session_id": header.get("session_id") or session.parent.name,
                    "video": video,
                    "model": header.get("model"),
                    "score_threshold": header.get("score_threshold"),
                    "git_commit": header.get("git_commit"),
                    "clip_role": role.role if role else "unrecorded",
                    "usable_for_tuning": bool(role.usable_for_tuning) if role else False,
                    "seen_in_training": bool(role.seen_in_training) if role else False,
                    "role_why": role.why if role else "no video recorded in the marks header",
                    "role_at_mark_time": mark.get("clip_role"),
                }
            )
    return out


def bucket(marks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "usable": [],
        "seen_in_training": [],
        "quarantined": [],
    }
    for m in marks:
        if m["clip_role"] in USABLE_ROLES:
            buckets["usable"].append(m)
        elif m["clip_role"] in TRAINING_ROLES:
            buckets["seen_in_training"].append(m)
        else:
            buckets["quarantined"].append(m)
    return buckets


def summarise(marks: list[dict[str, Any]]) -> dict[str, Any]:
    stored = Counter(m["verdict"] for m in marks)
    verdicts = Counter(m.get("effective_verdict", m["verdict"]) for m in marks)
    correct = verdicts.get("correct", 0)
    wrong_class = verdicts.get("wrong_class", 0)
    false_alarm = verdicts.get("false_alarm", 0)
    real_object = correct + wrong_class
    judged = real_object + false_alarm
    return {
        "n_marks": len(marks),
        "verdicts": dict(verdicts),
        "verdicts_as_stored": dict(stored),
        "n_clips": len({m["video"] for m in marks if m["video"]}),
        # Was there a real object in the marked event at all?
        "detection_precision": (real_object / judged) if judged else None,
        # Of the real objects, how many were given the right name?
        "class_precision": (correct / real_object) if real_object else None,
        "n_wrong_class": wrong_class,
        "wrong_class_pairs": dict(
            Counter(
                str(m.get("true_class"))
                for m in marks
                if m.get("effective_verdict", m["verdict"]) == "wrong_class"
            )
        ),
        "noticed_misses": verdicts.get("missed", 0),
        "true_class_counts": dict(Counter(m["true_class"] for m in marks if m["true_class"])),
        "false_alerts_per_hour": None,
        "why_no_rate": (
            "An alarm that never came cannot be marked, so marks under-count misses by an "
            "unknown amount; any rate computed from them is optimistic. Use a scored run over "
            "a labelled clip set for a rate."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=Path, default=SNAPSHOT_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "labels.json")
    a = ap.parse_args()

    marks = collect(a.snapshots)
    buckets = bucket(marks)
    payload = {
        "_comment": (
            "Operator marks reduced to a labelled set. Buckets are decided by the clip's split "
            "role (eval.video_roles), not by hand. Only the `usable` bucket may choose a "
            "threshold, and only through an experiment with its own pre-registration."
        ),
        "snapshot_root": str(a.snapshots),
        "totals": summarise(marks),
        "buckets": {
            name: {
                "policy": {
                    "usable": "a threshold may be chosen from these (roles dev/val)",
                    "seen_in_training": (
                        "usable, but the detector was fitted on these frames: optimistic"
                    ),
                    "quarantined": (
                        "role test (rule 11) or unrecorded: kept as a record, never used to "
                        "choose anything"
                    ),
                }[name],
                "summary": summarise(rows),
                "by_clip": {
                    v: dict(
                        Counter(
                            m.get("effective_verdict", m["verdict"])
                            for m in rows
                            if m["video"] == v
                        )
                    )
                    for v in sorted({m["video"] for m in rows if m["video"]})
                },
                "marks": rows,
            }
            for name, rows in buckets.items()
        },
        "conflicts": sorted(
            {
                m["video"]
                for m in marks
                if m.get("role_at_mark_time") not in (None, m["clip_role"])
            }
        ),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    t = payload["totals"]
    print(f"{t['n_marks']} marks over {t['n_clips']} clips: {t['verdicts']}")
    for name, rows in buckets.items():
        s = summarise(rows)
        dp, cp = s["detection_precision"], s["class_precision"]
        fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        print(
            f"  {name:17s} {s['n_marks']:4d} marks, {s['n_clips']} clips, "
            f"detection precision {fmt(dp)}, class precision {fmt(cp)}, "
            f"wrong class {s['n_wrong_class']}, noticed misses {s['noticed_misses']}"
        )
        if s["wrong_class_pairs"]:
            print(f"                    really was: {s['wrong_class_pairs']}")
    if payload["conflicts"]:
        print(f"  role changed since the mark was made: {payload['conflicts']}")
    print("no rate computed, by design: " + t["why_no_rate"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
