"""Which split role does a video clip belong to? The single place that answers it.

`eval/kth_split.py` is the only way to get KTH recording membership; this is the same idea
for video clips, and it exists for one reason: **CLAUDE.md rule 11**. Operator marks made
while watching the demo are labels, and a label taken from a *test* clip may never choose a
threshold. That rule is only enforceable if "is this clip test data?" has one answer, computed
from the frozen records rather than from a file name.

Two records are read, in this order:

1. `src/airews/data/manifests/visual_split_v1.json` - the frozen visual split, by `relpath`
   (Halmstad videos and `video_set.md` cloud rows 17-20). Roles: `train` / `val` / `test`.
2. `docs/data_cards/video_set.md` - the data card's "Split [A]" column for every recorded
   clip, including the owner's 2026-12-04 extra uploads. Roles: `dev` / `test`.

Anything else is `unrecorded`, and that is NOT treated as safe: a clip nobody wrote down
cannot be shown to be outside the test set, so it is quarantined exactly like a test clip
(the same reasoning that quarantined KTH recording 3 rather than deleting it).

What each role may do, and why (`TUNING_POLICY`):
- `dev`, `val`: **usable**. This is the project's validation role; thresholds are chosen here.
- `train`: usable, but flagged `seen_in_training` - the detector was fitted on these frames,
  so any accuracy read off them is optimistic, not an estimate.
- `test`: **quarantined** (rule 11: test data is scored once, by `eval-bench`, after configs
  are frozen - never tuned on).
- `unrecorded`: **quarantined**, with a message asking for the data-card row.

Assumptions:
- [A] Matching is by file **basename**, case-insensitively. The data card records bare names
  and the manifest records repo-relative paths; the owner's uploads land in `data/uploads/`
  under their original name. A basename collision between two different clips would silently
  merge their roles, so `resolve_role` reports every record it matched (`matched_in`) and
  `role_report` lists any basename that two records disagree about.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "src" / "airews" / "data" / "manifests" / "visual_split_v1.json"
VIDEO_CARD = REPO_ROOT / "docs" / "data_cards" / "video_set.md"

Role = Literal["train", "val", "dev", "test", "unrecorded"]

# When two records claim one basename, the STRICTEST claim wins, never the alphabetically
# first. Strictness is "how much does believing the other one cost": `test` first (rule 11),
# then `unrecorded`, then `train` (seen in training, so any number read off it is optimistic),
# then the two clean validation roles. Measured need for this: `video_set.md` rows 17-18 say
# `dev` while `visual_split_v1.json` says `train`, and the card's own text agrees with the
# manifest ("Rows 17 and 18 are therefore seen in training; SC8 results on them must say so").
_STRICTNESS: tuple[str, ...] = ("test", "unrecorded", "train", "val", "dev")

TUNING_POLICY: dict[str, dict[str, object]] = {
    "dev": {"usable": True, "seen_in_training": False, "why": "validation role of the video set"},
    "val": {"usable": True, "seen_in_training": False, "why": "frozen validation split"},
    "train": {
        "usable": True,
        "seen_in_training": True,
        "why": "detector was fitted on these frames; numbers here are optimistic, not estimates",
    },
    "test": {
        "usable": False,
        "seen_in_training": False,
        "why": "CLAUDE.md rule 11: test data is scored once and never tuned on",
    },
    "unrecorded": {
        "usable": False,
        "seen_in_training": False,
        "why": "no data-card row, so it cannot be shown to be outside the test set",
    },
}


@dataclass(frozen=True)
class ClipRole:
    basename: str
    role: Role
    usable_for_tuning: bool
    seen_in_training: bool
    why: str
    matched_in: tuple[str, ...]  # every record that claimed this basename
    conflict: bool  # two records disagreed


def _card_rows(text: str) -> dict[str, str]:
    """basename -> split, from every markdown table in the card that has File and Split."""
    out: dict[str, str] = {}
    file_i = split_i = None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            file_i = split_i = None  # a table ended
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if file_i is None:
            if "File" in cells and any(c.startswith("Split") for c in cells):
                file_i = cells.index("File")
                split_i = next(i for i, c in enumerate(cells) if c.startswith("Split"))
            continue
        if set("".join(cells)) <= set("-: "):  # the |---|---| separator row
            continue
        if split_i is None or max(file_i, split_i) >= len(cells):
            continue
        name, split = cells[file_i], cells[split_i].lower()
        if name.lower() in ("missing", "", "-") or split not in ("dev", "val", "train", "test"):
            continue
        out[name.lower()] = split
    return out


@lru_cache(maxsize=1)
def _records() -> tuple[dict[str, str], dict[str, str]]:
    """(manifest basename -> split, data-card basename -> split). Cached; both are frozen."""
    manifest: dict[str, str] = {}
    if MANIFEST.is_file():
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for e in data.get("entries", []):
            rel = e.get("relpath") or ""
            if rel:
                manifest[Path(rel).name.lower()] = str(e.get("split", "")).lower()
    card = _card_rows(VIDEO_CARD.read_text(encoding="utf-8")) if VIDEO_CARD.is_file() else {}
    return manifest, card


def resolve_role(video_path: str | Path) -> ClipRole:
    """The role of one clip, and what a label from it is allowed to do."""
    name = Path(str(video_path)).name
    key = name.lower()
    manifest, card = _records()
    found: list[tuple[str, str]] = []
    if key in manifest:
        found.append(("visual_split_v1.json", manifest[key]))
    if key in card:
        found.append(("docs/data_cards/video_set.md", card[key]))
    roles = {r for _src, r in found}
    conflict = len(roles) > 1
    if not found:
        role: Role = "unrecorded"
    elif conflict:
        role = next(r for r in _STRICTNESS if r in roles)  # type: ignore[assignment]
    else:
        role = found[0][1]  # type: ignore[assignment]
    pol = TUNING_POLICY.get(role, TUNING_POLICY["unrecorded"])
    why = str(pol["why"])
    if conflict:
        detail = ", ".join(f"{s}={r}" for s, r in found)
        why = f"records disagree ({detail}); taken as {role}. " + why
    return ClipRole(
        basename=name,
        role=role,
        usable_for_tuning=bool(pol["usable"]),
        seen_in_training=bool(pol["seen_in_training"]),
        why=why,
        matched_in=tuple(s for s, _r in found),
        conflict=conflict,
    )


def role_report() -> dict[str, object]:
    """Every recorded basename and its role, plus the basenames two records disagree about."""
    manifest, card = _records()
    names = sorted(set(manifest) | set(card))
    rows = {n: resolve_role(n) for n in names}
    return {
        "n_recorded": len(names),
        # No `unrecorded` key: this report only walks names that ARE recorded, so a zero
        # there would read as "nothing is unrecorded", which it cannot establish.
        "by_role": {
            r: sum(1 for v in rows.values() if v.role == r) for r in ("train", "val", "dev", "test")
        },
        "conflicts": sorted(n for n, v in rows.items() if v.conflict),
        "manifest_entries": len(manifest),
        "card_entries": len(card),
    }


def _main() -> None:  # pragma: no cover - a convenience for the owner, not part of a test
    rep = role_report()
    print(json.dumps(rep, indent=2))
    import sys

    for arg in sys.argv[1:]:
        r = resolve_role(arg)
        print(
            f"\n{r.basename}: role={r.role} usable_for_tuning={r.usable_for_tuning} "
            f"seen_in_training={r.seen_in_training}\n  matched_in={list(r.matched_in)}\n  {r.why}"
        )


if __name__ == "__main__":  # pragma: no cover
    _main()


# A basename pattern that is obviously a stock-site watermarked preview; the data card says
# those are local-only and never published. Kept here so an export can flag them in one place.
PREVIEW_RE = re.compile(r"-preview\.mp4$", re.IGNORECASE)
