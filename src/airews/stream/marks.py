"""Operator marks: the owner's true/false judgement of what the camera tab reported.

Owner decision 2026-12-05: the calibration panel goes on the **camera** tab (real footage,
no labels) and a mark is a **label only** - it never changes a threshold live. The radar tab
does not get one, because its scene comes from `generate_scenario` and the H1 truth is already
in the oracle: a hand mark there would measure the operator's agreement with a label the code
already has, and re-choosing a threshold from a handful of eyeballed scenes would replace E1's
200-scenario measurement with strictly weaker evidence.

A mark is one append-only JSON line in `data/snapshots/<session_id>/marks.jsonl`, beside the
`events.jsonl` the session already writes. Every line carries what is needed to use it later
as evidence (SC5) and to refuse to use it where that would break a rule (rule 11):

- the judgement: `verdict` in `VERDICTS`, optional `true_class`, optional free-text `note`
- what it is about: `event_id` (for a raised event) or `t_s` (for a `missed` mark)
- what produced the thing being judged: clip path, model, score threshold, warning config,
  session id - stamped once in the session header line
- **the clip's split role**, resolved through `eval.video_roles` at mark time, with
  `usable_for_tuning` already decided. A mark on a `test` clip is still written - it is
  quarantined, not discarded, exactly as KTH recording 3 was.

What a mark can and cannot measure, stated here so an export cannot quietly imply otherwise:
marks are made by a person watching, so they see raised alarms and can judge those
(**precision**). An alarm that never came cannot be marked, so marks alone can never measure
**recall** - and a false-alert rate computed from marks is systematically optimistic. The
`missed` verdict exists so a noticed miss can be written down, but a noticed miss is still
only the misses that were noticed.

Assumptions:
- [A] One mark per event wins: a later mark on the same `event_id` supersedes the earlier one
  when the log is reduced (`reduce_marks`), and both lines stay on disk.
- [A] `true_class` vocabulary is the detector's four classes plus `cloud`, `other` and
  `nothing` (for "there was no object there at all"). `cloud` is not a detector class; it is
  the commonest false positive this project has measured, so it gets its own value instead of
  being flattened into `other`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from airews.detect.data import CLASSES
from airews.eval.video_roles import resolve_role

MARKS_NAME = "marks.jsonl"

Verdict = Literal["correct", "wrong_class", "false_alarm", "missed"]
# `wrong_class` is separate from `false_alarm` on purpose, and the separation was forced by
# the owner's first 15 marks: 6 of 8 marks stored as `false_alarm` carried a `true_class` that
# is itself a detector class ("it IS a drone, you called it an airplane"). Merging the two
# would poison any labelled set built from marks - counted as false positives, class errors
# push the score threshold UP and suppress exactly the drones the project exists to warn about.
VERDICTS: tuple[str, ...] = ("correct", "wrong_class", "false_alarm", "missed")
# Detector classes first, then the judgements the detector has no label for.
TRUE_CLASSES: tuple[str, ...] = (*CLASSES, "cloud", "other", "nothing")


class MarkError(ValueError):
    """A mark that cannot be stored as written."""


@dataclass(frozen=True)
class Mark:
    verdict: Verdict
    event_id: int | None = None
    t_s: float | None = None
    true_class: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise MarkError(f"unknown verdict {self.verdict!r}; use one of {VERDICTS}")
        if self.true_class is not None and self.true_class not in TRUE_CLASSES:
            raise MarkError(f"unknown true_class {self.true_class!r}; use one of {TRUE_CLASSES}")
        if self.verdict == "missed":
            if self.t_s is None:
                raise MarkError("a 'missed' mark needs t_s: there is no event to point at")
        elif self.event_id is None:
            raise MarkError(f"a '{self.verdict}' mark needs event_id")
        if self.verdict == "wrong_class" and self.true_class is None:
            raise MarkError(
                "a 'wrong_class' mark needs true_class: it says the object is real and the "
                "name is wrong, so the right name is the whole content of the mark"
            )
        if self.note is not None and len(self.note) > 500:
            raise MarkError("note is longer than 500 characters")


class MarkLog:
    """Append-only writer for one session's marks. The session owns the folder."""

    def __init__(self, session_dir: Path, header: dict[str, Any] | None = None) -> None:
        self.dir = Path(session_dir)
        self.path = self.dir / MARKS_NAME
        self._header_written = self.path.is_file()
        self._header = header or {}
        self.n_marks = 0

    @property
    def header(self) -> dict[str, Any]:
        """What was being judged (clip, role, model, config). Read-only copy."""
        return dict(self._header)

    def _append(self, record: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def _ensure_header(self) -> None:
        if self._header_written:
            return
        self._append(
            {
                "record": "marks_header",
                "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                **self._header,
            }
        )
        self._header_written = True

    def write(self, mark: Mark) -> dict[str, Any]:
        """Append one mark and return the stored record (so the UI can echo the role back)."""
        self._ensure_header()
        record = {
            "record": "mark",
            "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "verdict": mark.verdict,
            "event_id": mark.event_id,
            "t_s": None if mark.t_s is None else round(float(mark.t_s), 3),
            "true_class": mark.true_class,
            "note": mark.note,
            **{k: self._header.get(k) for k in ("video", "clip_role", "usable_for_tuning")},
        }
        self._append(record)
        self.n_marks += 1
        return record


def session_header(
    *,
    session_id: str,
    video: str,
    model: str | None,
    score_threshold: float | None,
    warning_config: dict[str, Any] | None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Everything a later export needs about what was being judged, including the clip role."""
    role = resolve_role(video)
    return {
        "session_id": session_id,
        "video": video,
        "clip_basename": role.basename,
        "clip_role": role.role,
        "usable_for_tuning": role.usable_for_tuning,
        "seen_in_training": role.seen_in_training,
        "role_why": role.why,
        "role_matched_in": list(role.matched_in),
        "role_conflict": role.conflict,
        "model": model,
        "score_threshold": score_threshold,
        "warning_config": warning_config,
        "git_commit": git_commit,
        "marks_are_labels_only": True,
        "limits": (
            "Marks judge raised events, so they measure precision. A missing alarm cannot be "
            "marked, so marks never measure recall and a rate computed from them is optimistic."
        ),
    }


SESSION_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}$")


def append_mark_for_session(
    session_id: str, mark: Mark, snapshot_root: Path | str
) -> dict[str, Any]:
    """Store one mark against a session folder, with no live session object.

    Why this exists: the first version of the panel sent marks over the session's WebSocket,
    and the clips are 6-30 s long. By the time you have looked at an event thumbnail and
    decided, the clip has ended and the socket is closed, so every mark was silently dropped.
    Judging what you just watched must not require the player to still be running.

    The header is rebuilt from the `record: "session"` line the session already wrote to
    `events.jsonl`, so a mark carries the same clip, model, threshold and warning config as a
    mark made while streaming - and `session_header` re-resolves the clip role here too, so
    rule 11 is applied at mark time either way.
    """
    if not SESSION_ID_RE.match(session_id):
        raise MarkError(f"not a session id: {session_id!r}")
    sdir = Path(snapshot_root) / session_id
    if not sdir.is_dir():
        raise MarkError(f"no such session: {session_id}")
    info: dict[str, Any] = {}
    for rec in read_marks(sdir / "events.jsonl"):  # same JSON-lines shape
        if rec.get("record") == "session":
            info = rec
            break
    if not info.get("video"):
        raise MarkError(f"session {session_id} has no recorded video; cannot stamp a mark")
    header = session_header(
        session_id=session_id,
        video=str(info["video"]),
        model=info.get("model"),
        score_threshold=info.get("score_threshold"),
        warning_config=info.get("warning_config"),
        git_commit=info.get("git_commit"),
    )
    record = MarkLog(sdir, header).write(mark)
    # How many marks are now in the file. The owner's question was "did it even register?",
    # and a count read back from disk answers it on screen instead of in a log.
    record["marks_in_file"] = sum(
        1 for r in read_marks(sdir / MARKS_NAME) if r.get("record") == "mark"
    )
    return record


def read_marks(path: Path) -> Iterator[dict[str, Any]]:
    """Yield every record of one `marks.jsonl`, header included, in file order."""
    path = Path(path)
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def reduce_marks(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Latest mark per event wins; `missed` marks are all kept (each is its own observation).

    Order is file order, which is chronological because the log is append-only.
    """
    by_event: dict[int, dict[str, Any]] = {}
    missed: list[dict[str, Any]] = []
    for r in records:
        if r.get("record") != "mark":
            continue
        if r["verdict"] == "missed":
            missed.append(r)
        elif r.get("event_id") is not None:
            by_event[int(r["event_id"])] = r
    return [*by_event.values(), *missed]
