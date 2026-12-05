"""Record a radar session to disk and play it back (SC6's replay half, ADR-010 amendment).

A live session writes every message it sends to `data/sessions/<session_id>/radar.jsonl`,
one JSON object per line, plus a `meta.json` that records what produced it (scenario set,
seed, first scene index, config hashes, the operating-point file, the git commit). Replay
re-reads that file and streams it back through the same endpoint and the same page, with
`mode` rewritten to `"replay"` so the UI can never show a recording as live.

Why a file and not a re-run: a replay must be byte-stable even if the chain, the thresholds
or the generator change. Re-running the simulator would reproduce a *new* measurement; a
recording reproduces *that* demo, which is what a presentation needs when the live loop
fails. `data/` is git-ignored, so no session is ever committed.

Assumptions:
- [A] `session_id` is the local start time (`%Y%m%d-%H%M%S`), with `-2`, `-3`, ... appended
  if two sessions start inside the same second. It is also the folder name, so it is
  validated against a strict pattern before being joined to a path.
- [A] A session folder with no `radar.jsonl` is listed with `messages: 0`, not hidden: a
  crashed session should be visible, not silently absent.
- `root=None` means "read `SESSION_ROOT` now", not "the value it had at import": a default
  argument is bound once, which would make the folder impossible to redirect in a test.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SESSION_ROOT = REPO_ROOT / "data" / "sessions"
MESSAGES_NAME = "radar.jsonl"
META_NAME = "meta.json"
SESSION_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}(-[0-9]+)?$")


class ReplayError(RuntimeError):
    """The requested session does not exist or holds no messages."""


def _new_session_dir(root: Path) -> tuple[str, Path]:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    session_id, n = stamp, 1
    while (root / session_id).exists():
        n += 1
        session_id = f"{stamp}-{n}"
    path = root / session_id
    path.mkdir(parents=True)
    return session_id, path


class RadarRecorder:
    """Append-only writer for one live session. Close it in a `finally`."""

    def __init__(self, meta: dict[str, Any], root: Path | None = None) -> None:
        root = Path(root) if root is not None else SESSION_ROOT
        root.mkdir(parents=True, exist_ok=True)
        self.session_id, self.dir = _new_session_dir(root)
        self.n_messages = 0
        (self.dir / META_NAME).write_text(
            json.dumps({"session_id": self.session_id, **meta}, indent=2), encoding="utf-8"
        )
        self._fh = (self.dir / MESSAGES_NAME).open("w", encoding="utf-8", newline="\n")

    def write(self, msg: dict[str, Any]) -> None:
        self._fh.write(json.dumps(msg, sort_keys=True) + "\n")
        self.n_messages += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
        meta_path = self.dir / META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["n_messages"] = self.n_messages
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def session_dir(session_id: str, root: Path | None = None) -> Path:
    """Validate `session_id` as a plain session name and return its folder."""
    if not SESSION_ID_RE.match(session_id):
        raise ReplayError(f"not a session id: {session_id!r}")
    path = (Path(root) if root is not None else SESSION_ROOT) / session_id
    if not path.is_dir():
        raise ReplayError(f"no such session: {session_id}")
    return path


def list_sessions(root: Path | None = None) -> list[dict[str, Any]]:
    """Recorded sessions, newest first, with what `meta.json` recorded about each."""
    root = Path(root) if root is not None else SESSION_ROOT
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(root.iterdir(), reverse=True):
        if not d.is_dir() or not SESSION_ID_RE.match(d.name):
            continue
        meta: dict[str, Any] = {}
        meta_file = d / META_NAME
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {"error": "meta.json is not readable"}
        msg_file = d / MESSAGES_NAME
        out.append(
            {
                "session_id": d.name,
                "messages": meta.get("n_messages", 0),
                "size_mb": round(msg_file.stat().st_size / 1e6, 1) if msg_file.is_file() else 0.0,
                "source_name": meta.get("source_name"),
                "scenario_set_id": meta.get("scenario_set_id"),
                "git_commit": meta.get("git_commit"),
                "started_at": meta.get("started_at"),
            }
        )
    return out


def read_meta(session_id: str, root: Path | None = None) -> dict[str, Any]:
    path = session_dir(session_id, root) / META_NAME
    if not path.is_file():
        raise ReplayError(f"session {session_id} has no {META_NAME}")
    return json.loads(path.read_text(encoding="utf-8"))


def replay_messages(session_id: str, root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield the recorded messages with `mode` forced to "replay".

    Deterministic by construction: the same file always yields the same objects in the
    same order, so two playbacks are message-identical (`tests/unit/test_radar_replay.py`
    compares the sha256 of both streams).
    """
    path = session_dir(session_id, root) / MESSAGES_NAME
    if not path.is_file():
        raise ReplayError(f"session {session_id} has no {MESSAGES_NAME}")
    n = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("type") in ("snapshot", "started"):
                msg["mode"] = "replay"
            msg["replay_session_id"] = session_id
            n += 1
            yield msg
    if n == 0:
        raise ReplayError(f"session {session_id} holds no messages")
