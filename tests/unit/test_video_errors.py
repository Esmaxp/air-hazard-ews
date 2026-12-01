"""Error messages must be plain-English and user-facing, never a traceback
dump (T-5-00 acceptance criteria)."""

from __future__ import annotations

from airews.video.errors import (
    CameraMotionTooFastError,
    EmptyVideoError,
    InvalidZoneError,
    VideoFrontEndError,
    VideoUnreadableError,
)

ALL_ERRORS = [
    VideoUnreadableError("some/path.mp4"),
    EmptyVideoError("some/path.mp4"),
    InvalidZoneError("only 2 points given"),
    CameraMotionTooFastError("only 3 ORB matches found"),
]


def test_all_are_video_front_end_errors():
    for err in ALL_ERRORS:
        assert isinstance(err, VideoFrontEndError)


def test_messages_are_readable_not_tracebacks():
    for err in ALL_ERRORS:
        msg = str(err)
        assert msg, f"{type(err).__name__} has an empty message"
        assert "Traceback" not in msg
        assert "  File \"" not in msg
        # Plain-English clue words a user-facing message should carry.
        assert any(w in msg.lower() for w in ("video", "zone", "polygon", "camera", "motion"))
