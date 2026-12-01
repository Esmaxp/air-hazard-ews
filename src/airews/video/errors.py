"""User-facing errors for the video front end.

Design rule (T-5-00 acceptance): unsupported input must produce a clear,
user-facing failure message, never a raw exception/traceback bubbling out of
OpenCV or a contract validator. `demo-web` is expected to catch
`VideoFrontEndError` and show `str(exc)` directly to the user; it is written
to already be presentable (no stack traces, no internal variable names).

[A] "Clear message" here means: plain English, names the file/parameter at
fault, and suggests what to check. It does not mean recoverable; callers
should stop the stream on these errors.
"""

from __future__ import annotations


class VideoFrontEndError(Exception):
    """Base class for every user-facing failure of the video front end."""


class VideoUnreadableError(VideoFrontEndError):
    """The video file could not be opened or decoded at all."""

    def __init__(self, path: str, detail: str = "") -> None:
        msg = (
            f"could not open video '{path}' for reading. "
            "Check the file path, that the file is not corrupted, and that "
            "its codec is supported by the installed OpenCV build."
        )
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)
        self.path = path


class EmptyVideoError(VideoFrontEndError):
    """The video opened but produced zero decodable frames."""

    def __init__(self, path: str) -> None:
        super().__init__(
            f"video '{path}' contains no readable frames; nothing to process."
        )
        self.path = path


class InvalidZoneError(VideoFrontEndError):
    """The protected-zone polygon supplied by the user is degenerate."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            "protected-zone polygon is invalid: "
            f"{detail}. Draw a polygon with at least 3 non-collinear points "
            "inside the video frame."
        )


class CameraMotionTooFastError(VideoFrontEndError):
    """A single frame's ego-motion homography could not be trusted.

    [A] (ADR-005 Section 1) This is raised internally by
    `airews.video.ego_motion.EgoMotionCompensator._align` for one frame pair
    and is always caught inside `EgoMotionCompensator.compensate`, which
    degrades to the un-warped frame for that step instead of letting this
    escape -- "never crash" per the knowledge pack. It is still a public,
    importable error (not a private detail) so `demo-web` can show the exact
    same message in the UI when ego-motion compensation disables itself for
    the rest of a clip, and so unit tests can assert on it directly.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"camera motion too fast to align this frame: {detail}")
