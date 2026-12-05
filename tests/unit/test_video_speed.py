"""The two speed changes of 2026-12-05, and the boundary each one must not cross.

Measured on a GTX 1650 Max-Q before the change, per processed frame:

| clip                 | read+cvt of skipped frames | detect | jpeg | total |
|----------------------|---------------------------:|-------:|-----:|------:|
| 1280x720  @ 30 fps   |                     8.4 ms | 52.6ms | 5.3  |  ~67  |
| 3840x2160 @ 25 fps   |                    35.8 ms | 143.7  | 8.5  | ~224  |

At a 10 fps target the budget is 100 ms, so the 4K clip ran at about 4.5 fps - which is what
"the video got much slower" was. Two changes, each with a different guarantee:

1. `VideoSource.frames(stride)` advances skipped frames with `grab()`. Exact: the frames that
   are yielded are decoded as before.
2. `FixedCameraDetector(fast_upload=True)` converts uint8 -> float on the device. 118.8 ->
   50.5 ms on a 4K frame, but NOT bit-identical on CUDA, so it is opt-in and the demo is the
   only caller. These tests pin that it is off by default.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.stream.video_source import VideoSource

cv2 = pytest.importorskip("cv2")


def _write_clip(path, n_frames: int, fps: float = 30.0, size=(64, 48)):
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        # Frame i is a flat grey of value i, so a decoded frame names its own index.
        vw.write(np.full((h, w, 3), i, np.uint8))
    vw.release()
    return path


def test_stride_yields_every_nth_frame_and_numbers_them_by_source_index(tmp_path):
    clip = _write_clip(tmp_path / "c.mp4", 12)
    with VideoSource(clip) as src:
        idxs = [idx for _rgb, idx, _t in src.frames(3)]
    assert idxs == [0, 3, 6, 9], "the index must stay the SOURCE frame number"
    with VideoSource(clip) as src:
        times = [round(t, 4) for _rgb, _i, t in src.frames(3)]
    assert times == [0.0, 0.1, 0.2, 0.3], "t_s stays source time, so events keep their clock"


def test_the_yielded_frames_are_the_same_ones_the_old_loop_processed(tmp_path):
    """`frames(stride)` must select exactly what `frames()` + `if idx % stride: continue` did,
    and decode them identically - grab() may only skip, never change a kept frame."""
    clip = _write_clip(tmp_path / "c.mp4", 10)
    with VideoSource(clip) as src:
        old = [(idx, rgb.copy()) for rgb, idx, _t in src.frames() if idx % 2 == 0]
    with VideoSource(clip) as src:
        new = [(idx, rgb.copy()) for rgb, idx, _t in src.frames(2)]
    assert [i for i, _ in old] == [i for i, _ in new]
    for (_i, a), (_j, b) in zip(old, new, strict=True):
        assert np.array_equal(a, b)


def test_stride_one_is_the_old_behaviour(tmp_path):
    clip = _write_clip(tmp_path / "c.mp4", 5)
    with VideoSource(clip) as src:
        assert [i for _r, i, _t in src.frames(1)] == [0, 1, 2, 3, 4]
    with VideoSource(clip) as src:
        assert [i for _r, i, _t in src.frames()] == [0, 1, 2, 3, 4]


def test_a_stride_past_the_end_stops_cleanly(tmp_path):
    clip = _write_clip(tmp_path / "c.mp4", 4)
    with VideoSource(clip) as src:
        assert [i for _r, i, _t in src.frames(10)] == [0]  # grab() runs out, no error


def test_stride_must_be_at_least_one(tmp_path):
    clip = _write_clip(tmp_path / "c.mp4", 3)
    with VideoSource(clip) as src, pytest.raises(ValueError, match="stride must be >= 1"):
        list(src.frames(0))


# ---------------------------------------------------------------- the detector's upload path


def _bare_detector(fast: bool):
    """A detector object with only what `_to_input` needs: no weights, no model, no CUDA."""
    from airews.detect.runtime import FixedCameraDetector

    torch = pytest.importorskip("torch")
    det = object.__new__(FixedCameraDetector)
    det._torch = torch
    det.device = "cpu"
    det.fast_upload = fast
    return det, torch


def test_both_upload_paths_agree_on_the_cpu():
    """The deviation is a CUDA property (it compiles /255 as a multiply by the reciprocal),
    not a different computation. On the CPU the two paths must be bit-identical, which pins
    the shape, the channel order and the scale of the fast path."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8)
    slow, torch = _bare_detector(False)
    fast, _ = _bare_detector(True)
    a, b = slow._to_input(frame), fast._to_input(frame)
    assert a.shape == (3, 12, 20) and tuple(b.shape) == (3, 12, 20)
    assert torch.equal(a, b)
    assert float(a.max()) <= 1.0


def test_fast_upload_is_off_by_default_everywhere_but_the_demo():
    """Every reported detector number (benign_eval, clip_behaviour, warning_eval, the frozen
    test runs) was produced on the default path, so the default must stay exact."""
    from airews.detect import runtime

    pytest.importorskip("torch")
    import inspect

    assert inspect.signature(runtime.FixedCameraDetector.__init__).parameters[
        "fast_upload"
    ].default is False
    assert inspect.signature(runtime.FixedCameraDetector.shared).parameters[
        "fast_upload"
    ].default is False
    # ...and the one caller that opts in says so in its own info(), so the UI can show it.
    import airews.stream.fixed_session as fs

    src = inspect.getsource(fs)
    assert "fast_upload=True" in src and '"fast_upload"' in src


def test_shared_does_not_hand_back_a_detector_with_the_wrong_upload_path(monkeypatch):
    """One cache keyed only by the weights path would serve the demo's fast detector to an
    evaluation script that asked for the exact one."""
    from airews.detect import runtime

    made: list[bool] = []

    class Stub:
        def __init__(self, weights, *, fast_upload=False):
            made.append(fast_upload)
            self.fast_upload = fast_upload

    monkeypatch.setattr(runtime, "_SHARED", {})
    monkeypatch.setattr(runtime.FixedCameraDetector, "__new__", lambda cls, *a, **k: Stub(*a, **k))
    a = runtime.FixedCameraDetector.shared("w.pth", fast_upload=True)
    b = runtime.FixedCameraDetector.shared("w.pth", fast_upload=False)
    c = runtime.FixedCameraDetector.shared("w.pth", fast_upload=True)
    assert made == [True, False], "one object per (weights, flag), built once each"
    assert a is c and a is not b
    assert a.fast_upload is True and b.fast_upload is False
