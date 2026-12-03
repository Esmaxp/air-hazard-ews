"""Tests for `airews.stream.wire`."""

from __future__ import annotations

import numpy as np

from airews.stream.wire import (
    encode_scalar_field,
    encode_stage_image,
    stream_message_to_wire,
    wire_to_stream_message,
)
from contracts.radar import RadarFrame
from contracts.stream import StreamMessage


def _make_frame(scan_id: int = 0, t_s: float = 0.0) -> RadarFrame:
    image = np.ones((4, 6), dtype=np.float64) * 2.0
    return RadarFrame(
        scan_id=scan_id,
        t_s=t_s,
        image=image,
        scale="linear_power",
        range_axis_m=np.arange(4, dtype=np.float64) * 10,
        azimuth_axis_rad=np.linspace(-0.5, 0.5, 6),
        range_cell_m=10.0,
        azimuth_cell_rad=0.2,
        noise_floor=1.0,
        radar_config_ref="test",
    )


def test_round_trip_live_message():
    msg = StreamMessage(t_s=0.1, mode="live", frame=_make_frame(t_s=0.1))
    wire = stream_message_to_wire(msg, image_format="png")
    recovered = wire_to_stream_message(wire)
    assert recovered.t_s == msg.t_s
    assert recovered.mode == msg.mode


def test_encode_scalar_field():
    arr = np.array([[0.0, 5.0], [10.0, 15.0]], dtype=np.float64)
    result = encode_scalar_field(arr)
    assert result["__kind__"] == "scalar_field_image"
    assert "data_b64" in result


def test_encode_stage_image_none():
    assert encode_stage_image(None) is None


def test_encode_stage_image_2d():
    arr = np.ones((10, 20), dtype=np.float32)
    result = encode_stage_image(arr)
    assert result is not None
    assert result["__kind__"] == "scalar_field_image"


def test_stage_images_are_downscaled_to_display_width():
    import numpy as np

    from airews.stream.wire import encode_stage_image

    labels = np.zeros((720, 1280), dtype=np.int32)
    labels[100:200, 100:300] = 7
    enc = encode_stage_image(labels, max_width_px=640)
    assert enc["shape"] == [360, 640]
    assert enc["vmax"] == 7.0  # nearest-neighbour keeps label values

    mask = np.zeros((720, 1280), dtype=np.uint8)
    assert encode_stage_image(mask, max_width_px=640)["shape"] == [360, 640]
    assert encode_stage_image(mask)["shape"] == [720, 1280]


def test_db_field_uses_a_fixed_window_so_colours_do_not_drift_between_frames():
    """Per-frame min/max scaling turned the noise black next to a strong target and let one
    colour mean different levels each frame. The dB encoder must not depend on the frame."""
    import base64

    import cv2

    from airews.stream.wire import encode_scalar_field_db

    def decode(d):
        raw = np.frombuffer(base64.b64decode(d["data_b64"]), np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)

    quiet = np.ones((6, 6))  # pure noise floor, 0 dB
    loud = np.ones((6, 6))
    loud[2, 2] = 1000.0  # +30 dB target
    a, b = encode_scalar_field_db(quiet), encode_scalar_field_db(loud)
    assert (a["vmin"], a["vmax"]) == (b["vmin"], b["vmax"]) == (-5.0, 35.0)
    ia, ib = decode(a), decode(b)
    assert ia[0, 0] == ib[0, 0], "the same noise cell must get the same colour in both frames"
    assert ib[0, 0] == round(5 / 40 * 255) and ib[2, 2] == round(35 / 40 * 255)
    assert ib[2, 2] > ib[0, 0] > 0, "noise stays visible (not crushed to black) next to a target"
    assert "dB" in b["units"]
