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
