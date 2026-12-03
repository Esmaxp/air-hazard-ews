"""JSON wire encoding for `StreamMessage` over the WebSocket (T-5-01).

`contracts/stream.py` deliberately leaves the wire format to demo-web
("JSON encoding of arrays for the WebSocket is defined by demo-web at
Step 1; this contract fixes the content, not the wire format."). This
module is that definition.

Assumptions:
- [A] `numpy.ndarray` fields are the only values pydantic's default JSON
  mode cannot serialize (`contracts._base.Array`); every other field is
  JSON-native once a contract model is dumped with `mode="python"`.
- [A] A `(H, W, 3) uint8` array (an RGB image) is encoded as a base64
  JPEG by default.
- [A] A 2-D numeric array is encoded as a base64 PNG after a min-max
  normalization to 8-bit grayscale purely for transport/display;
  `vmin`/`vmax` are carried alongside so a consumer can reconstruct the
  original scale.
- [A] Any other ndarray shape/dtype falls back to a plain nested-list
  payload with its dtype and shape.
- [A] RGB channel order in, RGB channel order out for images.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Literal

import cv2
import numpy as np

from contracts.stream import StreamMessage

ImageFormat = Literal["jpeg", "png"]

_NDARRAY_KIND = "ndarray"
_IMAGE_KIND = "image"
_SCALAR_FIELD_KIND = "scalar_field_image"


def _is_rgb_image(arr: np.ndarray) -> bool:
    return arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8


def _is_scalar_field(arr: np.ndarray) -> bool:
    return arr.ndim == 2 and np.issubdtype(arr.dtype, np.number)


def _encode_rgb_image(
    arr: np.ndarray, image_format: ImageFormat, jpeg_quality: int
) -> dict[str, Any]:
    bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
    if image_format == "jpeg":
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    else:
        ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("failed to encode RGB image array for the wire")
    return {
        "__kind__": _IMAGE_KIND,
        "format": image_format,
        "shape": list(arr.shape),
        "data_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
    }


def encode_scalar_field(arr: np.ndarray) -> dict[str, Any]:
    """Render any 2-D numeric array as an 8-bit grayscale PNG for display."""
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        # Fast path (masks, label maps, gray frames): no NaN/inf possible.
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        if arr.dtype == np.uint8 and vmin == 0.0 and vmax == 255.0:
            normalized = np.ascontiguousarray(arr)
        else:
            scaled = (arr.astype(np.float32) - vmin) * np.float32(255.0 / (vmax - vmin))
            normalized = np.clip(scaled, 0, 255).astype(np.uint8)
    else:
        finite = np.asarray(arr, dtype=np.float64)
        mask = np.isfinite(finite)
        vmin = float(finite[mask].min()) if mask.any() else 0.0
        vmax = float(finite[mask].max()) if mask.any() else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        normalized = np.zeros_like(finite, dtype=np.uint8)
        normalized[mask] = np.clip((finite[mask] - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(
            np.uint8
        )
    ok, buf = cv2.imencode(".png", normalized)
    if not ok:
        raise ValueError("failed to encode scalar field array for the wire")
    return {
        "__kind__": _SCALAR_FIELD_KIND,
        "format": "png",
        "shape": list(arr.shape),
        "vmin": vmin,
        "vmax": vmax,
        "data_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
    }


def encode_scalar_field_db(
    arr_linear: np.ndarray, lo_db: float = -5.0, hi_db: float = 35.0
) -> dict[str, Any]:
    """Linear power -> dB, mapped onto a FIXED window and sent as an 8-bit PNG.

    `encode_scalar_field` rescales every frame to its own min/max, so one strong target
    turns the noise floor black and the colours mean something different each frame. Here
    the window is the same for every frame: 0 dB is the noise floor (the demo normalises
    noise power to 1.0), `lo_db`..`hi_db` is what the legend shows. Values outside clip.
    """
    arr = np.asarray(arr_linear, dtype=np.float64)
    db = 10.0 * np.log10(np.maximum(arr, 1e-6))
    norm = np.rint(np.clip((db - lo_db) / (hi_db - lo_db) * 255.0, 0, 255)).astype(np.uint8)
    ok, buf = cv2.imencode(".png", norm)
    if not ok:
        raise ValueError("failed to encode dB field for the wire")
    return {
        "__kind__": _SCALAR_FIELD_KIND,
        "format": "png",
        "shape": list(arr.shape),
        "vmin": lo_db,
        "vmax": hi_db,
        "units": "dB re. noise floor (0 dB = noise power 1.0)",
        "data_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
    }


def _encode_ndarray(
    arr: np.ndarray, image_format: ImageFormat, jpeg_quality: int
) -> dict[str, Any]:
    if _is_rgb_image(arr):
        return _encode_rgb_image(arr, image_format, jpeg_quality)
    if _is_scalar_field(arr):
        return encode_scalar_field(arr)
    return {
        "__kind__": _NDARRAY_KIND,
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data": arr.tolist(),
    }


def _encode(value: Any, image_format: ImageFormat, jpeg_quality: int) -> Any:
    if isinstance(value, np.ndarray):
        return _encode_ndarray(value, image_format, jpeg_quality)
    if isinstance(value, dict):
        return {k: _encode(v, image_format, jpeg_quality) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v, image_format, jpeg_quality) for v in value]
    return value


def stream_message_to_wire(
    msg: StreamMessage,
    *,
    image_format: ImageFormat = "jpeg",
    jpeg_quality: int = 80,
) -> dict[str, Any]:
    """Convert a `StreamMessage` contract object into a JSON-safe dict."""
    payload = msg.model_dump(mode="python")
    return _encode(payload, image_format, jpeg_quality)


def stream_message_to_json(
    msg: StreamMessage, *, image_format: ImageFormat = "jpeg", jpeg_quality: int = 80
) -> str:
    """Convenience wrapper: `stream_message_to_wire` then `json.dumps`."""
    wire = stream_message_to_wire(msg, image_format=image_format, jpeg_quality=jpeg_quality)
    return json.dumps(wire)


def _decode_ndarray(tagged: dict[str, Any]) -> np.ndarray:
    kind = tagged.get("__kind__")
    if kind == _IMAGE_KIND:
        raw = base64.b64decode(tagged["data_b64"])
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("failed to decode RGB image array from the wire")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb)
    if kind == _SCALAR_FIELD_KIND:
        raw = base64.b64decode(tagged["data_b64"])
        gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("failed to decode scalar field array from the wire")
        vmin, vmax = tagged["vmin"], tagged["vmax"]
        denorm = vmin + (gray.astype(np.float64) / 255.0) * (vmax - vmin)
        return denorm.reshape(tagged["shape"])
    if kind == _NDARRAY_KIND:
        return np.array(tagged["data"], dtype=tagged["dtype"]).reshape(tagged["shape"])
    raise ValueError(f"unknown tagged ndarray kind: {kind!r}")


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if "__kind__" in value:
            return _decode_ndarray(value)
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def encode_stage_image(value: Any, *, max_width_px: int | None = None) -> dict[str, Any] | None:
    """Encode one debug-stage image for the stage-switcher side channel.

    Returns `None` for a stage that is unavailable, which the frontend must
    render as "stage unavailable".
    """
    if value is None:
        return None
    arr = np.asarray(value)
    if max_width_px is not None and arr.ndim in (2, 3) and arr.shape[1] > max_width_px:
        h, w = arr.shape[:2]
        scale = max_width_px / w
        new_size = (max_width_px, max(1, round(h * scale)))
        if arr.dtype == np.uint8:
            arr = cv2.resize(arr, new_size, interpolation=cv2.INTER_AREA)
        else:
            # Label maps / float fields: nearest keeps the values themselves.
            if arr.dtype == np.bool_:
                arr = arr.astype(np.uint8)
            arr = cv2.resize(arr, new_size, interpolation=cv2.INTER_NEAREST)
    if _is_rgb_image(arr):
        return _encode_rgb_image(arr, "jpeg", 80)
    if _is_scalar_field(arr):
        return encode_scalar_field(arr)
    return _encode_ndarray(arr, "png", 80)


def wire_to_stream_message(payload: dict[str, Any]) -> StreamMessage:
    """Reconstruct a `StreamMessage` from a dict produced by
    `stream_message_to_wire`. Note: round-tripping a `scalar_field_image`
    is lossy (8-bit quantization)."""
    decoded = _decode(payload)
    return StreamMessage.model_validate(decoded)


def wire_to_stream_message_json(text: str) -> StreamMessage:
    return wire_to_stream_message(json.loads(text))
