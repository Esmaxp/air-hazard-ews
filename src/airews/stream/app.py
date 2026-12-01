"""FastAPI + WebSocket backend for the fused video+radar demo (T-5-01/T-5-05,
ADR-005). Local-only: no auth, no external hosting.

Endpoints:
- `GET  /api/health`                  liveness check.
- `GET  /api/video/preview?path=...`  opens the given local video just long
  enough to read its first frame and report fps/resolution.
- `WS   /ws/video`                    streams fused `StreamMessage`s.
- `GET  /`                            serves the local static frontend.

Assumptions:
- [A] Single-session local demo: the event loop is blocked while reading/
  pacing frames inside `ws_video`.
- [A] Mid-stream stop: the client sends `{"type":"stop"}` then closes the
  socket.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from airews.stream.session import DEFAULT_MAX_WIDTH_PX, FusedSession
from airews.stream.video_source import VideoSource, VideoSourceError, resize_for_wire
from airews.stream.wire import stream_message_to_wire
from airews.stream.zone import ZonePolygon
from airews.video.errors import VideoFrontEndError

logger = logging.getLogger("airews.stream")

APPS_WEB_DIR = Path(__file__).resolve().parents[3] / "apps" / "web"

app = FastAPI(title="airews video+radar fused demo (local only)")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/video/preview")
def video_preview(path: str) -> JSONResponse:
    try:
        source = VideoSource(path)
    except VideoSourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        try:
            image_rgb, _, _ = next(source.frames())
        except StopIteration:
            return JSONResponse({"error": f"video has no readable frames: {path}"}, status_code=400)
        small = resize_for_wire(image_rgb, DEFAULT_MAX_WIDTH_PX)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return JSONResponse({"error": "failed to encode preview frame"}, status_code=500)
        h, w = small.shape[:2]
        return JSONResponse(
            {
                "resolution_wh": [w, h],
                "source_fps": source.info.fps,
                "frame_count": source.info.frame_count,
                "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            }
        )
    finally:
        source.close()


class StartControl(BaseModel):
    type: Literal["start"]
    video_path: str
    zone_polygon_xy: tuple[tuple[float, float], ...] = ()
    max_fps: float = 15.0
    seed: int = 0
    record_mp4_path: str | None = None
    realtime: bool = True


@app.websocket("/ws/video")
async def ws_video(websocket: WebSocket) -> None:
    await websocket.accept()
    session: FusedSession | None = None
    try:
        raw = await websocket.receive_json()
        if raw.get("type") != "start":
            await websocket.send_json(
                {"type": "error", "message": "first message must be {'type': 'start', ...}"}
            )
            return
        try:
            control = StartControl.model_validate(raw)
        except ValidationError as exc:
            await websocket.send_json({"type": "error", "message": f"invalid start message: {exc}"})
            return
        zone = ZonePolygon(points_xy_px=control.zone_polygon_xy)
        try:
            session = FusedSession(
                control.video_path,
                zone,
                seed=control.seed,
                max_fps=control.max_fps,
                record_mp4_path=control.record_mp4_path,
                realtime=control.realtime,
            )
        except (VideoSourceError, VideoFrontEndError) as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            return
        await websocket.send_json({"type": "started", **session.info})
        for message, stages in session.run():
            await websocket.send_json(
                {"type": "frame", "message": stream_message_to_wire(message), "stages": stages}
            )
    except WebSocketDisconnect:
        logger.info("client disconnected from /ws/video")
    except Exception as exc:  # noqa: BLE001 - one bad video must never crash the server
        logger.exception("video session failed")
        try:
            await websocket.send_json({"type": "error", "message": f"session failed: {exc}"})
        except Exception:
            pass
    finally:
        if session is not None:
            session.close()
        try:
            await websocket.send_json({"type": "ended"})
        except Exception:
            pass


if APPS_WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(APPS_WEB_DIR), html=True), name="web")
