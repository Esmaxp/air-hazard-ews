"""FastAPI + WebSocket backend for the fused video+radar demo (T-5-01/T-5-05,
ADR-005). Local-only: no auth, no external hosting.

Endpoints:
- `GET  /api/health`                  liveness check.
- `POST /api/video/upload`            stores a video picked in the browser's
  file dialog under `data/uploads/` and returns its path.
- `GET  /api/videos`                  lists `data/video/` and `data/uploads/`.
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
import re
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from airews.stream.fixed_session import SNAPSHOT_ROOT, FixedSession
from airews.stream.session import DEFAULT_MAX_WIDTH_PX, FusedSession
from airews.stream.video_source import VideoSource, VideoSourceError, resize_for_wire
from airews.stream.wire import encode_scalar_field_db, stream_message_to_wire
from airews.stream.zone import ZonePolygon
from airews.video.errors import VideoFrontEndError

logger = logging.getLogger("airews.stream")

REPO_ROOT = Path(__file__).resolve().parents[3]
APPS_WEB_DIR = REPO_ROOT / "apps" / "web"
# Both under the gitignored /data/ folder.
VIDEO_LIBRARY_DIR = REPO_ROOT / "data" / "video"
UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
UPLOAD_CHUNK_BYTES = 1 << 20

app = FastAPI(title="airews video+radar fused demo (local only)")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _safe_upload_name(filename: str) -> str:
    """Basename only, with unsafe characters replaced. Rejects names that
    would escape the upload folder or carry a non-video extension."""
    base = Path(filename.replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._ ()-]", "_", Path(base).stem).strip(" .")
    ext = Path(base).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise ValueError(f"unsupported file type '{ext or '(none)'}'; allowed: {allowed}")
    if not stem:
        raise ValueError("empty file name")
    return stem + ext


@app.post("/api/video/upload")
async def video_upload(file: Annotated[UploadFile, File()]) -> JSONResponse:
    """Store a video picked in the browser's file dialog under
    `data/uploads/` (gitignored: instructor videos are used live only and
    never committed, CLAUDE.md rule 8) and return its server-side path."""
    try:
        name = _safe_upload_name(file.filename or "")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / name
    tmp = dest.with_name(dest.stem + ".part" + dest.suffix)  # keep the video extension for OpenCV
    try:
        with tmp.open("wb") as fh:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                fh.write(chunk)
        try:
            VideoSource(tmp).close()  # must decode as a video before we keep it
        except VideoSourceError as exc:
            return JSONResponse({"error": f"not a readable video: {exc}"}, status_code=400)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
        await file.close()
    return JSONResponse({"path": str(dest), "name": name})


@app.get("/api/videos")
def list_videos() -> JSONResponse:
    """Ready-made clips (`data/video/`) and earlier uploads (`data/uploads/`)."""
    items = []
    for group, folder in (("clips", VIDEO_LIBRARY_DIR), ("uploads", UPLOAD_DIR)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir(), key=lambda q: q.name.lower()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                items.append(
                    {
                        "group": group,
                        "name": p.name,
                        "path": str(p),
                        "size_mb": round(p.stat().st_size / 1e6, 1),
                    }
                )
    return JSONResponse({"videos": items})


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


def _wire_with_fixed_db_scale(message):
    """Wire form of a message whose radar image uses a fixed dB window (see wire.py)."""
    wire = stream_message_to_wire(message)
    frame = getattr(message, "frame", None)
    if frame is not None and getattr(frame, "scale", None) == "linear_power" and wire.get("frame"):
        wire["frame"]["image"] = encode_scalar_field_db(frame.image)
    return wire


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
                {"type": "frame", "message": _wire_with_fixed_db_scale(message), "stages": stages}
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


@app.websocket("/ws/fixed")
async def ws_fixed(websocket: WebSocket) -> None:
    """Default demo path: whole-frame detector + warning engine (fixed camera only)."""
    await websocket.accept()
    session: FixedSession | None = None
    try:
        raw = await websocket.receive_json()
        if raw.get("type") != "start":
            await websocket.send_json({"type": "error", "message": "first message must be start"})
            return
        try:
            control = StartControl.model_validate(raw)
            session = FixedSession(
                control.video_path,
                ZonePolygon(points_xy_px=control.zone_polygon_xy),
                realtime=control.realtime,
            )
        except (ValidationError, VideoSourceError, FileNotFoundError, OSError) as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            return
        await websocket.send_json({"type": "started", **session.info})

        async def reader() -> None:  # false-alarm marks and stop arrive while frames stream
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "false_alarm" and session is not None:
                    session.mark_false_alarm(int(msg["event_id"]))
                elif msg.get("type") == "stop" and session is not None:
                    session.request_stop()

        import asyncio

        task = asyncio.create_task(reader())
        loop = asyncio.get_running_loop()
        it = session.run()
        while True:
            msg = await loop.run_in_executor(None, next, it, None)
            if msg is None:
                break
            await websocket.send_json(msg)
        task.cancel()
    except WebSocketDisconnect:
        logger.info("client disconnected from /ws/fixed")
    except Exception as exc:  # noqa: BLE001
        logger.exception("fixed session failed")
        try:
            await websocket.send_json({"type": "error", "message": f"session failed: {exc}"})
        except Exception:
            pass
    finally:
        if session is not None:
            session.request_stop()
        try:
            await websocket.send_json({"type": "ended"})
        except Exception:
            pass


SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_ROOT)), name="snapshots")


if APPS_WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(APPS_WEB_DIR), html=True), name="web")
