"""FastAPI + WebSocket backend for the local demo (ADR-010; the old fused motion-first
endpoint was removed, see ADR-010 amendment). Local-only: no auth, no external hosting.

Endpoints:
- `GET  /api/health`                  liveness check.
- `POST /api/video/upload`            stores a video picked in the browser's
  file dialog under `data/uploads/` and returns its path.
- `GET  /api/videos`                  lists `data/video/` and `data/uploads/`.
- `GET  /api/video/preview?path=...`  opens the given local video just long
  enough to read its first frame and report fps/resolution.
- `WS   /ws/fixed`                    fixed-camera detector + warning engine.
- `WS   /ws/radar`                    simulated radar targets (SIMULATION, no alarms).
- `GET  /`                            serves the local static frontend.

Assumptions:
- [A] Single-session local demo: the event loop is blocked while reading/
  pacing frames inside the session loop.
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
from airews.stream.radar_source import RadarTargetSource, snapshot_to_wire
from airews.stream.video_source import VideoSource, VideoSourceError, resize_for_wire
from airews.stream.zone import ZonePolygon

logger = logging.getLogger("airews.stream")

REPO_ROOT = Path(__file__).resolve().parents[3]
APPS_WEB_DIR = REPO_ROOT / "apps" / "web"
# Both under the gitignored /data/ folder.
VIDEO_LIBRARY_DIR = REPO_ROOT / "data" / "video"
UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
UPLOAD_CHUNK_BYTES = 1 << 20
DEFAULT_MAX_WIDTH_PX = 960  # preview frames sent to the browser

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
    realtime: bool = True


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


RADAR_TICK_S = 0.1  # 10 Hz target updates
RADAR_DEV_EVERY = 5  # developer view (simulated frame + CFAR chain) at 2 Hz


def make_radar_source() -> RadarTargetSource:
    """The adapter seam: swap this one function for a real-radar source later."""
    from airews.eval.radar_scenario_source import ScenarioRadarSource

    return ScenarioRadarSource()


@app.websocket("/ws/radar")
async def ws_radar(websocket: WebSocket) -> None:
    """Radar tab feed: target list + grid. SIMULATION; never carries alarms."""
    import asyncio

    await websocket.accept()
    try:
        raw = await websocket.receive_json()
        max_ticks = int(raw.get("max_ticks", 0)) or None  # tests only; 0 = run until closed
        realtime = bool(raw.get("realtime", True))
        source = make_radar_source()
        g = source.grid
        await websocket.send_json(
            {
                "type": "started",
                "source_name": source.name,
                "is_simulation": source.is_simulation,
                "alarms_enabled": False,
                "grid": {
                    "range_max_m": g.range_max_m,
                    "azimuth_min_deg": g.azimuth_min_deg,
                    "azimuth_max_deg": g.azimuth_max_deg,
                },
            }
        )
        loop = asyncio.get_running_loop()
        tick = 0
        while max_ticks is None or tick < max_ticks:
            t_s = tick * RADAR_TICK_S
            msg = snapshot_to_wire(source, source.snapshot(t_s))
            if tick % RADAR_DEV_EVERY == 0:
                msg["developer"] = await loop.run_in_executor(None, source.developer_view, t_s)
            await websocket.send_json(msg)
            tick += 1
            if realtime:
                await asyncio.sleep(RADAR_TICK_S)
    except WebSocketDisconnect:
        logger.info("client disconnected from /ws/radar")
    except Exception as exc:  # noqa: BLE001
        logger.exception("radar feed failed")
        try:
            await websocket.send_json({"type": "error", "message": f"radar feed failed: {exc}"})
        except Exception:
            pass
    finally:
        try:
            await websocket.send_json({"type": "ended"})
        except Exception:
            pass


SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_ROOT)), name="snapshots")


if APPS_WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(APPS_WEB_DIR), html=True), name="web")
