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
- `WS   /ws/radar`                    simulated radar: live Track P chain or a replay.
- `GET  /api/sessions`                recorded radar sessions available for replay.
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
import time
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from airews.data import owner_labels
from airews.detect.data import CLASSES as DETECT_CLASSES
from airews.stream.fixed_session import SNAPSHOT_ROOT, FixedSession
from airews.stream.marks import (
    TRUE_CLASSES,
    VERDICTS,
    Mark,
    MarkError,
    append_mark_for_session,
)
from airews.stream.radar_replay import (
    RadarRecorder,
    ReplayError,
    list_sessions,
    replay_messages,
)
from airews.stream.radar_source import RadarTargetSource, snapshot_to_wire, source_descriptor
from airews.stream.video_source import (
    VideoSource,
    VideoSourceError,
    jpeg_b64,
    resize_for_wire,
)
from airews.stream.zone import ZonePolygon
from experiments.runner import git_commit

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


# ------------------------------------------------------- hand-labelling the owner's clips
# Collection end of the 2026-12-05 finding: the detector names drones wrongly and the
# per-class softmax showed it is confidently wrong, not uncertain (airplane 0.945 against
# drone 0.135), so only training data moves it. See `airews.data.owner_labels`.


@app.get("/api/label/clips")
def api_label_clips() -> JSONResponse:
    """Every local clip with its video-set role, whether it may train, and its progress."""
    out = []
    for d in (VIDEO_LIBRARY_DIR, UPLOAD_DIR):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.mp4")):
            rel = f.relative_to(REPO_ROOT).as_posix()
            out.append({"path": rel, "name": f.name, **owner_labels.progress(rel)})
    return JSONResponse({"clips": out, "classes": list(DETECT_CLASSES)})


@app.get("/api/label/frame")
def api_label_frame(path: str, idx: int = 0) -> JSONResponse:
    """One frame of a clip, by source frame index, plus the index actually decoded.

    Seeking by frame is approximate on some codecs, so the index OpenCV lands on is read back
    and returned: a label must record the frame it was drawn on, not the one that was asked for.
    """
    if idx < 0:
        return JSONResponse({"error": "idx must be >= 0"}, status_code=400)
    try:
        source = VideoSource(path)
    except VideoSourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        rgb, real_idx = source.frame_at(idx)
    except VideoSourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        source.close()
    h, w = rgb.shape[:2]
    small = resize_for_wire(rgb, DEFAULT_MAX_WIDTH_PX)
    dh, dw = small.shape[:2]
    return JSONResponse(
        {
            "requested_idx": idx,
            "frame_idx": real_idx,
            "source_wh": [w, h],
            "display_wh": [dw, dh],
            "source_fps": source.info.fps,
            "frame_count": source.info.frame_count,
            "image_b64": jpeg_b64(small, 88),
        }
    )


@app.get("/api/label/suggest")
def api_label_suggest(path: str, idx: int = 0, min_score: float = 0.25) -> JSONResponse:
    """Boxes the detector finds in one frame, in DISPLAY coordinates, as a labelling aid.

    Why this exists, measured rather than assumed: on `4446375` the detector put a box on the
    quadcopter in **23 of 23** sampled frames at a consistent size, and named it `airplane` in
    15 and `helicopter` in 8 - never `drone`. The geometry is reliable and only the name is
    wrong, so suggesting the geometry and letting the owner supply the name is the fast, honest
    division of labour. The operator marks had already measured the same split: alarm precision
    1.000 on the objects, the class right in 1 of 14.

    Two rules this endpoint keeps:
    - It returns `detector_cls` and `score` for **display**, and never a class for storage. The
      page builds each box with the class the owner has selected; the model does not get a vote
      on the label.
    - `min_score` defaults **below** the detector's frozen 0.7 so a weak box is still offered
      (the owner can delete it in one key). That is a suggestion threshold and re-tunes nothing:
      the demo's alarms keep reading `score_threshold` from the checkpoint.
    """
    if idx < 0:
        return JSONResponse({"error": "idx must be >= 0"}, status_code=400)
    try:
        source = VideoSource(path)
    except VideoSourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        rgb, real_idx = source.frame_at(idx)
    except VideoSourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        source.close()

    try:
        from airews.detect.runtime import FixedCameraDetector

        det = FixedCameraDetector.shared()
    except Exception as exc:  # noqa: BLE001 - torch or the checkpoint may be absent
        return JSONResponse(
            {
                "error": (
                    f"dedektör yüklenemedi ({exc}). 'make setup-demo' ile torch kurulmalı; "
                    "kutuları elle çizmek her hâlükârda çalışır."
                )
            },
            status_code=503,
        )

    h, w = rgb.shape[:2]
    small = resize_for_wire(rgb, DEFAULT_MAX_WIDTH_PX)
    dh, dw = small.shape[:2]
    kx, ky = dw / w, dh / h

    with det._torch.no_grad():  # noqa: SLF001 - the raw head is needed below the frozen threshold
        r = det.model([det._to_input(rgb)])[0]
    boxes = []
    for b, lab, sc in zip(
        r["boxes"].cpu().numpy(),
        r["labels"].cpu().numpy(),
        r["scores"].cpu().numpy(),
        strict=True,
    ):
        if float(sc) < float(min_score):
            continue
        boxes.append(
            {
                "x": float(b[0]) * kx,
                "y": float(b[1]) * ky,
                "w": float(b[2] - b[0]) * kx,
                "h": float(b[3] - b[1]) * ky,
                "detector_cls": DETECT_CLASSES[int(lab) - 1],
                "score": round(float(sc), 3),
            }
        )
    boxes.sort(key=lambda d: -d["score"])
    return JSONResponse(
        {
            "frame_idx": real_idx,
            "requested_idx": idx,
            "source_wh": [w, h],
            "display_wh": [dw, dh],
            "min_score": float(min_score),
            "detector": det.experiment_id,
            "frozen_score_threshold": det.score_threshold,
            "boxes": boxes,
            "note": (
                "Geometri dedektörden, sınıf operatörden. Bu uç asla kaydedilecek bir sınıf "
                "döndürmez."
            ),
        }
    )


class BoxPost(BaseModel):
    x: float
    y: float
    w: float
    h: float
    cls: str


class FrameLabelPost(BaseModel):
    clip: str
    frame_idx: int
    resolution_wh: tuple[int, int]
    boxes: tuple[BoxPost, ...] = ()
    note: str | None = None


@app.post("/api/label/boxes")
def api_label_boxes(body: FrameLabelPost) -> JSONResponse:
    """Store one frame's boxes. Boxes are in SOURCE pixels; the page converts before posting."""
    try:
        record = owner_labels.append_frame_label(
            owner_labels.FrameLabel(
                clip=body.clip,
                frame_idx=body.frame_idx,
                boxes=tuple(
                    owner_labels.Box(x=b.x, y=b.y, w=b.w, h=b.h, cls=b.cls) for b in body.boxes
                ),
                resolution_wh=(int(body.resolution_wh[0]), int(body.resolution_wh[1])),
            ),
            note=body.note,
        )
    except owner_labels.LabelError as exc:
        return JSONResponse({"stored": False, "message": str(exc)}, status_code=400)
    return JSONResponse({"stored": True, **record, "progress": owner_labels.progress(body.clip)})


@app.get("/api/label/progress")
def api_label_progress(path: str) -> JSONResponse:
    return JSONResponse(owner_labels.progress(path))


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

        await websocket.send_json({"type": "clip_role", **session.clip_role})

        async def reader() -> None:  # operator marks and stop arrive while frames stream
            while True:
                msg = await websocket.receive_json()
                if session is None:
                    continue
                kind = msg.get("type")
                if kind == "mark":
                    # Owner decision 2026-12-05: a mark is a LABEL. It is written to
                    # data/snapshots/<id>/marks.jsonl with the clip's split role and changes
                    # no threshold; re-freezing goes through an experiment.
                    try:
                        record = session.mark(
                            Mark(
                                verdict=msg["verdict"],
                                event_id=msg.get("event_id"),
                                t_s=msg.get("t_s"),
                                true_class=msg.get("true_class"),
                                note=msg.get("note"),
                            )
                        )
                        await websocket.send_json({"type": "mark_stored", **record})
                    except (MarkError, KeyError) as exc:
                        await websocket.send_json(
                            {"type": "mark_rejected", "message": str(exc), **msg}
                        )
                elif kind == "false_alarm":  # the pre-2026-12-05 message, still accepted
                    session.mark_false_alarm(int(msg["event_id"]))
                elif kind == "stop":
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


RADAR_TICK_S = 0.1  # fallback tick for a source that declares no scan period
RADAR_DEV_EVERY_LEGACY = 5  # scripted scenario source: developer view at 2 Hz of a 10 Hz tick
# The developer payload (four stage heatmaps) is ~35 kB and costs a measured 9 ms to build.
#
# It used to be throttled to ~2 Hz on the argument that nobody reads it faster. The owner asked
# on 2026-12-05 for the stage images to run **in step with the radar** ("radarla paralel
# gitsin"), which is the stronger argument: the panel's whole purpose is to show the scan the
# blips came from, and at half rate every other picture belongs to a scan that was never drawn.
# Affordable, measured rather than assumed: 30 ms of chain + 9 ms of encoding against a 200 ms
# budget at 5 Hz, and 175 kB/s over a loopback socket.
RADAR_DEV_TARGET_S = 0.0  # 0 = every scan


def radar_dev_every(period_s: float) -> int:
    """Ticks between developer payloads, so they go out at about RADAR_DEV_TARGET_S.

    `RADAR_DEV_TARGET_S = 0` means every scan, which is the current setting; the throttle is
    kept rather than deleted so a slower machine can get it back by raising that one constant.
    """
    if period_s <= 0.0 or RADAR_DEV_TARGET_S <= 0.0:
        return 1
    return max(1, round(RADAR_DEV_TARGET_S / period_s))
RADAR_REPLAY_MAX_SLEEP_S = 2.0  # never stall a replay on a gap in the recording


def make_radar_source(kind: str = "live") -> RadarTargetSource:
    """The adapter seam: swap this one function for a real-radar source later.

    - `"live"` (default): the full Track P chain, targets from the tracker, alarms at the
      frozen operating point (`airews.eval.radar_live_source`).
    - `"scenario"`: the five scripted targets whose class the scenario states, no alarms.
      Kept as the presentation fallback and as the rollback path of the ADR-010 amendment.
    """
    if kind == "scenario":
        from airews.eval.radar_scenario_source import ScenarioRadarSource

        return ScenarioRadarSource()
    if kind != "live":
        raise ValueError(f"unknown radar source {kind!r}; use 'live' or 'scenario'")
    from airews.eval.radar_live_source import LiveRadarSource

    return LiveRadarSource()


class MarkPost(BaseModel):
    """A mark sent over HTTP. Kept separate from the live session on purpose: see below."""

    session_id: str
    verdict: str
    event_id: int | None = None
    t_s: float | None = None
    true_class: str | None = None
    note: str | None = None


@app.post("/api/marks")
def api_post_mark(body: MarkPost) -> JSONResponse:
    """Store one operator mark, whether or not the session is still streaming.

    The clips are 6-30 s long, so by the time the operator has looked at an event thumbnail
    and decided, the socket is usually closed. Marking is therefore addressed by session id
    over HTTP; the WebSocket `mark` message still works while a session runs.
    """
    try:
        record = append_mark_for_session(
            body.session_id,
            Mark(
                verdict=body.verdict,  # type: ignore[arg-type]
                event_id=body.event_id,
                t_s=body.t_s,
                true_class=body.true_class,
                note=body.note,
            ),
            SNAPSHOT_ROOT,
        )
    except MarkError as exc:
        return JSONResponse({"stored": False, "message": str(exc)}, status_code=400)
    return JSONResponse({"stored": True, **record})


@app.get("/api/marks/vocabulary")
def api_marks_vocabulary() -> JSONResponse:
    """What the calibration panel may send, so the page does not hard-code the vocabulary."""
    return JSONResponse(
        {
            "verdicts": list(VERDICTS),
            "true_classes": list(TRUE_CLASSES),
            "labels_only": True,
            "note": (
                "Bir işaret yalnızca etikettir: hiçbir eşiği canlı değiştirmez. Yeniden "
                "dondurma ayrı bir deneyden geçer (experiments/E-marks/)."
            ),
        }
    )


@app.get("/api/clip/role")
def api_clip_role(path: str) -> JSONResponse:
    """The split role of one clip, before a session is started (CLAUDE.md rule 11)."""
    from airews.eval.video_roles import resolve_role

    r = resolve_role(path)
    return JSONResponse(
        {
            "basename": r.basename,
            "role": r.role,
            "usable_for_tuning": r.usable_for_tuning,
            "seen_in_training": r.seen_in_training,
            "why": r.why,
            "matched_in": list(r.matched_in),
            "conflict": r.conflict,
        }
    )


@app.get("/api/sessions")
def api_sessions() -> JSONResponse:
    """Recorded radar sessions available for replay (newest first)."""
    return JSONResponse({"sessions": list_sessions()})


def _session_meta(source: RadarTargetSource, kind: str, period_s: float) -> dict:
    """What produced this recording. Written once, at the top of the session folder."""
    cfg = getattr(source, "cfg", None)
    scenarios = getattr(cfg, "scenarios", None)
    return {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_kind": kind,
        "source_name": source.name,
        "is_simulation": source.is_simulation,
        "scan_period_s": period_s,
        "scenario_set_id": getattr(scenarios, "set_id", None),
        "scenario_set_hash": scenarios.config_hash() if scenarios is not None else None,
        "live_config": cfg.as_dict() if hasattr(cfg, "as_dict") else None,
        "operating_point": getattr(source, "operating_point", None),
        "operating_point_file": "configs/radar/demo_operating_point.json",
        "git_commit": git_commit(),
    }


async def _stream_replay(
    websocket: WebSocket, session_id: str, realtime: bool, max_messages: int | None
) -> None:
    """Play a recorded session back through the same socket, with `mode` = "replay"."""
    import asyncio

    prev_t: float | None = None
    sent = 0
    for msg in replay_messages(session_id):
        if max_messages is not None and sent >= max_messages:
            break
        t = msg.get("t_s")
        if realtime and prev_t is not None and isinstance(t, int | float):
            await asyncio.sleep(max(0.0, min(RADAR_REPLAY_MAX_SLEEP_S, float(t) - prev_t)))
        if isinstance(t, int | float):
            prev_t = float(t)
        await websocket.send_json(msg)
        sent += 1


@app.websocket("/ws/radar")
async def ws_radar(websocket: WebSocket) -> None:
    """Radar tab feed. Always a SIMULATION; `mode` says whether it is live or a replay.

    Start message: `{"type": "start", "source": "live"|"scenario", "replay": "<session_id>",
    "record": true, "realtime": true, "max_ticks": 0}`. `replay` wins over `source`.
    """
    import asyncio

    await websocket.accept()
    recorder: RadarRecorder | None = None
    try:
        raw = await websocket.receive_json()
        if raw.get("type") != "start":
            await websocket.send_json({"type": "error", "message": "first message must be start"})
            return
        max_ticks = int(raw.get("max_ticks", 0)) or None  # tests only; 0 = run until closed
        realtime = bool(raw.get("realtime", True))

        replay_id = raw.get("replay")
        if replay_id:
            try:
                await _stream_replay(websocket, str(replay_id), realtime, max_ticks)
            except ReplayError as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
            return

        kind = str(raw.get("source", "live"))
        try:
            source = make_radar_source(kind)
        except Exception as exc:  # noqa: BLE001  (a bad config must reach the page verbatim)
            logger.warning("radar source %r unavailable: %s", kind, exc)
            await websocket.send_json({"type": "error", "message": str(exc)})
            return

        period_s = float(getattr(source, "scan_period_s", 0.0) or RADAR_TICK_S)
        dev_every = (
            radar_dev_every(period_s)
            if getattr(source, "scan_period_s", None)
            else RADAR_DEV_EVERY_LEGACY
        )
        started = {"type": "started", "mode": "live", **source_descriptor(source)}
        await websocket.send_json(started)

        if bool(raw.get("record", True)):
            recorder = RadarRecorder(_session_meta(source, kind, period_s))
            recorder.write(started)
            await websocket.send_json(
                {"type": "recording", "session_id": recorder.session_id}
            )

        loop = asyncio.get_running_loop()
        tick = 0
        while max_ticks is None or tick < max_ticks:
            t_s = tick * period_s
            snap = await loop.run_in_executor(None, source.snapshot, t_s)
            msg = snapshot_to_wire(source, snap, mode="live")
            if tick % dev_every == 0:
                msg["developer"] = await loop.run_in_executor(None, source.developer_view, t_s)
            await websocket.send_json(msg)
            if recorder is not None:
                recorder.write(msg)
            tick += 1
            if realtime:
                await asyncio.sleep(period_s)
    except WebSocketDisconnect:
        logger.info("client disconnected from /ws/radar")
    except Exception as exc:  # noqa: BLE001
        logger.exception("radar feed failed")
        try:
            await websocket.send_json({"type": "error", "message": f"radar feed failed: {exc}"})
        except Exception:
            pass
    finally:
        if recorder is not None:
            recorder.close()
        try:
            await websocket.send_json({"type": "ended"})
        except Exception:
            pass


SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_ROOT)), name="snapshots")


class NoStoreStaticFiles(StaticFiles):
    """Serve the demo page with `Cache-Control: no-store`.

    Why, measured: on 2026-12-05 the calibration panel's marks were fixed and the owner still
    saw the old behaviour. The marks on disk showed the browser was running the previous
    `fixed.js` - it had cached `index.html`, so it never saw the `?v=4` on the script tag, and
    cache-busting by query string cannot work when the document carrying the query is itself
    cached. This is a local single-user demo, so the bytes are free and a stale page is not:
    a reload must always show the code that is on disk. `/snapshots` keeps normal caching -
    those JPEGs never change once written.
    """

    def file_response(self, *args: object, **kwargs: object):  # type: ignore[override]
        resp = super().file_response(*args, **kwargs)  # type: ignore[arg-type]
        resp.headers["Cache-Control"] = "no-store, must-revalidate"
        return resp


if APPS_WEB_DIR.is_dir():
    app.mount("/", NoStoreStaticFiles(directory=str(APPS_WEB_DIR), html=True), name="web")
