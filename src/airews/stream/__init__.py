"""airews.stream (see CLAUDE.md ownership table).

Fused video + radar demo backend: FastAPI + WebSocket server that streams
`StreamMessage` objects to a local browser frontend. Uses the REAL modules
from main: `airews.video` (chain 1), `airews.scenario` + `airews.frames` +
`airews.imgproc` + `airews.track` + `airews.forecast` + `airews.risk`
(chain 2).

Public entry point: `app` (FastAPI application) in `app.py`.
Run with `make demo` or `uvicorn airews.stream.app:app`.
"""
