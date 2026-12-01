"""User-drawn protected-zone polygon in pixel coordinates (ADR-003 Section 4
/ ADR-005 Section 1, image-plane mode and its fallback use). Pixel origin
top-left, x right, y down, matching `contracts/video.py`.

This is demo-web's own session-config type, not a contract: `StreamMessage`
has no zone field because the zone is session configuration chosen by the
user at start time, not stream content produced by a pipeline stage.

Assumptions:
- [A] A polygon is either empty (no zone drawn yet / zone disabled) or has
  at least 3 points; 1-2 points are rejected as a user-input mistake.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ZonePolygon(BaseModel):
    model_config = ConfigDict(frozen=True)

    points_xy_px: tuple[tuple[float, float], ...] = Field(default=())

    @model_validator(mode="after")
    def _check(self) -> ZonePolygon:
        if self.points_xy_px and len(self.points_xy_px) < 3:
            raise ValueError("a zone polygon needs at least 3 points, or none (0)")
        return self

    def __bool__(self) -> bool:
        return len(self.points_xy_px) >= 3

    def contains_point(self, x: float, y: float) -> bool:
        """Even-odd-rule point-in-polygon test. `False` for an empty zone."""
        pts = self.points_xy_px
        n = len(pts)
        if n < 3:
            return False
        inside = False
        x1, y1 = pts[-1]
        for x2, y2 in pts:
            if (y1 > y) != (y2 > y):
                x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_int:
                    inside = not inside
            x1, y1 = x2, y2
        return inside

    def to_point_list(self) -> list[tuple[float, float]]:
        """Convert to a plain list[tuple[float, float]] for functions that
        expect that form (e.g. `run_video_front_end`)."""
        return list(self.points_xy_px)
