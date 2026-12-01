"""Tests for the video picker endpoints of `airews.stream.app` (T-6-02):
upload from the browser's file dialog and the clip list."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import airews.stream.app as app_mod


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(app_mod, "VIDEO_LIBRARY_DIR", tmp_path / "video")
    return TestClient(app_mod.app)


def test_upload_valid_video_is_stored_and_listed(client, make_synthetic_clip, tmp_path) -> None:
    clip = make_synthetic_clip(n_frames=3, moving=True)
    with clip.open("rb") as fh:
        res = client.post("/api/video/upload", files={"file": ("my clip.mp4", fh, "video/mp4")})
    assert res.status_code == 200, res.text
    stored = Path(res.json()["path"])
    assert stored.parent == tmp_path / "uploads"
    assert stored.is_file() and stored.stat().st_size == clip.stat().st_size
    assert not list((tmp_path / "uploads").glob("*.part*"))

    listed = client.get("/api/videos").json()["videos"]
    assert [(v["group"], v["name"]) for v in listed] == [("uploads", "my clip.mp4")]

    preview = client.get("/api/video/preview", params={"path": str(stored)})
    assert preview.status_code == 200


def test_upload_rejects_non_video_extension(client, tmp_path) -> None:
    res = client.post("/api/video/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 400
    assert "unsupported file type" in res.json()["error"]
    assert not (tmp_path / "uploads").exists() or not any((tmp_path / "uploads").iterdir())


def test_upload_rejects_undecodable_video(client, tmp_path) -> None:
    fake = ("fake.mp4", b"not a video", "video/mp4")
    res = client.post("/api/video/upload", files={"file": fake})
    assert res.status_code == 400
    assert not any((tmp_path / "uploads").iterdir())


def test_upload_name_cannot_escape_upload_dir() -> None:
    assert app_mod._safe_upload_name("../../evil.mp4") == "evil.mp4"
    assert app_mod._safe_upload_name("..\\..\\x\\evil.MP4") == "evil.mp4"
    with pytest.raises(ValueError):
        app_mod._safe_upload_name("../../.mp4")


def test_list_videos_includes_library_clips(client, make_synthetic_clip, tmp_path) -> None:
    lib = tmp_path / "video"
    lib.mkdir()
    make_synthetic_clip(n_frames=2).replace(lib / "a.mp4")
    (lib / "readme.txt").write_text("x")
    listed = client.get("/api/videos").json()["videos"]
    assert [(v["group"], v["name"]) for v in listed] == [("clips", "a.mp4")]
