"""AOD-4 selection rule for the detector cache: strided, group-aware, guards respected."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from airews.detect.data_aod4 import select_images


def _img(group: str, i: int, family: str = "antiuav", halmstad_split=None):
    return SimpleNamespace(
        group=group,
        image_id=f"{group}_{i}",
        family=family,
        halmstad_split=halmstad_split,
        halmstad_video_id=None,
        video_set_clip_id=None,
    )


def test_stride_keeps_every_nth_image_per_group_and_never_crosses_splits():
    entries = [_img("a", i) for i in range(7)] + [_img("b", i) for i in range(4)]
    split_of = {"a": "train", "b": "val"}
    train = select_images(entries, split_of, "train", 3)
    assert [e.image_id for e in train] == ["a_0", "a_3", "a_6"]
    assert [e.image_id for e in select_images(entries, split_of, "val", 3)] == ["b_0", "b_3"]
    assert {e.group for e in select_images(entries, split_of, "test", 1)} == set()


def test_stride_one_keeps_everything_and_zero_is_rejected():
    entries = [_img("a", i) for i in range(5)]
    assert len(select_images(entries, {"a": "train"}, "train", 1)) == 5
    with pytest.raises(ValueError):
        select_images(entries, {"a": "train"}, "train", 0)


def test_halmstad_reexports_and_protected_videos_stay_out():
    entries = [
        _img("a", 0),
        _img("h", 0, family="halmstad_like"),  # family off by default
        _img("a", 1, halmstad_split="test"),  # traces to a frozen Halmstad test video
    ]
    got = select_images(entries, {"a": "train", "h": "train"}, "train", 1)
    assert [e.image_id for e in got] == ["a_0"]
