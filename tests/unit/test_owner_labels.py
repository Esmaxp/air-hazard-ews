"""Hand-drawn detector boxes: the store's validation, its split rule, and the HTTP path.

The rule these tests exist to pin is CLAUDE.md rule 11: a clip whose video-set role is `test`
may be *labelled*, but it can never train anything. The project already has two recorded
incidents of this class - KTH recordings 104/105 straddling a split boundary, and AOD-4 capture
sessions putting ~17% of drone validation support next to a near-identical training sibling - so
the constraint is enforced in code and asserted here rather than left to care.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airews.data.owner_labels import (
    TRAINABLE_VIDEO_ROLES,
    Box,
    FrameLabel,
    LabelError,
    append_frame_label,
    clip_key,
    detector_role,
    label_path,
    progress,
    read_frame_labels,
    reduce_frame_labels,
)
from airews.detect.data import CLASSES
from airews.stream.app import app

# Clips that really are in `docs/data_cards/video_set.md` with these roles, so the test pins the
# behaviour against the project's own recorded split rather than a fixture.
A_DEV_CLIP = "data/uploads/4446375-uhd_3840_2160_25fps.mp4"
A_TEST_CLIP = "data/uploads/296334_medium.mp4"
LABEL_JS = Path(__file__).resolve().parents[2] / "apps" / "web" / "label.js"


# ------------------------------------------------------------------ the rule 11 constraint


def test_a_test_clip_can_never_be_a_training_clip():
    assert "test" not in TRAINABLE_VIDEO_ROLES
    assert detector_role(A_TEST_CLIP) == "excluded"
    p = progress(A_TEST_CLIP)
    assert p["video_role"] == "test"
    assert p["trainable"] is False
    assert "rule 11" in p["trainable_why"]


def test_a_dev_clip_may_train_and_the_page_says_what_that_costs():
    assert detector_role(A_DEV_CLIP) == "train"
    p = progress(A_DEV_CLIP)
    assert p["trainable"] is True
    # The cost is stated, not buried: this is the clip the whole effort is named after.
    assert "stops being a validation clip" in p["trainable_why"]


def test_the_val_list_moves_a_clip_without_touching_the_excluded_rule():
    val = frozenset({"4446375-uhd_3840_2160_25fps.mp4", "296334_medium.mp4"})
    assert detector_role(A_DEV_CLIP, val) == "val"
    assert detector_role(A_TEST_CLIP, val) == "excluded", "naming a test clip cannot promote it"


def test_an_unrecorded_clip_is_trainable_but_a_test_clip_is_not():
    """Opposite of the marks path on purpose. A mark on an unrecorded clip is quarantined
    because it might be test data in disguise; for TRAINING the risk runs the other way - an
    unrecorded clip leaks nothing by itself, and the duplicate audit against the test clips is
    the build script's job, which is where the KTH 104/105 lesson applies."""
    assert detector_role("data/uploads/kar_s_k1.mp4") == "train"
    assert progress("data/uploads/kar_s_k1.mp4")["video_role"] == "unrecorded"


# ------------------------------------------------------------------------------ validation


def test_a_degenerate_box_is_refused_at_the_source():
    with pytest.raises(LabelError, match="degenerate"):
        Box(x=10, y=10, w=1, h=50, cls="drone")
    with pytest.raises(LabelError, match="degenerate"):
        Box(x=10, y=10, w=50, h=0, cls="drone")


def test_an_unknown_class_is_refused():
    with pytest.raises(LabelError, match="unknown class"):
        Box(x=10, y=10, w=20, h=20, cls="cloud")
    for c in CLASSES:  # every detector class is accepted
        assert Box(x=1, y=1, w=5, h=5, cls=c).cls == c


def test_a_box_that_leaves_the_frame_is_refused():
    """The page converts display pixels to source pixels before posting. A scaling mistake
    must fail loudly here instead of training on a box in the wrong place."""
    with pytest.raises(LabelError, match="SOURCE pixels"):
        FrameLabel(
            clip="x.mp4", frame_idx=0, resolution_wh=(1920, 1080),
            boxes=(Box(x=1900, y=10, w=100, h=50, cls="drone"),),
        )
    # ...and a box flush with the edge is fine (1 px of slack for rounding)
    FrameLabel(
        clip="x.mp4", frame_idx=0, resolution_wh=(1920, 1080),
        boxes=(Box(x=1820, y=1030, w=100, h=50, cls="drone"),),
    )


def test_negative_coordinates_and_frames_are_refused():
    with pytest.raises(LabelError, match="outside the frame"):
        Box(x=-1, y=10, w=20, h=20, cls="bird")
    with pytest.raises(LabelError, match="frame_idx must be >= 0"):
        FrameLabel(clip="x.mp4", frame_idx=-1, resolution_wh=(100, 100), boxes=())


# --------------------------------------------------------------- the append-only label store


def test_a_relabelled_frame_supersedes_without_losing_the_earlier_line(tmp_path):
    clip = A_DEV_CLIP
    for w in (40.0, 44.0, 48.0):
        append_frame_label(
            FrameLabel(clip=clip, frame_idx=7, resolution_wh=(3840, 2160),
                       boxes=(Box(x=100, y=100, w=w, h=30, cls="drone"),)),
            root=tmp_path,
        )
    on_disk = list(read_frame_labels(clip, tmp_path))
    assert len(on_disk) == 3, "every human judgement stays on disk"
    reduced = reduce_frame_labels(on_disk)
    assert len(reduced) == 1 and reduced[0]["boxes"][0][2] == 48.0, "the latest line wins"


def test_an_empty_frame_is_a_real_label(tmp_path):
    """Empty sky is exactly the benign footage the project records as missing, so `boxes: []`
    is stored rather than treated as 'nothing to save'."""
    append_frame_label(
        FrameLabel(clip=A_DEV_CLIP, frame_idx=3, resolution_wh=(3840, 2160), boxes=()),
        root=tmp_path,
    )
    p = progress(A_DEV_CLIP, tmp_path)
    assert p["n_frames_labelled"] == 1 and p["n_empty_frames"] == 1 and p["n_boxes"] == 0


def test_the_stored_record_keeps_the_role_it_was_labelled_under(tmp_path):
    rec = append_frame_label(
        FrameLabel(clip=A_TEST_CLIP, frame_idx=0, resolution_wh=(640, 360),
                   boxes=(Box(x=1, y=1, w=10, h=10, cls="bird"),)),
        root=tmp_path, note="held-out evidence",
    )
    assert rec["video_role"] == "test"
    assert rec["note"] == "held-out evidence"
    # and it is on disk as one JSON line, re-readable
    line = json.loads(label_path(A_TEST_CLIP, tmp_path).read_text(encoding="utf-8").strip())
    assert line["video_role"] == "test" and line["record"] == "frame"


def test_the_box_shape_matches_the_detector_cache(tmp_path):
    """`detect/data.py` and `data_aod4.py` both write [x, y, w, h, visual_class]; the owner
    clips become a third source in that same format so the trainer needs no new code path."""
    assert Box(x=1.5, y=2.5, w=10, h=20, cls="helicopter").as_list() == [
        1.5, 2.5, 10.0, 20.0, "helicopter"
    ]


def test_clip_key_is_filesystem_safe_and_stable():
    assert clip_key("data/uploads/kar_s_k1.mp4") == "kar_s_k1"
    assert clip_key(r"C:\x\vecteezy_ai-powered drone_123.mp4") == "vecteezy_ai-powered_drone_123"
    assert clip_key("a.mp4") == clip_key("other/dir/a.mp4"), "keyed on the basename"


# ------------------------------------------------------------------------------ the HTTP path


@pytest.fixture
def client():
    return TestClient(app)


def test_the_clip_list_reports_roles_and_trainability(client):
    d = client.get("/api/label/clips").json()
    assert list(d["classes"]) == list(CLASSES)
    by_name = {c["name"]: c for c in d["clips"]}
    assert by_name["296334_medium.mp4"]["trainable"] is False
    assert by_name["4446375-uhd_3840_2160_25fps.mp4"]["trainable"] is True


def test_a_frame_reports_the_index_it_actually_decoded(client):
    """Seeking is approximate on some codecs, so the label must record the frame it was drawn
    on. The endpoint returns both numbers and the page shows the difference when they differ."""
    d = client.get("/api/label/frame", params={"path": A_DEV_CLIP, "idx": 25}).json()
    assert d["requested_idx"] == 25
    assert isinstance(d["frame_idx"], int) and d["frame_idx"] >= 0
    assert d["source_wh"] == [3840, 2160]
    assert d["display_wh"][0] == 960, "downscaled for the wire; boxes are converted back"
    assert len(d["image_b64"]) > 1000


def test_a_bad_request_is_a_message_not_a_crash(client):
    assert client.get("/api/label/frame", params={"path": A_DEV_CLIP, "idx": -1}).status_code == 400
    r = client.get("/api/label/frame", params={"path": "data/uploads/nope.mp4", "idx": 0})
    assert r.status_code == 400 and "not found" in r.json()["error"]


def test_the_server_refuses_a_box_that_leaves_the_frame(client):
    r = client.post(
        "/api/label/boxes",
        json={"clip": A_DEV_CLIP, "frame_idx": 0, "resolution_wh": [100, 100],
              "boxes": [{"x": 90, "y": 10, "w": 50, "h": 20, "cls": "drone"}]},
    )
    assert r.status_code == 400
    assert r.json()["stored"] is False and "SOURCE pixels" in r.json()["message"]


def test_the_page_enforces_rule_11_on_screen_and_the_server_stores_the_role():
    """Belt and braces, the same pair `marks_to_labels.py` uses: the banner is for the operator,
    the stored role is what the build script buckets on."""
    js = LABEL_JS.read_text(encoding="utf-8")
    # The wording moved on 2026-12-05 (the clip list is grouped and the banner was rewritten),
    # so this asserts the two things that must be true of ANY wording rather than one string:
    # a test clip is named TEST in the list, and the banner is flagged for it.
    assert "TEST" in js and "eğitmez" in js
    assert 'c.video_role === "test"' in js, "the list must single out a test clip"
    assert 'role.dataset.bad = bad ? "1" : "0"' in js
    assert "rule 11" in progress(A_TEST_CLIP)["trainable_why"]


def test_a_press_too_small_to_be_a_drag_becomes_a_corner_instead_of_an_error():
    """The 2026-12-05 symptom, third report: the owner was clicking, not dragging.

    The page's other drawing tool - the camera tab's protection zone - is click-per-point, so
    "click two corners" is the habit this page taught. The first fix dropped a sub-threshold
    press in silence; the second explained why it was rejected; neither drew a box. A press
    under the drag floor is now the **first corner** of a two-click box, so the gesture the
    owner was making works, and a drag still works unchanged.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    assert "b.w >= 4 && b.h >= 4" in js, "the drag floor is still the floor"
    assert "lpending" in js, "a pending corner must exist"
    assert "Birinci köşe kondu" in js, "and the press must say what it did"
    assert "iki tık" in js, "and completing by a second click must say so too"
    # The pending corner is drawn. It began as a 9 px crosshair and became a full-canvas
    # reticle plus a filled dot and a chip, because the crosshair was still too small to find
    # on a scaled-down canvas over a moving frame (the sixth report).
    assert "c.moveTo(0, lpending.y)" in js, "a guide across the whole canvas"
    assert "c.arc(lpending.x, lpending.y" in js, "and a filled dot at the corner"
    assert '"1. köşe"' in js, "labelled, so it is not mistaken for part of the picture"
    # The raw gesture count goes on screen, so a further failure report is diagnosable.
    assert "hareket olayı: " in js
    assert 'window.addEventListener("pointerup", finishDrag)' in js
    # Drawing must not depend on the picture decoding: that early return is what "I still
    # cannot draw a box" looked like from the outside.
    assert "if (!lframe)" in js and "if (!limg) return" not in js
    # Both gestures must build the box through one function, so they cannot disagree.
    assert "function boxFrom(" in js and "boxFrom(lpending, p)" in js
    # Drawing feedback: the count of boxes on the current frame is published to the page.
    assert "lbox-n" in js and "lcount_boxes" in js


def test_the_page_surfaces_an_uncaught_script_error():
    """A page that fails silently cannot be reported usefully; it is the same failure mode."""
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")
    assert 'id="jserr"' in page
    assert 'addEventListener("error"' in page
    assert "unhandledrejection" in page


def test_the_page_states_what_it_holds_without_relying_on_the_canvas():
    """Fourth report: "the box I drew does not appear, I cannot tell where I put what, and
    delete does not work either".

    Two causes, both real. `#lcv` had `max-width: 100%` and **no** `height: auto`, so a 960-wide
    backing store in a narrower column was squeezed horizontally while keeping its attribute
    height - the frame and every box on it came out distorted. And nothing on the page said what
    it held, so a delete button that worked perfectly looked broken when there had been nothing
    visible to delete. The canvas is now sized proportionally, and the boxes are listed as text
    in source pixels beside it.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    css = (LABEL_JS.parent / "style.css").read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")

    block = css[css.index("#lcv {") : css.index("}", css.index("#lcv {"))]
    assert "height: auto" in block, "a canvas scaled on one axis only distorts everything on it"
    assert "width: 100%" in block

    assert 'id="lbox-list"' in page and 'id="ldiag"' in page
    assert "function renderBoxList(" in js and "function renderDiag(" in js
    # The list carries SOURCE pixels, which are the coordinates that get stored.
    assert "source_wh[0] / lframe.display_wh[0]" in js
    # Every redraw keeps the canvas, the counter, the list and the self-report in step.
    tail = js[js.index("function drawLabel(") :]
    for fn in ("lcount_boxes();", "renderBoxList();", "renderDiag();"):
        assert fn in tail, fn
    # The self-report must be able to say the one thing that is hardest to see.
    assert "görüntü " in js and "YOK" in js


def test_the_page_can_make_a_box_without_the_pointer_and_says_which_code_is_running():
    """Fifth report of "I cannot draw a box", after four fixes that each addressed something
    real and none of which was it.

    Two diagnostics rather than a fifth guess. `Ortaya test kutusu` adds a box through the same
    `boxFrom` the gestures use, touching no pointer event: if it produces a box and clicking the
    canvas does not, the drawing, listing and saving paths are all fine and only the events are
    not arriving - which is the one thing four rounds of reports could not distinguish. And the
    status line carries the file's own version, because a page served with `no-store` can still
    be an old tab nobody reloaded, and no report so far could say which code was in the browser.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")

    assert 'id="lbtn-test-box"' in page
    fn = js[js.index('lel("lbtn-test-box").onclick') :]
    fn = fn[: fn.index("\n};")]
    assert "boxFrom(" in fn, "the test box must go through the same builder as a drawn one"
    assert "Fare hiç kullanılmadı" in fn, "and say what it proves"

    assert "LABEL_JS_VERSION" in js
    assert '"label.js " + LABEL_JS_VERSION' in js, "the version is printed, not just declared"
    # A failed or empty clip listing must be loud: with an empty dropdown, every click used to
    # answer "pick a clip first", which reads as the page being broken.
    assert "Klip listesi BOŞ geldi" in js
    assert "Klip listesi alınamadı" in js


def test_a_press_that_never_reaches_the_canvas_is_still_caught():
    """The one cause that cannot be observed from here: something covering the canvas.

    If any element ends up on top of `#lcv` - a stray overlay, a pseudo-element, a mis-stacked
    panel - the press lands on that and the canvas listener never runs, which is
    indistinguishable from "clicking does nothing". A document-level handler catches the press
    and forwards it when the point is geometrically inside the canvas and the target is not.
    Verified in the node harness: two such presses, which never touch the canvas, produce a box.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    fn = js[js.index('document.addEventListener("pointerdown"') :]
    fn = fn[: fn.index("\n  });")]
    assert "ev.target === cv" in fn, "the normal path must not be handled twice"
    assert "getBoundingClientRect" in fn and "r.width <= 0" in fn
    assert "startDrag(ev)" in fn
    assert 'lel("tab-label").hidden' in fn, "and it must do nothing while another tab is open"


def test_a_drawn_box_is_impossible_to_miss_on_a_scaled_canvas():
    """Sixth report: "I place two points and cannot see where I marked."

    The box was there; it was a 2 px hairline on a 960-wide backing store displayed in a
    narrower column, i.e. about one screen pixel, over a moving video frame. So the drawing is
    now sized in SCREEN pixels (`lcanvasScale`), filled as well as outlined, given corner
    handles and a solid label chip, and the cursor itself gets a guide so the page always shows
    where a click would land. The harness confirms what is painted per box: a translucent fill,
    a thick outline, four handles and a chip.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    body = js[js.index("function drawLabel(") : js.index("function boxFrom(")]

    assert "function lcanvasScale(" in js, "line widths must be in screen pixels, not canvas ones"
    assert "var k = lcanvasScale();" in body
    assert "c.globalAlpha" in body, "translucent fill, not just an outline"
    assert "c.fillRect(b.x, b.y, b.w, b.h)" in body
    assert "LW = Math.max(2, Math.round(4 * k))" in js, "a 4 screen-pixel outline"
    assert body.count("c.fillRect(p[0] - hs") == 1, "corner handles"
    assert "function lchip(" in js and "lchip(c, label" in body, "a solid label chip"
    # The cursor guide: the page shows where a click would land before it is made.
    assert "lhover" in body and "lhover" in js[js.index("function moveDrag(") :][:400]
    assert 'cv.addEventListener("pointerleave"' in js, "and it clears when the pointer leaves"
    # Drag is the primary gesture again in what the page tells the operator.
    page = " ".join((LABEL_JS.parent / "index.html").read_text(encoding="utf-8").split())
    assert "Fareyi basılı tutup sürükleyin" in page
