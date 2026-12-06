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


_needs_clips = pytest.mark.skipif(
    not Path(A_DEV_CLIP).exists(),
    reason="owner clips under data/uploads are git-ignored and absent",
)


@pytest.fixture
def client():
    return TestClient(app)


@_needs_clips
def test_the_clip_list_reports_roles_and_trainability(client):
    d = client.get("/api/label/clips").json()
    assert list(d["classes"]) == list(CLASSES)
    by_name = {c["name"]: c for c in d["clips"]}
    assert by_name["296334_medium.mp4"]["trainable"] is False
    assert by_name["4446375-uhd_3840_2160_25fps.mp4"]["trainable"] is True


@_needs_clips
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


def test_the_page_surfaces_an_uncaught_script_error():
    """A page that fails silently cannot be reported usefully; it is the same failure mode."""
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")
    assert 'id="jserr"' in page
    assert 'addEventListener("error"' in page
    assert "unhandledrejection" in page


def test_the_page_states_what_it_holds_without_relying_on_the_canvas():
    """Fourth report: "the box does not appear, I cannot tell where I put what, and delete does
    not work either".

    Two causes. `#lcv` had `max-width: 100%` and **no** `height: auto`, so a 960-wide backing
    store in a narrower column was squeezed on one axis - the frame and every box on it came out
    distorted. And nothing on the page said what it held, so a delete button that worked looked
    broken when there had been nothing visible to delete. The canvas is sized on both axes now,
    and the page states its own state next to the thing that can fail.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    css = (LABEL_JS.parent / "style.css").read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")

    block = css[css.index("#lcv {") : css.index("}", css.index("#lcv {"))]
    assert "height: auto" in block, "a canvas scaled on one axis only distorts everything on it"
    assert "width: 100%" in block

    # The box panel under the canvas (it replaced the sidebar list) and the diagnostic line.
    assert 'id="lboxpanel"' in page and 'id="ldiag"' in page
    assert "function renderBoxPanel(" in js and "function renderDiag(" in js
    # Every redraw keeps the canvas, the counter, the panel and the self-report in step.
    tail = js[js.index("function drawLabel(") :]
    for fn in ("lcount_boxes();", "renderBoxPanel();", "renderDiag();"):
        assert fn in tail, fn
    # The self-report must be able to say the one thing that is hardest to see, and which code
    # is running - a page served `no-store` can still be an old tab nobody reloaded.
    assert "görüntü " in js and "YOK" in js
    assert '"label.js " + LABEL_JS_VERSION' in js


def test_four_clicks_close_a_box_the_way_the_camera_tab_draws_its_zone():
    """Eighth round, and the drawing event changed rather than the gesture logic.

    Seven rounds went to pointer gestures (drag, two clicks, one press) and the owner still could
    not see a box. The camera tab's protected zone - one `click` per point, closed at the end - is
    the one drawing path known to work in that browser, so the labelling tab now uses the same
    event: four clicks make a quadrilateral and the fourth closes it. The stored box is the
    quadrilateral's bounding rectangle, because the detector's format is axis-aligned.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    fixed = (LABEL_JS.parent / "fixed.js").read_text(encoding="utf-8")
    assert 'cv.addEventListener("click"' in fixed, "the mechanism being copied is still there"

    assert 'cv.addEventListener("click", clickAt)' in js
    assert "dblclick" not in js, "a double click adds two stray points before it fires"
    assert "function closeQuad(" in js and "function addPoint(" in js
    assert "lpts.length >= 4" in js, "the fourth point closes the shape"
    # The press no longer creates anything: an empty press is left to the click handler.
    for gone in ("createAt", "defaultSize", "ldefault"):
        assert gone not in js, f"{gone} belonged to the one-press design"
    body = js[js.index("function press(ev)") : js.index("function move(ev)")]
    assert "createAt" not in body and "empty canvas" in body

    # Only x, y, w, h ever leave the page; the quad is a drawing aid.
    save = js[js.index("function saveFrame(") : js.index("function step(")]
    assert "quad" not in save and "toSource(b)" in save
    close = js[js.index("function closeQuad(") : js.index("function addPoint(")]
    assert "Math.min.apply" in close and "Math.max.apply" in close, "bounding rectangle"
    assert "b.quad" in close

    # Undo, early close and cancel exist, and a drag drops the now-inconsistent quad.
    kb = js[js.index('document.addEventListener("keydown"') :]
    for key in ('k === "Enter"', 'k === "Escape"', 'lk === "z"'):
        assert key in kb, key
    assert "function dropQuad(" in js and js.count("dropQuad(b)") >= 3

    # The page says what it holds about the events, so the next report can be read off the screen.
    diag = js[js.index("function renderDiag(") : js.index("const LCLASS_COLOR")]
    for part in ('" · tık "', '" · basış "', '" · bekleyen nokta "'):
        assert part in diag, part


def test_three_independent_ways_to_adjust_a_box():
    """A browser in which dragging does not work must not be able to block the labelling."""
    js = LABEL_JS.read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")

    assert "function nudge(" in js and "function grow(" in js
    kb = js[js.index('document.addEventListener("keydown"') :]
    for key in ('k === "ArrowLeft"', 'k === "ArrowRight"', 'k === "+"', 'k === "-"',
                'k === "Delete"', 'k === "Tab"'):
        assert key in kb, key
    # The class keys retype the SELECTED box, which is what makes "click, then name it" work.
    assert "b.cls = lel(\"lcls\").value" in kb
    # Buttons for a mouse-only operator.
    assert 'id="lbtn-grow"' in page and 'id="lbtn-shrink"' in page
    assert 'lel("lbtn-grow").onclick' in js and 'lel("lbtn-shrink").onclick' in js
    # And a handle drag, for anyone whose drag does work.
    assert 'mode: "corner"' in js and 'mode: "move"' in js


def test_the_panel_under_the_canvas_shows_what_was_marked():
    """Owner request: "show the drawing underneath, with four corners".

    A magnified crop of the frame's own pixels per box, plus the four corners in SOURCE pixels -
    the coordinates that actually get stored. Six reports of "I cannot see where I marked" are
    answered here, because the frame itself is scaled down and sits under moving video.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")
    css = (LABEL_JS.parent / "style.css").read_text(encoding="utf-8")

    assert 'id="lboxpanel"' in page
    assert 'id="lbox-list"' not in page, "the sidebar list is replaced, not duplicated"
    panel = js[js.index("function renderBoxPanel(") : js.index("function renderDiag(")]
    for corner in ("sol-üst", "sağ-üst", "sol-alt", "sağ-alt"):
        assert corner in panel, corner
    assert "toSource(b)" in panel, "the corners are the stored coordinates"
    assert "imageSmoothingEnabled = false" in panel, "a true pixel view, like every other crop"
    assert "c.drawImage(limg, sx, sy, sw, sh" in panel, "the frame's own pixels for that region"
    assert "image-rendering: pixelated" in css

    # One converter, used by the panel AND by the POST, so they cannot disagree.
    assert "function toSource(" in js
    save = js[js.index("function saveFrame(") : js.index("function step(")]
    assert "toSource(b)" in save
    assert "source_wh[0] / lframe.display_wh[0]" not in save, "no second copy of the scaling"


def test_a_click_that_never_reaches_the_canvas_still_places_a_point():
    """The one cause that cannot be observed from here: something covering the canvas.

    A document-level handler catches the click and forwards it when the point is geometrically
    inside the canvas and the target is not.
    """
    js = LABEL_JS.read_text(encoding="utf-8")
    fn = js[js.index('document.addEventListener("click"') :]
    fn = fn[: fn.index("\n  });")]
    assert "ev.target === cv" in fn, "the normal path must not be handled twice"
    assert "getBoundingClientRect" in fn and "r.width <= 0" in fn
    assert "clickAt(ev)" in fn
    assert 'lel("tab-label").hidden' in fn, "and it must do nothing while another tab is open"


def test_the_script_tag_carries_the_new_version_so_an_old_file_is_not_served():
    """A stale cached script is a plausible reason for "the box does not appear"."""
    js = LABEL_JS.read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")
    version = js.split('LABEL_JS_VERSION = "v', 1)[1].split('"', 1)[0]
    assert f'src="label.js?v={version}"' in page


def test_a_drawn_box_is_impossible_to_miss_on_a_scaled_canvas():
    """A 2 px outline on a 960-wide backing store in a narrower column is about one screen
    pixel, over moving video. Everything is sized in SCREEN pixels and drawn redundantly."""
    js = LABEL_JS.read_text(encoding="utf-8")
    body = js[js.index("function drawLabel(") : js.index("function boxFrom(")]

    assert "function lcanvasScale(" in js, "line widths in screen pixels, not canvas ones"
    assert "var k = lcanvasScale();" in body
    assert "c.globalAlpha" in body, "translucent fill, not just an outline"
    assert "c.fillRect(b.x, b.y, b.w, b.h)" in body
    assert "LW = Math.max(2, Math.round(4 * k))" in js, "a 4 screen-pixel outline"
    assert "function lchip(" in js and "lchip(c, label" in body, "a solid label chip"
    # The selected box is unmistakable: brighter, with filled handles.
    assert "var sel = i === lsel;" in body and "sel || active" in body
    assert "function handleR(" in js, "handles are a constant screen size too"
    # The cursor guide: the page shows where a click would land before it is made.
    assert "lhover" in body and 'cv.addEventListener("pointerleave"' in js
    page = " ".join((LABEL_JS.parent / "index.html").read_text(encoding="utf-8").split())
    assert "4. tıkta kutu kapanır" in page, "and the page says so in one short sentence"
    # Pending points and the closed quadrilateral are drawn at screen-constant sizes too.
    assert "lpts.forEach" in body and "b.quad" in body and "closePath()" in body


def test_the_suggest_endpoint_offers_geometry_and_never_a_class_to_store(client, monkeypatch):
    """Model-assisted labelling, with the division of labour pinned.

    Measured on `4446375` before this was built: the detector put a box on the quadcopter in
    **23 of 23** sampled frames at a consistent size (~105x88 canvas px) and named it `airplane`
    in 15 and `helicopter` in 8 - never `drone`. So the geometry is worth suggesting and the name
    is not. The endpoint therefore returns `detector_cls` and `score` for *display* and no field
    the page could store as a label; the class on every suggested box is the operator's.
    """
    pytest.importorskip("torch")

    class _FakeDet:
        experiment_id = "E-detector-test"
        score_threshold = 0.7
        model = None
        _torch = None

    import numpy as np

    class _FakeTorch:
        class no_grad:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

    class _Arr:
        def __init__(self, a):
            self._a = a

        def cpu(self):
            return self

        def numpy(self):
            return self._a

    det = _FakeDet()
    det._torch = _FakeTorch()
    # 3840x2160 source -> the wire's 960 px wide: a box at 1808,1256 of 424x336 becomes
    # 452,314 of 106x84 on the canvas, which is where the real detector put it on frame 70.
    det.model = lambda _batch: [
        {
            "boxes": _Arr(np.array([[1808.0, 1256.0, 2232.0, 1592.0]])),
            "labels": _Arr(np.array([2])),
            "scores": _Arr(np.array([0.721])),
        }
    ]
    det._to_input = lambda rgb: rgb
    monkeypatch.setattr(
        "airews.detect.runtime.FixedCameraDetector.shared", classmethod(lambda cls: det)
    )

    r = client.get("/api/label/suggest", params={"path": A_DEV_CLIP, "idx": 0})
    assert r.status_code == 200, r.text
    d = r.json()

    assert d["boxes"], "the fake detector returned one box, so the endpoint must too"
    b = d["boxes"][0]
    # Display coordinates, so the page can use them without a second scaling of its own.
    assert 0 <= b["x"] < d["display_wh"][0] and 0 <= b["y"] < d["display_wh"][1]
    assert b["w"] > 0 and b["h"] > 0
    # The model's guess is information, under a name the page cannot mistake for a label.
    assert b["detector_cls"] and "score" in b
    assert "cls" not in b and "label" not in b, "no field the page could store as the class"
    # The suggestion threshold is deliberately below the frozen one, and says both numbers.
    assert d["min_score"] < d["frozen_score_threshold"]
    assert d["detector"] == "E-detector-test"

    bad = client.get("/api/label/suggest", params={"path": "data/video/nope.mp4", "idx": 0})
    assert bad.status_code == 400


def test_the_page_takes_the_class_from_the_operator_and_records_the_provenance():
    """A label whose box came from a model is a different kind of evidence, and the record says
    so: `note` travels to the JSONL, which `append_frame_label` stores verbatim."""
    js = LABEL_JS.read_text(encoding="utf-8")
    page = (LABEL_JS.parent / "index.html").read_text(encoding="utf-8")

    assert 'id="lbtn-suggest"' in page and 'id="lauto-suggest"' in page
    start = js.index("function suggestBoxes(")
    fn = js[start : js.index("// ---", start)]
    assert 'var cls = lel("lcls").value;' in fn, "the operator's selection, not the model's"
    assert "detector_cls" not in fn.split("sug:")[0], "the model's guess must not become the class"
    assert "sug: { cls: b.detector_cls" in fn, "it is kept beside the box, for display"
    assert "lsuggested = true" in fn

    save = js[js.index("function saveFrame(") : js.index("function step(")]
    assert "lsuggested" in save and "detector suggestions" in save
    assert "note: note" in save
    # And it is cleared per frame, so a hand-drawn frame is not mislabelled as assisted.
    load = js[js.index("function loadFrame(") : js.index("function saveFrame(")]
    assert "lsuggested = false" in load


def test_no_two_page_scripts_declare_the_same_global_name():
    """The real cause of eight rounds of "I cannot see where I marked".

    `label.js`, `fixed.js` and `radar.js` are classic scripts sharing one global scope. Both
    `label.js` and `fixed.js` declared `function canvasXY(ev)`; `fixed.js` loads later and won,
    and its version returns an ARRAY `[x, y]` where `label.js` expected `{x, y}`. Every point was
    therefore `{x: undefined}` -> NaN: the box existed, was listed, was even "saved", and nothing
    could be drawn because every coordinate was NaN. Found only by driving the page in a real
    browser and printing `lboxes` (`x: NaN`). Eight rounds of reading `label.js` alone could not
    find it, because within `label.js` the code was correct.
    """
    import re

    web = LABEL_JS.parent
    decl = re.compile(r"^(?:function|let|const|var)\s+([A-Za-z_$][\w$]*)", re.M)
    owners: dict[str, list[str]] = {}
    for name in ("label.js", "fixed.js", "radar.js"):
        for ident in decl.findall((web / name).read_text(encoding="utf-8")):
            owners.setdefault(ident, []).append(name)
    clashes = {k: v for k, v in owners.items() if len(v) > 1}
    assert not clashes, f"global names declared by more than one page script: {clashes}"
