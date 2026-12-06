"use strict";
// Bumped whenever this file changes, printed on screen in the diagnostic line. Four reports of
// "the box will not draw" went by without anyone being able to say which version was in the
// browser, and a page served with `Cache-Control: no-store` can still be an old tab nobody
// reloaded. A version on screen ends that question in one glance.
const LABEL_JS_VERSION = "v10";
// Hand-drawing detector boxes on the owner's own clips.
//
// Why this page exists: 31 operator marks said the detector names drones wrongly, and reading
// the full per-class softmax showed it is confidently wrong rather than uncertain (airplane
// 0.945 against drone 0.135). No threshold recovers that; only training data does.
//
// Two rules this page enforces on screen rather than by care:
//  - A `test` clip may be labelled, but the banner turns red and the note says those labels can
//    never train anything (CLAUDE.md rule 11). The server stores the role with every record and
//    the build script buckets on it, so the rule does not depend on reading the banner.
//  - Boxes are posted in SOURCE pixels. The canvas shows a downscaled frame, so every box is
//    converted back before it leaves the page; the server validates against the real resolution
//    and refuses anything that leaves the frame.

let lclips = [];
let lcur = null;        // the selected clip's record from /api/label/clips
let lframe = null;      // {frame_idx, source_wh, display_wh, image_b64, frame_count}
let limg = null;        // the decoded <img>
let lboxes = [];        // boxes drawn on THIS frame, in DISPLAY pixels: {x,y,w,h,cls}
let lsel = -1;          // index of the selected box; the keyboard and +/- act on it
let lactive = null;     // {mode:"size"|"corner"|"move", i, ax, ay, dx, dy} while a press is held
let lhover = null;      // {x,y} last pointer position over the canvas, for the cursor guide
// The size the next click's box gets, remembered from the last box the owner adjusted: a
// sequence of similar targets then costs one click each.
let ldefault = null;    // {w,h} in display pixels, or null until the first frame sets it
let lsuggested = false; // did any box on THIS frame start as a detector suggestion?

function lel(id) { return document.getElementById(id); }

function lsay(msg, bad) {
  var e = lel("lstat");
  e.textContent = msg;
  // "" neutral, "1" a problem, "0" done. Colour lives in the stylesheet, not here.
  e.dataset.bad = bad === true ? "1" : bad === false ? "0" : "";
}

// DISPLAY pixels -> SOURCE pixels. One function, used by the panel under the canvas and by the
// POST, so what the page shows and what the server stores cannot disagree.
function toSource(b) {
  var sx = lframe ? lframe.source_wh[0] / lframe.display_wh[0] : 1;
  var sy = lframe ? lframe.source_wh[1] / lframe.display_wh[1] : 1;
  return {
    x: b.x * sx, y: b.y * sy, w: b.w * sx, h: b.h * sy,
    x2: (b.x + b.w) * sx, y2: (b.y + b.h) * sy,
    cls: b.cls,
  };
}

function defaultSize() {
  if (ldefault) return ldefault;
  var w = lframe ? lframe.display_wh[0] : 960, h = lframe ? lframe.display_wh[1] : 540;
  // [A] a tenth of the frame's smaller side, which is a plausible drone at mid range and is
  // immediately visible; it is only a starting point and the next click remembers whatever the
  // owner adjusted it to.
  var d = Math.max(24, Math.round(Math.min(w, h) / 10));
  return { w: d, h: Math.round(d * 0.7) };
}

function lcount_boxes() {
  lel("lbox-n").textContent = String(lboxes.length);
}

// Under the canvas: one card per box with a MAGNIFIED crop of the frame's own pixels for that
// region, and the four corners in SOURCE pixels - the coordinates that actually get stored.
// Six reports of "I cannot see where I marked" are answered here rather than by squinting at a
// scaled-down frame: this shows what was marked, at a size that can be judged.
function renderBoxPanel() {
  var host = lel("lboxpanel");
  if (!host) return;
  host.innerHTML = lboxes.map(function(b, i) {
    var sp = toSource(b);
    var col = LCLASS_COLOR[b.cls] || "#e6edf5";
    var sel = i === lsel ? " lbox-sel" : "";
    return '<div class="lbox-card' + sel + '" style="border-left-color:' + col + '">' +
      '<canvas class="lbox-mag" width="168" height="126" data-i="' + i + '"></canvas>' +
      '<div class="lbox-meta"><div class="lbox-head"><b>#' + (i + 1) + '</b>' +
      '<span style="color:' + col + '">' + b.cls + "</span>" +
      "<span class='meta'>" + Math.round(sp.w) + "x" + Math.round(sp.h) + " px</span>" +
      (b.sug ? "<span class='meta lbox-sug'>model: " + b.sug.cls + " " + b.sug.score +
        "</span>" : "") + "</div>" +
      '<table class="lbox-corners"><tr><td>sol-üst</td><td>' + Math.round(sp.x) + ", " +
      Math.round(sp.y) + "</td><td>sağ-üst</td><td>" + Math.round(sp.x2) + ", " +
      Math.round(sp.y) + "</td></tr><tr><td>sol-alt</td><td>" + Math.round(sp.x) + ", " +
      Math.round(sp.y2) + "</td><td>sağ-alt</td><td>" + Math.round(sp.x2) + ", " +
      Math.round(sp.y2) + "</td></tr></table>" +
      '<div class="lbox-act"><button type="button" data-sel="' + i + '">seç</button>' +
      '<button type="button" data-del="' + i + '">sil</button></div></div></div>';
  }).join("");

  // The magnifier: the frame's own pixels for that region, nearest-neighbour, so a small target
  // is judged on its actual pixels rather than on a smoothed guess.
  Array.prototype.forEach.call(host.querySelectorAll("canvas.lbox-mag"), function(mc) {
    var i = parseInt(mc.dataset.i, 10);
    var b = lboxes[i];
    var c = mc.getContext("2d");
    c.clearRect(0, 0, mc.width, mc.height);
    if (!limg || !b) {
      c.fillStyle = "#2a2420";
      c.fillRect(0, 0, mc.width, mc.height);
      return;
    }
    // A margin around the box, so the target is seen in context.
    var pad = Math.max(6, Math.round(Math.max(b.w, b.h) * 0.25));
    var sx = Math.max(0, b.x - pad), sy = Math.max(0, b.y - pad);
    var sw = Math.min(limg.width - sx, b.w + pad * 2);
    var sh = Math.min(limg.height - sy, b.h + pad * 2);
    c.imageSmoothingEnabled = false;
    c.drawImage(limg, sx, sy, sw, sh, 0, 0, mc.width, mc.height);
    // The box itself, in the magnifier's coordinates.
    var kx = mc.width / sw, ky = mc.height / sh;
    c.strokeStyle = LCLASS_COLOR[b.cls] || "#e6edf5";
    c.lineWidth = 2;
    c.strokeRect((b.x - sx) * kx, (b.y - sy) * ky, b.w * kx, b.h * ky);
  });

  Array.prototype.forEach.call(host.querySelectorAll("button"), function(btn) {
    if (btn.dataset.del !== undefined) {
      btn.onclick = function() {
        lboxes.splice(parseInt(btn.dataset.del, 10), 1);
        lsel = Math.min(lsel, lboxes.length - 1);
        drawLabel();
        lsay(lboxes.length + " kutu kaldı.", false);
      };
    } else {
      btn.onclick = function() {
        lsel = parseInt(btn.dataset.sel, 10);
        drawLabel();
        lsay("#" + (lsel + 1) + " seçildi — ok tuşları taşır, +/− boyutlandırır.");
      };
    }
  });
}

// What the page thinks it is showing. If the canvas is blank, this line says why.
function renderDiag() {
  var cv = lel("lcv"), el = lel("ldiag");
  if (!el) return;
  var r = cv.getBoundingClientRect();
  el.textContent =
    "label.js " + LABEL_JS_VERSION +
    " · klip " + (lcur ? "seçili" : "YOK") +
    " · kare " + (lframe ? lframe.frame_idx : "YOK") +
    " · tuval " + cv.width + "x" + cv.height +
    " · ekranda " + Math.round(r.width) + "x" + Math.round(r.height) +
    " · kaynak " + (lframe ? lframe.source_wh.join("x") : "-") +
    " · görüntü " + (limg ? "çözüldü" : "YOK") +
    " · kutu " + lboxes.length +
    (lsel >= 0 ? " · seçili #" + (lsel + 1) : " · seçim yok");
}

const LCLASS_COLOR = {
  drone: "#5ae6aa", airplane: "#6aa9ff", helicopter: "#ffc85a", bird: "#ff8ad8",
};

// ------------------------------------------------------------------ clip list and progress

function loadClips() {
  return fetch("/api/label/clips").then(function(r) { return r.json(); }).then(function(d) {
    lclips = d.clips || [];
    if (!lclips.length) {
      // Without this, a failed or empty listing looks exactly like a working page whose
      // dropdown nobody has touched - and then every click says "pick a clip first".
      lsay("Klip listesi BOŞ geldi (/api/label/clips). data/video ve data/uploads altında " +
           ".mp4 var mı? Sunucu günlüğüne bakın.", true);
    }
    var sel = lel("lclip"), cur = sel.value;
    // Grouped, because the flat list was 57 entries with every clip appearing twice: once as
    // the owner's upload and once in the curated library. Both are real, separate files, so
    // neither is hidden - they are just told apart.
    function opt(c) {
      var tag = c.video_role === "test" ? " · TEST (eğitmez)" : " · " + c.video_role;
      var done = c.n_frames_labelled ? " · " + c.n_frames_labelled + " kare işaretli" : "";
      return '<option value="' + c.path + '">' + c.name + tag + done + "</option>";
    }
    var mine = lclips.filter(function(c) { return c.path.indexOf("data/uploads/") === 0; });
    var lib = lclips.filter(function(c) { return c.path.indexOf("data/uploads/") !== 0; });
    sel.innerHTML = '<option value="">Klip seç…</option>' +
      (mine.length ? '<optgroup label="Kendi yüklediklerim (' + mine.length + ')">' +
        mine.map(opt).join("") + "</optgroup>" : "") +
      (lib.length ? '<optgroup label="Klip kütüphanesi (' + lib.length + ')">' +
        lib.map(opt).join("") + "</optgroup>" : "");
    if (cur) sel.value = cur;
    var tot = lclips.reduce(function(a, c) {
      return { f: a.f + c.n_frames_labelled, b: a.b + c.n_boxes,
               c: a.c + (c.n_frames_labelled > 0 ? 1 : 0) };
    }, { f: 0, b: 0, c: 0 });
    lel("lp-total").textContent = tot.c + " klip · " + tot.f + " kare · " + tot.b + " kutu";
    renderDiag();
  }).catch(function(e) {
    // A dropped request used to leave an empty dropdown and no explanation, which from the
    // outside is "the page does not work".
    lsay("Klip listesi alınamadı: " + e + " — sunucu çalışıyor mu?", true);
  });
}

function showProgress(p) {
  lel("lp-frames").textContent = p.n_frames_labelled;
  lel("lp-boxes").textContent = p.n_boxes;
  lel("lp-empty").textContent = p.n_empty_frames;
  var per = Object.keys(p.boxes_per_class || {}).sort().map(function(k) {
    return k + " " + p.boxes_per_class[k];
  }).join(" · ");
  lel("lp-classes").textContent = per || "(kutu yok)";
  var role = lel("lrole"), bad = p.video_role === "test";
  role.innerHTML = (bad ? "TEST klibi — etiketleri hiçbir şeyi eğitmez. " : "") +
    "Klip rolü: <b>" + p.video_role + "</b><small>" + p.trainable_why + "</small>";
  role.dataset.bad = bad ? "1" : "0";
}

// ------------------------------------------------------------------------ frames and drawing

function loadFrame(idx) {
  if (!lcur) return Promise.resolve();
  lsay("kare yükleniyor…");
  return fetch("/api/label/frame?path=" + encodeURIComponent(lcur.path) + "&idx=" + idx)
    .then(function(r) { return r.json(); })
    .then(function(d) {
      if (d.error) { lsay(d.error, true); return; }
      lframe = d;
      lboxes = [];
      lsel = -1;
      lactive = null;
      lsuggested = false;
      lel("lidx").textContent = d.frame_idx;
      lel("lcount").textContent = d.frame_count == null ? "?" : d.frame_count;
      limg = null;
      drawLabel();  // the canvas is sized and ready for boxes before the picture arrives
      var img = new Image();
      img.onload = function() { limg = img; drawLabel(); };
      img.onerror = function() {
        limg = null;
        drawLabel();
        lsay("kare görüntüsü çözülemedi (" + (d.image_b64 || "").length +
             " bayt base64 geldi). Kutu çizmek çalışır, sadece resim yok.", true);
      };
      img.src = "data:image/jpeg;base64," + d.image_b64;
      var note = d.frame_idx !== d.requested_idx
        ? " (istenen " + d.requested_idx + ", codec " + d.frame_idx + "'e indi — kaydedilen " +
          "kare numarası inilen kare)"
        : "";
      lsay("kare " + d.frame_idx + note + " · kaynak " + d.source_wh.join("x"));
      // Auto-suggest, if asked for: the frame is ready, so the boxes can be fetched for it.
      var auto = lel("lauto-suggest");
      if (auto && auto.checked) suggestBoxes(true);
    })
    .catch(function(e) { lsay("kare alınamadı: " + e, true); });
}

// Sized once per frame, not on every mouse move: assigning to canvas.width resets the whole
// backing store, and doing that inside a pointermove handler is both wasteful and a good way
// to lose whatever the browser was mid-way through.
function sizeCanvas() {
  var cv = lel("lcv");
  var w = lframe ? lframe.display_wh[0] : 960, h = lframe ? lframe.display_wh[1] : 540;
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
}

function drawLabel() {
  var cv = lel("lcv"), c = cv.getContext("2d");
  sizeCanvas();
  c.clearRect(0, 0, cv.width, cv.height);
  if (!limg) {
    // Drawing a box must not depend on the picture: a box is a pair of coordinates, and the
    // 2026-12-05 report "still cannot draw a box" is exactly what a silent early return on a
    // missing image looks like from the outside. So the frame is drawn when it decodes, and
    // when it does not, the canvas says so and still takes boxes.
    c.fillStyle = "#0a1016";
    c.fillRect(0, 0, cv.width, cv.height);
    c.fillStyle = "#9db0c2";
    c.font = "15px sans-serif";
    c.textAlign = "center";
    c.fillText(
      lframe ? "kare görüntüsü çözülemedi — kutu çizmek yine de çalışır"
             : "önce yukarıdan bir klip seçin",
      cv.width / 2, cv.height / 2
    );
    c.textAlign = "left";
  } else {
    c.drawImage(limg, 0, 0, cv.width, cv.height);
  }
  // Everything below is drawn at a size that survives the canvas being scaled DOWN on screen.
  // A 2 px hairline on a 960-wide canvas shown in a 600 px column is 1.2 screen pixels, which
  // is how "I cannot see where I marked" happens even when the box is there. `k` converts
  // screen pixels to canvas pixels, so a 4 px line is 4 px *as seen*.
  var k = lcanvasScale();
  var LW = Math.max(2, Math.round(4 * k));
  var FS = Math.max(12, Math.round(14 * k));

  // A guide that follows the cursor: at any moment the page shows where a click would land.
  if (lhover && !lactive) {
    c.strokeStyle = "rgba(255,255,255,0.55)";
    c.lineWidth = Math.max(1, Math.round(k));
    c.setLineDash([Math.round(6 * k), Math.round(6 * k)]);
    c.beginPath();
    c.moveTo(0, lhover.y); c.lineTo(cv.width, lhover.y);
    c.moveTo(lhover.x, 0); c.lineTo(lhover.x, cv.height);
    c.stroke();
    c.setLineDash([]);
  }

  lboxes.forEach(function(b, i) {
    var active = lactive && lactive.i === i;   // being sized or moved right now
    var sel = i === lsel;
    var col = LCLASS_COLOR[b.cls] || "#e6edf5";
    // A translucent fill as well as an outline: a filled rectangle cannot be mistaken for part
    // of the picture, however much the canvas is scaled down.
    c.globalAlpha = active ? 0.30 : sel ? 0.22 : 0.12;
    c.fillStyle = col;
    c.fillRect(b.x, b.y, b.w, b.h);
    c.globalAlpha = 1;
    c.strokeStyle = col;
    c.lineWidth = sel || active ? LW : Math.max(2, Math.round(LW * 0.6));
    if (active) c.setLineDash([Math.round(10 * k), Math.round(7 * k)]);
    c.strokeRect(b.x, b.y, b.w, b.h);
    c.setLineDash([]);
    // Corner handles, so the exact extent is readable even over a busy frame.
    var hs = handleR();
    var corners = [[b.x, b.y], [b.x + b.w, b.y], [b.x, b.y + b.h], [b.x + b.w, b.y + b.h]];
    corners.forEach(function(p) {
      if (sel || active) {
        c.fillStyle = col;
        c.fillRect(p[0] - hs, p[1] - hs, hs * 2, hs * 2);
        c.strokeStyle = "#1a1410";
        c.lineWidth = Math.max(1, Math.round(k));
        c.strokeRect(p[0] - hs, p[1] - hs, hs * 2, hs * 2);
      } else {
        c.strokeStyle = col;
        c.lineWidth = Math.max(1, Math.round(1.5 * k));
        c.strokeRect(p[0] - hs, p[1] - hs, hs * 2, hs * 2);
      }
    });
    var label = active
      ? Math.round(b.w) + "x" + Math.round(b.h)
      : b.cls + " #" + (i + 1) + (sel ? " ◂" : "");
    lchip(c, label, b.x, b.y - 6 * k, col, FS);
  });
  lcount_boxes();
  renderBoxPanel();
  renderDiag();
}

// Canvas pixels per screen pixel. The canvas is `width: 100%`, so a 960-wide backing store in
// a 600 px column means every line must be drawn 1.6x thicker to look the same on screen.
function lcanvasScale() {
  var cv = lel("lcv");
  var r = cv.getBoundingClientRect();
  if (!r.width) return 1;
  return Math.max(1, cv.width / r.width);
}

// A solid label chip: readable over any frame, unlike text drawn straight onto the picture.
function lchip(c, text, x, y, colour, fontPx) {
  c.font = "bold " + fontPx + "px sans-serif";
  c.textAlign = "left";
  var w = c.measureText(text).width + fontPx * 0.7;
  var h = fontPx * 1.5;
  var cx = Math.max(0, Math.min(x, c.canvas.width - w));
  var cy = Math.max(h, y);
  c.fillStyle = colour;
  c.fillRect(cx, cy - h, w, h);
  c.fillStyle = "#1a1410";
  c.fillText(text, cx + fontPx * 0.35, cy - h * 0.28);
}

// ---------------------------------------------------------------- detector-suggested boxes
//
// Measured on this very clip before the feature was built: the detector put a box on the
// quadcopter in 23 of 23 sampled frames at a consistent size and named it `airplane` in 15 and
// `helicopter` in 8 - never `drone`. So the GEOMETRY is worth suggesting and the NAME is not:
// every suggested box is created with the class the operator has selected, and the model's own
// guess is shown beside it as information. The provenance travels to disk in the record's
// `note`, because a label whose box came from a model is a different kind of evidence from one
// drawn by hand and the report must be able to say so.
function suggestBoxes(auto) {
  if (!lcur || !lframe) { if (!auto) lsay("önce bir klip seçin", true); return; }
  var url = "/api/label/suggest?path=" + encodeURIComponent(lcur.path) +
            "&idx=" + lframe.frame_idx;
  fetch(url).then(function(r) { return r.json(); }).then(function(d) {
    if (d.error) { lsay("öneri alınamadı: " + d.error, true); return; }
    if (!d.boxes.length) {
      if (!auto) lsay("dedektör bu karede hiçbir şey bulamadı — elle çizin.", true);
      return;
    }
    var cls = lel("lcls").value;
    d.boxes.forEach(function(b) {
      lboxes.push(clampBox({
        x: b.x, y: b.y, w: b.w, h: b.h, cls: cls,
        sug: { cls: b.detector_cls, score: b.score },
      }));
    });
    lsel = lboxes.length - 1;
    lsuggested = true;
    drawLabel();
    lsay(
      d.boxes.length + " kutu önerildi (" + d.detector + "). Sınıf SİZİN seçiminiz: " + cls +
      ". Yanlışsa köşeden düzeltin, Del ile silin; doğruysa S ile kaydedin.", false
    );
  }).catch(function(e) { lsay("öneri alınamadı: " + e, true); });
}

// ------------------------------------------------------------------ the hit test and actions
//
// One press resolves to exactly one of three actions, by where it lands. There is no gesture to
// recognise, no threshold to clear and no mode to be in - which is the whole point: six reports
// of "I cannot draw a box" were all, in the end, about a press that had to be classified before
// anything appeared. Now the press always does something visible.

// Handle size in CANVAS pixels for a constant size on screen.
function handleR() { return Math.max(5, Math.round(7 * lcanvasScale())); }

function hitTest(p) {
  var r = handleR() * 1.6;
  for (var i = lboxes.length - 1; i >= 0; i--) {   // topmost first
    var b = lboxes[i];
    var corners = [
      ["nw", b.x, b.y], ["ne", b.x + b.w, b.y],
      ["sw", b.x, b.y + b.h], ["se", b.x + b.w, b.y + b.h],
    ];
    for (var k = 0; k < corners.length; k++) {
      if (Math.abs(p.x - corners[k][1]) <= r && Math.abs(p.y - corners[k][2]) <= r) {
        return { kind: "handle", i: i, corner: corners[k][0] };
      }
    }
  }
  for (var j = lboxes.length - 1; j >= 0; j--) {
    var q = lboxes[j];
    if (p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h) {
      return { kind: "inside", i: j };
    }
  }
  return { kind: "empty" };
}

function clampBox(b) {
  var W = lframe ? lframe.display_wh[0] : 960, H = lframe ? lframe.display_wh[1] : 540;
  b.w = Math.max(6, Math.min(b.w, W));
  b.h = Math.max(6, Math.min(b.h, H));
  b.x = Math.max(0, Math.min(b.x, W - b.w));
  b.y = Math.max(0, Math.min(b.y, H - b.h));
  return b;
}

// A press on empty canvas: the box exists NOW, at the remembered size, centred on the press.
// If the pointer then moves, `lactive` grows this same box about that centre - so a click and a
// drag are the same code path and neither can fail to produce a box.
function createAt(p) {
  var d = defaultSize();
  var b = clampBox({ x: p.x - d.w / 2, y: p.y - d.h / 2, w: d.w, h: d.h, cls: lel("lcls").value });
  lboxes.push(b);
  lsel = lboxes.length - 1;
  lactive = { mode: "size", i: lsel, ax: p.x, ay: p.y };
  return b;
}

function applyActive(p) {
  if (!lactive) return;
  var b = lboxes[lactive.i];
  if (!b) { lactive = null; return; }
  if (lactive.mode === "size") {
    // symmetric about the press point: "click the target, pull out to its size"
    b.w = Math.max(6, Math.abs(p.x - lactive.ax) * 2);
    b.h = Math.max(6, Math.abs(p.y - lactive.ay) * 2);
    b.x = lactive.ax - b.w / 2;
    b.y = lactive.ay - b.h / 2;
  } else if (lactive.mode === "corner") {
    var nb = boxFrom({ x: lactive.ax, y: lactive.ay }, p);
    b.x = nb.x; b.y = nb.y; b.w = Math.max(6, nb.w); b.h = Math.max(6, nb.h);
  } else if (lactive.mode === "move") {
    b.x = p.x - lactive.dx;
    b.y = p.y - lactive.dy;
  }
  clampBox(b);
}

function boxFrom(a, b) {
  return {
    x: Math.min(a.x, b.x), y: Math.min(a.y, b.y),
    w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y),
    cls: lel("lcls").value,
  };
}

function canvasXY(ev) {
  var cv = lel("lcv"), r = cv.getBoundingClientRect();
  // The canvas may be CSS-scaled (max-width 100%), so map through the real backing size.
  return {
    x: (ev.clientX - r.left) * (cv.width / r.width),
    y: (ev.clientY - r.top) * (cv.height / r.height),
  };
}

// ------------------------------------------------------------------------------------ saving

function saveFrame(allowEmpty) {
  if (!lcur || !lframe) { lsay("önce bir klip ve kare seçin", true); return; }
  if (!lboxes.length && !allowEmpty) {
    lsay("kutu yok. Gerçekten boşsa 'Boş gökyüzü kaydet'e basın", true);
    return;
  }
  // The SAME converter the panel under the canvas uses, so the corners on screen and the box
  // in the POST cannot disagree. The server validates against the true resolution and refuses
  // a box that leaves the frame, so a scaling mistake still fails loudly.
  var out = lboxes.map(function(b) {
    var sp = toSource(b);
    return { x: sp.x, y: sp.y, w: sp.w, h: sp.h, cls: sp.cls };
  });
  lsay("kaydediliyor…");
  var note = lsuggested
    ? "boxes started from detector suggestions (/api/label/suggest); class set by hand"
    : null;
  fetch("/api/label/boxes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      clip: lcur.path, frame_idx: lframe.frame_idx,
      resolution_wh: lframe.source_wh, boxes: out, note: note,
    }),
  }).then(function(r) { return r.json(); }).then(function(d) {
    if (!d.stored) { lsay("kaydedilemedi: " + (d.message || "bilinmeyen hata"), true); return; }
    showProgress(d.progress);
    lsay("kare " + d.frame_idx + " kaydedildi: " + d.n_boxes + " kutu. Bu klipte toplam " +
         d.progress.n_frames_labelled + " kare.", false);
    loadClips();
  }).catch(function(e) { lsay("kaydedilemedi: " + e, true); });
}

function step(delta) {
  if (!lframe) return;
  var s = Math.max(1, parseInt(lel("lstep").value, 10) || 10);
  loadFrame(Math.max(0, lframe.frame_idx + delta * s));
}

// ------------------------------------------------------------------------------------- wiring

lel("lclip").onchange = function() {
  var path = this.value;
  lcur = lclips.filter(function(c) { return c.path === path; })[0] || null;
  if (!lcur) { lframe = null; limg = null; drawLabel(); return; }
  showProgress(lcur);
  loadFrame(0);
};
lel("lbtn-reload").onclick = function() { loadClips(); };
lel("lbtn-next").onclick = function() { step(+1); };
lel("lbtn-prev").onclick = function() { step(-1); };
lel("lbtn-save").onclick = function() { saveFrame(false); };
lel("lbtn-empty").onclick = function() { saveFrame(true); };
lel("lbtn-undo").onclick = function() { lboxes.pop(); lsel = lboxes.length - 1; drawLabel(); };
lel("lbtn-clear").onclick = function() { lboxes = []; lsel = -1; lactive = null; drawLabel(); };
lel("lbtn-suggest").onclick = function() { suggestBoxes(false); };
lel("lbtn-grow").onclick = function() { grow(6); };
lel("lbtn-shrink").onclick = function() { grow(-6); };

// Adds a box without touching the canvas. It exists as a diagnostic as much as a convenience:
// if this button produces a box in the list and the canvas while clicking the canvas does not,
// then drawing, listing and saving all work and the problem is in the pointer events alone -
// which is the one thing four rounds of reports could not distinguish.
lel("lbtn-test-box").onclick = function() {
  if (!lframe) { lsay("önce yukarıdan bir klip seçin", true); return; }
  var w = lframe.display_wh[0], h = lframe.display_wh[1];
  var bw = Math.max(8, Math.round(w / 8)), bh = Math.max(8, Math.round(h / 8));
  lboxes.push(boxFrom(
    { x: (w - bw) / 2, y: (h - bh) / 2 },
    { x: (w + bw) / 2, y: (h + bh) / 2 }
  ));
  lsel = lboxes.length - 1;
  drawLabel();
  lsay("Karenin ortasına " + bw + "x" + bh + " piksel test kutusu kondu (" + lboxes.length +
       " kutu). Fare hiç kullanılmadı: çizim, liste ve kayıt yolu çalışıyor.", false);
};

(function bindCanvas() {
  var cv = lel("lcv");
  var sawPointerEvent = false;

  function press(ev) {
    // Gated on the FRAME, not on the decoded picture (see drawLabel).
    if (!lframe) { lsay("önce yukarıdan bir klip seçin", true); return; }
    var p = canvasXY(ev);
    lhover = p;
    var hit = hitTest(p);
    if (hit.kind === "handle") {
      var b = lboxes[hit.i];
      // Anchor at the OPPOSITE corner, so dragging a handle resizes from where you grabbed.
      var ax = hit.corner === "nw" || hit.corner === "sw" ? b.x + b.w : b.x;
      var ay = hit.corner === "nw" || hit.corner === "ne" ? b.y + b.h : b.y;
      lsel = hit.i;
      lactive = { mode: "corner", i: hit.i, ax: ax, ay: ay };
      lsay("#" + (hit.i + 1) + " köşesi tutuldu — sürükleyerek boyutlandırın.");
    } else if (hit.kind === "inside") {
      lsel = hit.i;
      lactive = { mode: "move", i: hit.i, dx: p.x - lboxes[hit.i].x, dy: p.y - lboxes[hit.i].y };
      lsay("#" + (hit.i + 1) + " seçildi — sürükleyerek taşıyın, ok tuşlarıyla ince ayar.");
    } else {
      var nb = createAt(p);
      lsay(
        lboxes.length + ". kutu kondu: " + Math.round(nb.w) + "x" + Math.round(nb.h) +
        " piksel. Köşesinden sürükleyin, ok tuşlarıyla taşıyın, +/− ile boyutlandırın."
      , false);
    }
    if (ev.pointerId !== undefined && cv.setPointerCapture) {
      try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* capture is a nicety */ }
    }
    if (ev.preventDefault) ev.preventDefault();
    drawLabel();
  }

  function move(ev) {
    var p = canvasXY(ev);
    lhover = p;
    if (!lactive) { drawLabel(); return; }   // no press held: repaint for the cursor guide
    applyActive(p);
    var b = lboxes[lactive.i];
    if (b) lsay("#" + (lactive.i + 1) + ": " + Math.round(b.w) + "x" + Math.round(b.h) + " piksel");
    drawLabel();
  }

  function release() {
    if (!lactive) return;
    var b = lboxes[lactive.i];
    lactive = null;
    if (b) {
      // Remember this size: the next click starts there, so a run of similar targets is one
      // click each.
      ldefault = { w: b.w, h: b.h };
      lsay(
        "#" + (lboxes.indexOf(b) + 1) + " hazır: " + Math.round(b.w) + "x" + Math.round(b.h) +
        " piksel. 'Kaydet (S)' ile yazın.", false
      );
    }
    drawLabel();
  }

  cv.addEventListener("pointerdown", function(ev) { sawPointerEvent = true; press(ev); });
  // Last resort, for the one cause that cannot be observed from here: if anything ends up
  // covering the canvas - a stray overlay, a pseudo-element, a mis-stacked panel - the press
  // lands on that and never reaches the listener above. This catches the press at the document
  // and forwards it when the point is geometrically inside the canvas but the target is not.
  document.addEventListener("pointerdown", function(ev) {
    if (lel("tab-label").hidden) return;
    if (ev.target === cv) return;                 // the normal path already handled it
    var r = cv.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;    // not laid out: nothing to hit
    if (ev.clientX < r.left || ev.clientX > r.right) return;
    if (ev.clientY < r.top || ev.clientY > r.bottom) return;
    sawPointerEvent = true;
    press(ev);
    lsay(lel("lstat").textContent + " (tıklama üstteki bir katmandan geldi, yine de alındı)");
  });
  cv.addEventListener("pointermove", move);
  cv.addEventListener("pointerleave", function() { lhover = null; drawLabel(); });
  // Mouse fallbacks, ignored the moment a pointer event is seen, so a browser that fires both
  // does not handle one press twice. Insurance for a browser where pointerdown never arrives.
  cv.addEventListener("mousedown", function(ev) { if (!sawPointerEvent) press(ev); });
  cv.addEventListener("mousemove", function(ev) { if (!sawPointerEvent) move(ev); });
  // On the window too: a pointer released outside the canvas would otherwise leave the action
  // stuck with no way to end it.
  cv.addEventListener("pointerup", release);
  cv.addEventListener("pointercancel", release);
  window.addEventListener("pointerup", release);
  window.addEventListener("mouseup", release);
})();

// ------------------------------------------------------------------ keyboard, on the selection
//
// Three independent ways to adjust a box - a handle, these keys, the +/- buttons - so a browser
// in which dragging does not work cannot block the labelling.
function selBox() { return lsel >= 0 && lsel < lboxes.length ? lboxes[lsel] : null; }

function nudge(dx, dy) {
  var b = selBox();
  if (!b) { lsay("önce bir kutu seçin (üstüne tıklayın)", true); return; }
  b.x += dx; b.y += dy;
  clampBox(b);
  drawLabel();
  lsay("#" + (lsel + 1) + " taşındı: " + Math.round(b.x) + ", " + Math.round(b.y));
}

function grow(d) {
  var b = selBox();
  if (!b) { lsay("önce bir kutu seçin (üstüne tıklayın)", true); return; }
  var cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  b.w = Math.max(6, b.w + d);
  b.h = Math.max(6, b.h + Math.round(d * 0.7));
  b.x = cx - b.w / 2; b.y = cy - b.h / 2;
  clampBox(b);
  ldefault = { w: b.w, h: b.h };
  drawLabel();
  lsay("#" + (lsel + 1) + ": " + Math.round(b.w) + "x" + Math.round(b.h) + " piksel");
}

document.addEventListener("keydown", function(ev) {
  if (lel("tab-label").hidden) return;
  var t = ev.target.tagName;
  if (t === "INPUT" || t === "SELECT" || t === "TEXTAREA") return;
  var k = ev.key;
  var lk = k.toLowerCase();
  var step_px = ev.shiftKey ? 10 : 2;
  var grow_px = ev.shiftKey ? 20 : 6;
  if (k === "ArrowLeft") nudge(-step_px, 0);
  else if (k === "ArrowRight") nudge(step_px, 0);
  else if (k === "ArrowUp") nudge(0, -step_px);
  else if (k === "ArrowDown") nudge(0, step_px);
  else if (k === "+" || k === "=") grow(grow_px);
  else if (k === "-" || k === "_") grow(-grow_px);
  else if (k === "Delete" || k === "Backspace") {
    if (lsel >= 0) {
      lboxes.splice(lsel, 1);
      lsel = Math.min(lsel, lboxes.length - 1);
      drawLabel();
      lsay(lboxes.length + " kutu kaldı.", false);
    }
  } else if (k === "Tab") {
    if (lboxes.length) {
      lsel = (lsel + 1) % lboxes.length;
      drawLabel();
      lsay("#" + (lsel + 1) + " seçildi.");
    }
  } else if (lk === "d") step(+1);
  else if (lk === "a") step(-1);
  else if (lk === "s") saveFrame(false);
  else if (lk === "z") { lboxes.pop(); lsel = lboxes.length - 1; drawLabel(); }
  else if (["1", "2", "3", "4"].indexOf(k) >= 0) {
    lel("lcls").selectedIndex = parseInt(k, 10) - 1;
    // ... and retype the SELECTED box, which is what makes "click, then name it" work.
    var b = selBox();
    if (b) {
      b.cls = lel("lcls").value;
      drawLabel();
      lsay("#" + (lsel + 1) + " sınıfı: " + b.cls, false);
    }
  } else return;
  ev.preventDefault();
});

window.labelOnShow = function() { loadClips(); };
