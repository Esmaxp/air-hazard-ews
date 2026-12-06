"use strict";
// Bumped whenever this file changes, printed on screen in the diagnostic line. Four reports of
// "the box will not draw" went by without anyone being able to say which version was in the
// browser, and a page served with `Cache-Control: no-store` can still be an old tab nobody
// reloaded. A version on screen ends that question in one glance.
const LABEL_JS_VERSION = "v8";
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
let ldrag = null;       // {x0,y0,x1,y1} while the mouse is down
let lpending = null;    // {x,y} first corner of a two-click box, if one is waiting
let lhover = null;      // {x,y} last pointer position over the canvas, for the cursor guide

function lel(id) { return document.getElementById(id); }

function lsay(msg, bad) {
  var e = lel("lstat");
  e.textContent = msg;
  // "" neutral, "1" a problem, "0" done. Colour lives in the stylesheet, not here.
  e.dataset.bad = bad === true ? "1" : bad === false ? "0" : "";
}

function lcount_boxes() {
  lel("lbox-n").textContent = String(lboxes.length);
}

// The boxes as text, in SOURCE pixels - the coordinates that are actually stored. Written
// because three reports of "the box does not appear" went by with no way to tell whether the
// page held a box at all; the canvas can fail, this cannot.
function renderBoxList() {
  var host = lel("lbox-list");
  if (!host) return;
  var sx = lframe ? lframe.source_wh[0] / lframe.display_wh[0] : 1;
  var sy = lframe ? lframe.source_wh[1] / lframe.display_wh[1] : 1;
  host.innerHTML = lboxes.map(function(b, i) {
    var col = LCLASS_COLOR[b.cls] || "#e6edf5";
    return '<div class="lbox-row" style="border-left-color:' + col + '">' +
      "<b>#" + (i + 1) + '</b><span class="lbox-cls" style="color:' + col + '">' +
      b.cls + '</span><span class="lbox-xy">' +
      Math.round(b.x * sx) + ", " + Math.round(b.y * sy) + " · " +
      Math.round(b.w * sx) + "x" + Math.round(b.h * sy) + " px</span>" +
      '<button type="button" data-i="' + i + '">sil</button></div>';
  }).join("");
  Array.prototype.forEach.call(host.querySelectorAll("button"), function(btn) {
    btn.onclick = function() {
      lboxes.splice(parseInt(btn.dataset.i, 10), 1);
      drawLabel();
      lsay(lboxes.length + " kutu kaldı.", false);
    };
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
    (lpending ? " · bekleyen köşe var" : "");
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
      lpending = null;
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
  if (lhover && !ldrag) {
    c.strokeStyle = "rgba(255,255,255,0.55)";
    c.lineWidth = Math.max(1, Math.round(k));
    c.setLineDash([Math.round(6 * k), Math.round(6 * k)]);
    c.beginPath();
    c.moveTo(0, lhover.y); c.lineTo(cv.width, lhover.y);
    c.moveTo(lhover.x, 0); c.lineTo(lhover.x, cv.height);
    c.stroke();
    c.setLineDash([]);
  }

  if (lpending) {
    // The first corner of a two-click box, as a reticle across the whole canvas plus a filled
    // dot: an invisible first click is what made the two-click mode useless.
    c.strokeStyle = "#f0b400";
    c.lineWidth = Math.max(1, Math.round(2 * k));
    c.setLineDash([Math.round(8 * k), Math.round(6 * k)]);
    c.beginPath();
    c.moveTo(0, lpending.y); c.lineTo(cv.width, lpending.y);
    c.moveTo(lpending.x, 0); c.lineTo(lpending.x, cv.height);
    c.stroke();
    c.setLineDash([]);
    c.fillStyle = "#f0b400";
    c.beginPath(); c.arc(lpending.x, lpending.y, Math.max(4, 5 * k), 0, 2 * Math.PI); c.fill();
    lchip(c, "1. köşe", lpending.x + 8 * k, lpending.y - 8 * k, "#f0b400", FS);
  }

  lboxes.concat(ldrag ? [dragBox()] : []).forEach(function(b, i) {
    var drawing = i >= lboxes.length;
    var col = LCLASS_COLOR[b.cls] || "#e6edf5";
    // A translucent fill as well as an outline: a filled rectangle cannot be mistaken for part
    // of the picture, however much the canvas is scaled down.
    c.globalAlpha = drawing ? 0.28 : 0.18;
    c.fillStyle = col;
    c.fillRect(b.x, b.y, b.w, b.h);
    c.globalAlpha = 1;
    c.strokeStyle = col;
    c.lineWidth = LW;
    if (drawing) c.setLineDash([Math.round(10 * k), Math.round(7 * k)]);
    c.strokeRect(b.x, b.y, b.w, b.h);
    c.setLineDash([]);
    // Corner handles, so the exact extent is readable even over a busy frame.
    var hs = Math.max(4, Math.round(5 * k));
    c.fillStyle = col;
    [[b.x, b.y], [b.x + b.w, b.y], [b.x, b.y + b.h], [b.x + b.w, b.y + b.h]].forEach(function(p) {
      c.fillRect(p[0] - hs, p[1] - hs, hs * 2, hs * 2);
    });
    var label = drawing
      ? Math.round(b.w) + "x" + Math.round(b.h)
      : b.cls + " #" + (i + 1);
    lchip(c, label, b.x, b.y - 6 * k, col, FS);
  });
  lcount_boxes();
  renderBoxList();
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

function boxFrom(a, b) {
  return {
    x: Math.min(a.x, b.x), y: Math.min(a.y, b.y),
    w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y),
    cls: lel("lcls").value,
  };
}

function dragBox() {
  return boxFrom({ x: ldrag.x0, y: ldrag.y0 }, { x: ldrag.x1, y: ldrag.y1 });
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
  // DISPLAY pixels -> SOURCE pixels. The server validates against the true resolution and
  // refuses a box that leaves the frame, so a scaling mistake fails loudly instead of
  // training on a wrong box.
  var sx = lframe.source_wh[0] / lframe.display_wh[0];
  var sy = lframe.source_wh[1] / lframe.display_wh[1];
  var out = lboxes.map(function(b) {
    return { x: b.x * sx, y: b.y * sy, w: b.w * sx, h: b.h * sy, cls: b.cls };
  });
  lsay("kaydediliyor…");
  fetch("/api/label/boxes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      clip: lcur.path, frame_idx: lframe.frame_idx,
      resolution_wh: lframe.source_wh, boxes: out,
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
lel("lbtn-undo").onclick = function() { if (lpending) { lpending = null; } else { lboxes.pop(); } drawLabel(); };
lel("lbtn-clear").onclick = function() { lboxes = []; lpending = null; drawLabel(); };

// Adds a box without touching the canvas. It exists as a diagnostic as much as a convenience:
// if this button produces a box in the list and the canvas while clicking the canvas does not,
// then drawing, listing and saving all work and the problem is in the pointer events alone -
// which is the one thing four rounds of reports could not distinguish.
lel("lbtn-test-box").onclick = function() {
  if (!lframe) { lsay("önce yukarıdan bir klip seçin", true); return; }
  var w = lframe.display_wh[0], h = lframe.display_wh[1];
  var bw = Math.max(8, Math.round(w / 8)), bh = Math.max(8, Math.round(h / 8));
  lpending = null;
  lboxes.push(boxFrom(
    { x: (w - bw) / 2, y: (h - bh) / 2 },
    { x: (w + bw) / 2, y: (h + bh) / 2 }
  ));
  drawLabel();
  lsay("Karenin ortasına " + bw + "x" + bh + " piksel test kutusu kondu (" + lboxes.length +
       " kutu). Fare hiç kullanılmadı: çizim, liste ve kayıt yolu çalışıyor.", false);
};

(function bindCanvas() {
  var cv = lel("lcv");
  var sawPointerEvent = false;
  var moves = 0;  // pointermove events in the current gesture, for the diagnostic below

  function startDrag(ev) {
    // Gated on the FRAME, not on the decoded picture (see drawLabel).
    if (!lframe) { lsay("önce yukarıdan bir klip seçin", true); return; }
    var p = canvasXY(ev);
    // Two-click mode: if a corner is already pending, this press is the opposite corner and
    // the box is finished here. The owner's other drawing tool on this page (the camera tab's
    // protection zone) is click-per-point, so "click two corners" is the habit the page
    // taught; requiring a drag made a correct action look like a broken feature.
    if (lpending) {
      lboxes.push(boxFrom(lpending, p));
      lpending = null;
      ldrag = null;
      drawLabel();
      lsay(lboxes.length + " kutu çizildi (iki tık). 'Kaydet (S)' ile yazın.", false);
      if (ev.preventDefault) ev.preventDefault();
      return;
    }
    moves = 0;
    ldrag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
    if (ev.pointerId !== undefined && cv.setPointerCapture) {
      try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* capture is a nicety */ }
    }
    if (ev.preventDefault) ev.preventDefault();
  }
  function moveDrag(ev) {
    var p = canvasXY(ev);
    lhover = p;      // the guide follows the cursor even when nothing is being drawn
    if (lpending) {  // rubber band from the pending corner to the cursor
      ldrag = { x0: lpending.x, y0: lpending.y, x1: p.x, y1: p.y };
      drawLabel();
      var pb = dragBox();
      lsay("ikinci köşe için tıklayın · şu an " + Math.round(pb.w) + "x" + Math.round(pb.h));
      return;
    }
    if (!ldrag) { drawLabel(); return; }   // no drag: still repaint, for the cursor guide
    moves += 1;
    ldrag.x1 = p.x; ldrag.y1 = p.y;
    drawLabel();
    // Live feedback, so a drag that is being received is visibly being received.
    var b = dragBox();
    lsay("çiziliyor: " + Math.round(b.w) + "x" + Math.round(b.h) + " piksel");
  }

  cv.addEventListener("pointerdown", function(ev) { sawPointerEvent = true; startDrag(ev); });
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
    lsay("(tıklama tuvalin üstündeki bir katmandan geldi, yine de alındı)");
    startDrag(ev);
  });
  cv.addEventListener("pointermove", moveDrag);
  cv.addEventListener("pointerleave", function() { lhover = null; drawLabel(); });
  // Mouse fallbacks, ignored the moment a pointer event is seen, so a browser that fires both
  // does not handle a drag twice. Insurance against the one failure mode that cannot be
  // observed from here: a browser where pointerdown never arrives at all.
  cv.addEventListener("mousedown", function(ev) { if (!sawPointerEvent) startDrag(ev); });
  cv.addEventListener("mousemove", function(ev) { if (!sawPointerEvent) moveDrag(ev); });
  // Bound on the window as well as the canvas: if the pointer is released outside the canvas
  // and setPointerCapture did not take, a canvas-only listener never fires and the drag stays
  // stuck forever with no way to finish a box.
  function finishDrag() {
    if (!ldrag) return;
    var b = dragBox();
    ldrag = null;
    // 2 px is the server's floor (a degenerate box crashes torchvision's box head). A stray
    // click is well under it. It used to be dropped in SILENCE, which from the outside is
    // identical to a broken page - the owner reported exactly that on 2026-12-05. It is still
    // dropped, but it now says why.
    if (b.w >= 4 && b.h >= 4) {
      lpending = null;
      lboxes.push(b);
      drawLabel();
      lsay(lboxes.length + " kutu çizildi. 'Kaydet (S)' ile yazın.", false);
      return;
    }
    // Too small to be a drag. That is NOT an error any more: it is the first corner of a
    // two-click box. The previous version rejected it, which is what the owner kept hitting.
    // The raw gesture numbers go on screen too, so if this ever fails again the next report
    // says which part did (how many pointermove events arrived, and where the press landed).
    lpending = { x: b.x, y: b.y };
    drawLabel();
    lsay(
      "Birinci köşe kondu (" + Math.round(b.x) + ", " + Math.round(b.y) + "). Karşı köşeye " +
      "tıklayın — ya da basılı tutup sürükleyin. [hareket olayı: " + moves + "]"
    );
  }
  cv.addEventListener("pointerup", finishDrag);
  cv.addEventListener("pointercancel", finishDrag);
  window.addEventListener("pointerup", finishDrag);
  window.addEventListener("mouseup", finishDrag);  // a browser without pointer events at all
})();

document.addEventListener("keydown", function(ev) {
  if (lel("tab-label").hidden) return;
  var t = ev.target.tagName;
  if (t === "INPUT" || t === "SELECT" || t === "TEXTAREA") return;
  var k = ev.key.toLowerCase();
  if (k === "d") step(+1);
  else if (k === "a") step(-1);
  else if (k === "s") saveFrame(false);
  else if (k === "z") { lboxes.pop(); drawLabel(); }
  else if (["1", "2", "3", "4"].indexOf(k) >= 0) {
    lel("lcls").selectedIndex = parseInt(k, 10) - 1;
  } else return;
  ev.preventDefault();
});

window.labelOnShow = function() { loadClips(); };
