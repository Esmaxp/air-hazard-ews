"use strict";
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

function lel(id) { return document.getElementById(id); }

function lsay(msg, bad) {
  var e = lel("lstat");
  e.textContent = msg;
  e.style.color = bad ? "#ff8a8a" : "#8fa3b8";
}

const LCLASS_COLOR = {
  drone: "#5ae6aa", airplane: "#6aa9ff", helicopter: "#ffc85a", bird: "#ff8ad8",
};

// ------------------------------------------------------------------ clip list and progress

function loadClips() {
  return fetch("/api/label/clips").then(function(r) { return r.json(); }).then(function(d) {
    lclips = d.clips || [];
    var sel = lel("lclip"), cur = sel.value;
    sel.innerHTML = '<option value="">Klip seç…</option>' + lclips.map(function(c) {
      var tag = c.video_role === "test" ? " [TEST – eğitmez]" : " [" + c.video_role + "]";
      var done = c.n_frames_labelled ? " · " + c.n_frames_labelled + " kare" : "";
      return '<option value="' + c.path + '">' + c.name + tag + done + "</option>";
    }).join("");
    if (cur) sel.value = cur;
    var tot = lclips.reduce(function(a, c) {
      return { f: a.f + c.n_frames_labelled, b: a.b + c.n_boxes,
               c: a.c + (c.n_frames_labelled > 0 ? 1 : 0) };
    }, { f: 0, b: 0, c: 0 });
    lel("lp-total").textContent = tot.c + " klip · " + tot.f + " kare · " + tot.b + " kutu";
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
  role.textContent = "Klip rolü: " + p.video_role + " — " + p.trainable_why;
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
      lel("lidx").textContent = d.frame_idx;
      lel("lcount").textContent = d.frame_count == null ? "?" : d.frame_count;
      var img = new Image();
      img.onload = function() { limg = img; drawLabel(); };
      img.src = "data:image/jpeg;base64," + d.image_b64;
      var note = d.frame_idx !== d.requested_idx
        ? " (istenen " + d.requested_idx + ", codec " + d.frame_idx + "'e indi — kaydedilen " +
          "kare numarası inilen kare)"
        : "";
      lsay("kare " + d.frame_idx + note + " · kaynak " + d.source_wh.join("x"));
    })
    .catch(function(e) { lsay("kare alınamadı: " + e, true); });
}

function drawLabel() {
  var cv = lel("lcv"), c = cv.getContext("2d");
  if (!limg) { c.clearRect(0, 0, cv.width, cv.height); return; }
  cv.width = lframe.display_wh[0];
  cv.height = lframe.display_wh[1];
  c.drawImage(limg, 0, 0, cv.width, cv.height);
  lboxes.concat(ldrag ? [dragBox()] : []).forEach(function(b, i) {
    var col = LCLASS_COLOR[b.cls] || "#e6edf5";
    c.strokeStyle = col; c.lineWidth = 2;
    c.strokeRect(b.x, b.y, b.w, b.h);
    c.fillStyle = col;
    c.font = "bold 13px sans-serif"; c.textAlign = "left";
    var label = b.cls + (i < lboxes.length ? " #" + (i + 1) : "");
    var tw = c.measureText(label).width;
    c.fillRect(b.x, Math.max(0, b.y - 16), tw + 8, 16);
    c.fillStyle = "#0f1419";
    c.fillText(label, b.x + 4, Math.max(12, b.y - 4));
  });
}

function dragBox() {
  var d = ldrag;
  return {
    x: Math.min(d.x0, d.x1), y: Math.min(d.y0, d.y1),
    w: Math.abs(d.x1 - d.x0), h: Math.abs(d.y1 - d.y0),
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
    lsay("kare " + d.frame_idx + " kaydedildi: " + d.n_boxes + " kutu. Toplam " +
         d.progress.n_frames_labelled + " kare.");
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
lel("lbtn-undo").onclick = function() { lboxes.pop(); drawLabel(); };
lel("lbtn-clear").onclick = function() { lboxes = []; drawLabel(); };

(function bindCanvas() {
  var cv = lel("lcv");
  cv.addEventListener("pointerdown", function(ev) {
    if (!limg) return;
    var p = canvasXY(ev);
    ldrag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
    cv.setPointerCapture(ev.pointerId);
  });
  cv.addEventListener("pointermove", function(ev) {
    if (!ldrag) return;
    var p = canvasXY(ev);
    ldrag.x1 = p.x; ldrag.y1 = p.y;
    drawLabel();
  });
  cv.addEventListener("pointerup", function() {
    if (!ldrag) return;
    var b = dragBox();
    ldrag = null;
    // 2 px is the server's floor (a degenerate box crashes torchvision's box head); a stray
    // click is well under it and is dropped silently rather than posted and refused.
    if (b.w >= 4 && b.h >= 4) lboxes.push(b);
    drawLabel();
  });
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
