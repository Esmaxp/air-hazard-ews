"use strict";
// Fixed-camera warning UI: talks to /ws/fixed, draws boxes + zone, lists events.
const $ = (id) => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");
// One palette for the whole console: the same eight track colours as the radar tab's
// TRACK_COLORS, the protected zone in the same magenta both tabs use for a protected volume,
// and the alarm in the same crimson as the alarm panel. Two tabs drawing a protected zone in
// two different colours is how a reader learns to distrust the colours.
const COLORS = ["#36c6a0", "#6aa9ff", "#e0b341", "#e06ab4", "#9d7bff", "#ff8a5c", "#5cd6ff", "#c3e05a"];
const ZONE_COLOR = "#c0528f";
const ALARM_COLOR = "#e03b4e";
let zone = [], closed = false, previewImg = null, ws = null, last = null;
const events = {};

function status(t, err) { const s = $("status"); s.textContent = t; s.style.color = err ? "#ef6475" : ""; }

function redraw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (last && last.img) ctx.drawImage(last.img, 0, 0, cv.width, cv.height);
  else if (previewImg) ctx.drawImage(previewImg, 0, 0, cv.width, cv.height);
  if (zone.length) {
    ctx.beginPath(); ctx.moveTo(zone[0][0], zone[0][1]);
    for (const p of zone.slice(1)) ctx.lineTo(p[0], p[1]);
    if (closed) ctx.closePath();
    ctx.lineWidth = 2; ctx.strokeStyle = ZONE_COLOR; ctx.stroke();
    if (closed) { ctx.fillStyle = "rgba(192,82,143,.16)"; ctx.fill(); }
    ctx.fillStyle = ZONE_COLOR; for (const p of zone) ctx.fillRect(p[0] - 3, p[1] - 3, 6, 6);
  }
  if (!last) return;
  if ($("show-raw").checked) {
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1; ctx.strokeStyle = "#ffffff99";
    for (const r of last.raw) ctx.strokeRect(r.box[0], r.box[1], r.box[2], r.box[3]);
    ctx.setLineDash([]);
  }
  for (const t of last.tracks) {
    const col = t.level === "ALARM" ? ALARM_COLOR : COLORS[t.track_id % COLORS.length];
    const [x, y, w, h] = t.box;
    ctx.lineWidth = t.level === "ALARM" ? 4 : 2; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h);
    const label = "#" + t.track_id + " " + (CLASS_TR_EV[t.class] || t.class) + " " + Math.round(t.confidence * 100) + "%" + (t.level ? " · " + t.level : "");
    ctx.font = "14px sans-serif";
    const tw = ctx.measureText(label).width + 8;
    const lx = Math.min(x, cv.width - tw);
    ctx.fillStyle = col; ctx.fillRect(lx, Math.max(0, y - 20), tw, 20);
    ctx.fillStyle = "#000"; ctx.fillText(label, lx + 4, Math.max(14, y - 5));
  }
}

function loadPreview(path) {
  fetch("/api/video/preview?path=" + encodeURIComponent(path)).then((r) => r.json()).then((d) => {
    if (d.error) { status(d.error, true); return; }
    const im = new Image();
    im.onload = () => {
      cv.width = d.resolution_wh[0]; cv.height = d.resolution_wh[1];
      previewImg = im; last = null; zone = []; closed = false; redraw();
      $("btn-start").disabled = false;
      status("Önizleme yüklendi: " + path);
    };
    im.src = "data:image/jpeg;base64," + d.image_b64;
  }).catch((e) => status("Önizleme hatası: " + e, true));
}

function canvasXY(ev) {
  const r = cv.getBoundingClientRect();
  return [(ev.clientX - r.left) * cv.width / r.width, (ev.clientY - r.top) * cv.height / r.height];
}
cv.addEventListener("click", (ev) => { if (ws || closed || !previewImg) return; zone.push(canvasXY(ev)); zoneInfo(); redraw(); });
cv.addEventListener("dblclick", () => { if (zone.length >= 3) { closed = true; zoneInfo(); redraw(); } });
function zoneInfo() { $("zone-info").textContent = zone.length + " nokta" + (closed ? ", kapalı" : ""); }
$("btn-clear").onclick = () => { zone = []; closed = false; zoneInfo(); redraw(); };
$("btn-preview").onclick = () => { const p = $("path").value.trim(); if (p) loadPreview(p); };
$("btn-pick").onclick = () => $("file").click();
$("file").onchange = () => {
  const f = $("file").files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  status("Yükleniyor…");
  fetch("/api/video/upload", { method: "POST", body: fd }).then((r) => r.json()).then((d) => {
    if (d.error) { status(d.error, true); return; }
    $("path").value = d.path; loadPreview(d.path); refreshLibrary();
  });
};
function refreshLibrary() {
  fetch("/api/videos").then((r) => r.json()).then((d) => {
    const sel = $("library"); sel.innerHTML = '<option value="">Hazır klip…</option>';
    for (const v of d.videos) { const o = document.createElement("option"); o.value = v.path; o.textContent = v.group + " / " + v.name + " (" + v.size_mb + " MB)"; sel.appendChild(o); }
  });
}
$("library").onchange = () => { const p = $("library").value; if (p) { $("path").value = p; loadPreview(p); } };

function setLevel(l, detail) { const e = $("level"); e.dataset.l = l || ""; e.textContent = l || "Uyarı yok"; if (detail) $("level-detail").textContent = detail; }

// --- calibration panel (owner decision 2026-12-05: marks are LABELS, never a live threshold)
let trueClasses = ["drone", "airplane", "helicopter", "bird", "cloud", "other", "nothing"];
// Used by redraw() and addEvent() above as well: both run from event handlers,
// after this module has finished evaluating.
const CLASS_TR_EV = { drone: "drone", airplane: "uçak", helicopter: "helikopter", bird: "kuş", cloud: "bulut", other: "başka", nothing: "hiçbir şey" };
let lastT = 0;

// Marks go over HTTP, keyed by session id, NOT over the session socket. The clips are 6-30 s
// long, so by the time you have looked at a thumbnail and decided, the socket is closed - the
// first version of this panel sent marks over the socket and silently dropped every one of them.
let sessionId = null;

function sendMark(m, done) {
  if (!sessionId) { status("Henüz oturum yok: önce bir klip başlatın.", true); return false; }
  fetch("/api/marks", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, ...m }),
  })
    .then((r) => r.json().then((b) => ({ ok: r.ok, b: b })))
    .then(({ ok, b }) => {
      if (!ok || !b.stored) { status("İşaret reddedildi: " + (b.message || "bilinmeyen hata"), true); return; }
      status("İşaret diske yazıldı (" + b.verdict + (b.true_class ? " / " + b.true_class : "") +
        ") · bu oturumda " + b.marks_in_file + " işaret · rol " + b.clip_role +
        (b.usable_for_tuning ? "" : " · eşik seçimine kapalı"));
      $("stored-count").textContent = b.marks_in_file;
      if (done) done(b);
    })
    .catch((e) => status("İşaret gönderilemedi: " + e, true));
  return true;  // the POST is away; the status line reports what the server decided
}

function classSelect(eventId) {
  const opts = ['<option value="">gerçek sınıf…</option>']
    .concat(trueClasses.map((c) => '<option value="' + c + '">' + (CLASS_TR_EV[c] || c) + "</option>")).join("");
  return '<select class="ev-class" data-ev="' + eventId + '" aria-label="gerçek sınıf">' + opts + "</select>";
}

function addEvent(e) {
  events[e.event_id] = e;
  const d = document.createElement("div"); d.className = "fx-ev"; d.dataset.l = e.level; d.id = "ev" + e.event_id;
  const img = e.snapshot ? '<img src="/snapshots/' + e.snapshot + '" alt="anlık görüntü" />' : "<div></div>";
  d.innerHTML = img + "<div><b>" + e.level + "</b> · " + (CLASS_TR_EV[e.class] || e.class) + " " + Math.round(e.confidence * 100) + "%" +
    "<small>t = " + e.t_s.toFixed(1) + " s · iz #" + e.track_id + (e.in_zone ? " · bölgede" : "") + "</small>" +
    '<div class="ev-cal"><button type="button" data-v="correct">✓ Doğru</button>' +
    '<button type="button" data-v="wrong_class">✗ Sınıf yanlış</button>' +
    '<button type="button" data-v="false_alarm">✗ Hiçbir şey yoktu</button>' + classSelect(e.event_id) +
    '<span class="ev-mark"></span></div></div>';
  const mark = (verdict) => {
    const sel = d.querySelector(".ev-class");
    // "Sınıf yanlış" means the object is real and the name is wrong, so the right name IS the
    // mark. Without it the label would say only "not this", which trains nothing.
    if (verdict === "wrong_class" && !sel.value) {
      status("Sınıf yanlış dediniz: lütfen gerçek sınıfı da seçin.", true); sel.focus(); return;
    }
    // The row changes only after the server says the mark is on disk, so the screen never
    // shows a judgement that was not stored.
    sendMark({ verdict: verdict, event_id: e.event_id, t_s: e.t_s, true_class: sel.value || null }, () => {
      e.verdict = verdict; e.true_class = sel.value || null;
      d.classList.toggle("fa", verdict === "false_alarm");
      d.classList.toggle("wc", verdict === "wrong_class");
      const word = { correct: "✓ doğru", wrong_class: "✗ sınıf yanlış", false_alarm: "✗ hiçbir şey yoktu" }[verdict];
      d.querySelector(".ev-mark").textContent = word + " olarak kaydedildi" +
        (sel.value ? " · gerçek: " + (CLASS_TR_EV[sel.value] || sel.value) : "");
      counts();
    });
  };
  d.querySelectorAll(".ev-cal button").forEach((b) => { b.onclick = () => mark(b.dataset.v); });
  // Changing the class after a verdict re-sends the mark, so the label is never half-written.
  d.querySelector(".ev-class").onchange = () => { if (e.verdict) mark(e.verdict); };
  $("events").prepend(d); counts();
  if (e.level === "ALARM") setLevel("ALARM", "Bölgede drone: iz #" + e.track_id + ", t = " + e.t_s.toFixed(1) + " s");
  else if (e.level === "UYARI" && $("level").dataset.l !== "ALARM") setLevel("UYARI", "Bölgede drone ya da bilinmeyen nesne.");
  else if (!$("level").dataset.l) setLevel("BİLGİ", "Nesne görüldü.");
}

function counts() {
  const all = Object.values(events); $("ev-count").textContent = all.length;
  $("fa-count").textContent = all.filter((x) => x.verdict === "false_alarm" || x.fa).length;
  $("wc-count").textContent = all.filter((x) => x.verdict === "wrong_class").length;
  $("ok-count").textContent = all.filter((x) => x.verdict === "correct").length;
  $("unmarked-count").textContent = all.filter((x) => !x.verdict).length;
}

function showClipRole(r) {
  const el = $("clip-role");
  if (!el) return;
  const bad = r.usable_for_tuning === false;
  el.dataset.bad = bad ? "1" : "";
  el.innerHTML = "Klip rolü: <b>" + (r.clip_role || r.role) + "</b> — " +
    (bad ? "<b>bu klipten eşik seçilemez.</b> " : "doğrulama rolü, eşik seçimi için kullanılabilir. ") +
    "İşaretler yine kaydedilir. <small>" + (r.role_why || r.why || "") + "</small>";
}

$("btn-start").onclick = () => {
  if (zone.length && !closed) { status("Bölgeyi kapatmak için çift tıklayın ya da temizleyin.", true); return; }
  for (const k of Object.keys(events)) delete events[k];
  $("events").innerHTML = ""; counts(); setLevel("", "Alarm: bölgede en az 1 sn kalan, sınıfı drone olan nesne. Sınıfı belirsiz nesne alarm vermez.");
  ws = new WebSocket("ws://" + location.host + "/ws/fixed");
  ws.onopen = () => ws.send(JSON.stringify({ type: "start", video_path: $("path").value.trim(), zone_polygon_xy: closed ? zone : [], realtime: true }));
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.type === "error") { status(d.message, true); return; }
    if (d.type === "started") {
      status("Akış başladı.");
      sessionId = d.session_id || null;
      $("dev-info").innerHTML = "<dt>Model</dt><dd>" + d.model + "</dd><dt>Skor eşiği (validation'dan, dondurulmuş)</dt><dd>" + d.score_threshold + "</dd>";
      $("btn-start").disabled = true; $("btn-stop").disabled = false; return;
    }
    if (d.type === "clip_role") { showClipRole(d); return; }
    if (d.type === "mark_stored") {
      status("İşaret kaydedildi (" + d.verdict + (d.true_class ? " / " + d.true_class : "") +
        ") · rol " + d.clip_role + (d.usable_for_tuning ? "" : " · eşik seçimine kapalı"));
      return;
    }
    if (d.type === "mark_rejected") { status("İşaret reddedildi: " + d.message, true); return; }
    if (d.type === "ended") { status("Bitti."); ws = null; $("btn-start").disabled = false; $("btn-stop").disabled = true; return; }
    if (d.type !== "frame") return;
    lastT = d.t_s;
    const im = new Image();
    im.onload = () => { last = { img: im, tracks: d.tracks, raw: d.raw }; redraw(); };
    im.src = "data:image/jpeg;base64," + d.image_b64;
    $("raw-count").textContent = d.raw.length;
    $("stats").textContent = "t = " + d.t_s.toFixed(1) + " s · " + d.processed_fps + " kare/s işleniyor · kare süresi " + d.frame_ms + " ms · nesne: " + d.tracks.length;
    for (const e of d.events_new) addEvent(e);
  };
  ws.onclose = () => { ws = null; $("btn-start").disabled = false; $("btn-stop").disabled = true; };
};
$("btn-stop").onclick = () => { if (ws) ws.send(JSON.stringify({ type: "stop" })); };
$("show-raw").onchange = redraw;
// A noticed miss: there was a target and no alarm came. Keyed by the current frame time,
// because there is no event to point at. It is a lower bound on misses, never a recall
// denominator - the panel says so, and marks_to_labels.py refuses to turn it into a rate.
$("btn-missed").onclick = () => {
  sendMark({ verdict: "missed", t_s: lastT, true_class: $("missed-class").value || null }, () => {
    $("missed-count").textContent = +$("missed-count").textContent + 1;
  });
};
fetch("/api/marks/vocabulary").then((r) => r.json()).then((v) => { trueClasses = v.true_classes; }).catch(() => {});
refreshLibrary();
