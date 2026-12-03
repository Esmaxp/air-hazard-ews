"use strict";
// Fixed-camera warning UI: talks to /ws/fixed, draws boxes + zone, lists events.
const $ = (id) => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");
const COLORS = ["#4cc9f0", "#f72585", "#b5e48c", "#ffd166", "#c77dff", "#ff9f1c"];
let zone = [], closed = false, previewImg = null, ws = null, last = null;
const events = {};

function status(t, err) { const s = $("status"); s.textContent = t; s.style.color = err ? "#ff7b7b" : ""; }

function redraw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (last && last.img) ctx.drawImage(last.img, 0, 0, cv.width, cv.height);
  else if (previewImg) ctx.drawImage(previewImg, 0, 0, cv.width, cv.height);
  if (zone.length) {
    ctx.beginPath(); ctx.moveTo(zone[0][0], zone[0][1]);
    for (const p of zone.slice(1)) ctx.lineTo(p[0], p[1]);
    if (closed) ctx.closePath();
    ctx.lineWidth = 2; ctx.strokeStyle = "#00c8ff"; ctx.stroke();
    if (closed) { ctx.fillStyle = "rgba(0,200,255,.12)"; ctx.fill(); }
    ctx.fillStyle = "#00c8ff"; for (const p of zone) ctx.fillRect(p[0] - 3, p[1] - 3, 6, 6);
  }
  if (!last) return;
  if ($("show-raw").checked) {
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1; ctx.strokeStyle = "#ffffff99";
    for (const r of last.raw) ctx.strokeRect(r.box[0], r.box[1], r.box[2], r.box[3]);
    ctx.setLineDash([]);
  }
  for (const t of last.tracks) {
    const col = t.level === "ALARM" ? "#ff3030" : COLORS[t.track_id % COLORS.length];
    const [x, y, w, h] = t.box;
    ctx.lineWidth = t.level === "ALARM" ? 4 : 2; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h);
    const label = "#" + t.track_id + " " + t.class + " " + Math.round(t.confidence * 100) + "%" + (t.level ? " · " + t.level : "");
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

function addEvent(e) {
  events[e.event_id] = e;
  const d = document.createElement("div"); d.className = "fx-ev"; d.dataset.l = e.level; d.id = "ev" + e.event_id;
  const img = e.snapshot ? '<img src="/snapshots/' + e.snapshot + '" alt="anlık görüntü" />' : "<div></div>";
  d.innerHTML = img + "<div><b>" + e.level + "</b> · " + e.class + " " + Math.round(e.confidence * 100) + "%" +
    "<small>t = " + e.t_s.toFixed(1) + " s · iz #" + e.track_id + (e.in_zone ? " · bölgede" : "") + "</small>" +
    '<button type="button">Yanlış alarm</button></div>';
  d.querySelector("button").onclick = () => {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "false_alarm", event_id: e.event_id }));
    d.classList.add("fa"); e.fa = true; counts();
  };
  $("events").prepend(d); counts();
  if (e.level === "ALARM") setLevel("ALARM", "Bölgede drone: iz #" + e.track_id + ", t = " + e.t_s.toFixed(1) + " s");
  else if (e.level === "UYARI" && $("level").dataset.l !== "ALARM") setLevel("UYARI", "Bölgede drone ya da bilinmeyen nesne.");
  else if (!$("level").dataset.l) setLevel("BİLGİ", "Nesne görüldü.");
}
function counts() {
  const all = Object.values(events); $("ev-count").textContent = all.length;
  $("fa-count").textContent = all.filter((x) => x.fa).length;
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
      $("dev-info").innerHTML = "<dt>Model</dt><dd>" + d.model + "</dd><dt>Skor eşiği (validation'dan, dondurulmuş)</dt><dd>" + d.score_threshold + "</dd>";
      $("btn-start").disabled = true; $("btn-stop").disabled = false; return;
    }
    if (d.type === "ended") { status("Bitti."); ws = null; $("btn-start").disabled = false; $("btn-stop").disabled = true; return; }
    if (d.type !== "frame") return;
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
refreshLibrary();
