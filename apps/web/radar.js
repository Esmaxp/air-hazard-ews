"use strict";
// "Radar Simülasyonu" tab: grid (range rings + azimuth lines), numbered targets, target list.
// Data comes from /ws/radar (a RadarTargetSource adapter on the server). SIMULATION only.
const TRACK_COLORS = ["#36c6a0", "#6aa9ff", "#e0b341", "#e06ab4", "#9d7bff", "#ff8a5c", "#5cd6ff", "#c3e05a"];
const CLASS_TR = { airplane: "uçak", helicopter: "helikopter", drone: "drone", bird: "kuş", unknown: "bilinmeyen" };
const TRAIL_S = 6, ARROW_S = 5;
let rgrid = null, rws = null, rtargets = [], rtrails = {}, rdev = null, rlast_t = -1;

// Pure geometry: radar at the bottom centre, +north up, +east right. Closing brace at column 0
// on purpose: tests/unit/test_web_radar_geometry.py extracts this function and runs it in node.
function planGeometry(grid, W, H, dpr) {
  var rMax = grid.range_max_m;
  var aMin = grid.azimuth_min_deg * Math.PI / 180, aMax = grid.azimuth_max_deg * Math.PI / 180;
  var pad = 30 * (dpr || 1);
  var side = Math.max(Math.abs(Math.sin(aMin)), Math.abs(Math.sin(aMax)));
  var scale = Math.min((H - 2 * pad) / rMax, (W - 2 * pad) / (2 * rMax * side));
  return { W: W, H: H, cx: W / 2, base: H - pad, scale: scale, rMax: rMax, aMin: aMin, aMax: aMax,
           px: function(e) { return W / 2 + e * scale; }, py: function(n) { return H - pad - n * scale; } };
}

function enu(t) {
  var a = t.azimuth_deg * Math.PI / 180;
  return { e: t.range_m * Math.sin(a), n: t.range_m * Math.cos(a) };
}

function drawPlan() {
  var cv = document.getElementById("rcv"), c = cv.getContext("2d");
  var g = planGeometry(rgrid || { range_max_m: 1000, azimuth_min_deg: -29, azimuth_max_deg: 29 }, cv.width, cv.height, 1);
  c.fillStyle = "#0f1419"; c.fillRect(0, 0, g.W, g.H);
  // FOV wedge
  c.beginPath(); c.moveTo(g.cx, g.base);
  for (var k = 0; k <= 40; k++) {
    var az = g.aMin + (g.aMax - g.aMin) * k / 40;
    c.lineTo(g.px(g.rMax * Math.sin(az)), g.py(g.rMax * Math.cos(az)));
  }
  c.closePath(); c.fillStyle = "rgba(106,169,255,0.07)"; c.fill();
  c.strokeStyle = "rgba(106,169,255,0.5)"; c.lineWidth = 1; c.stroke();
  // range rings every 200 m, labelled in metres
  c.font = "12px ui-monospace, monospace"; c.textAlign = "left";
  for (var r = 200; r <= g.rMax + 1e-6; r += 200) {
    c.beginPath();
    for (var j = 0; j <= 60; j++) {
      var a2 = g.aMin + (g.aMax - g.aMin) * j / 60;
      var x = g.px(r * Math.sin(a2)), y = g.py(r * Math.cos(a2));
      if (j === 0) c.moveTo(x, y); else c.lineTo(x, y);
    }
    c.strokeStyle = "rgba(160,180,200,0.28)"; c.setLineDash([4, 4]); c.stroke(); c.setLineDash([]);
    c.fillStyle = "#8fa3b8"; c.fillText(r + " m", g.px(4), g.py(r) - 3);
  }
  // azimuth lines every 10 deg, labelled in degrees
  c.textAlign = "center";
  for (var d = Math.ceil(g.aMin * 180 / Math.PI / 10) * 10; d <= g.aMax * 180 / Math.PI + 1e-6; d += 10) {
    var ar = d * Math.PI / 180;
    c.beginPath(); c.moveTo(g.cx, g.base);
    c.lineTo(g.px(g.rMax * Math.sin(ar)), g.py(g.rMax * Math.cos(ar)));
    c.strokeStyle = d === 0 ? "rgba(160,180,200,0.4)" : "rgba(160,180,200,0.2)"; c.stroke();
    c.fillStyle = "#8fa3b8";
    c.fillText(d + "°", g.px((g.rMax + 16 / g.scale) * Math.sin(ar)), g.py((g.rMax + 16 / g.scale) * Math.cos(ar)) + 4);
  }
  // radar marker
  c.fillStyle = "#e6edf5"; c.beginPath(); c.arc(g.cx, g.base, 5, 0, 2 * Math.PI); c.fill();
  // trails, arrows, numbered targets
  rtargets.forEach(function(t) {
    var col = TRACK_COLORS[(t.no - 1) % TRACK_COLORS.length], p = enu(t), tr = rtrails[t.no] || [];
    for (var i = 1; i < tr.length; i++) {
      c.strokeStyle = hexA(col, 0.45 * (1 - (rlast_t - tr[i].t) / TRAIL_S)); c.lineWidth = 2;
      c.beginPath(); c.moveTo(g.px(tr[i - 1].e), g.py(tr[i - 1].n)); c.lineTo(g.px(tr[i].e), g.py(tr[i].n)); c.stroke();
    }
    var x = g.px(p.e), y = g.py(p.n);
    c.strokeStyle = hexA(col, 0.9); c.lineWidth = 2;
    c.beginPath(); c.moveTo(x, y); c.lineTo(g.px(p.e + t.vx_mps * ARROW_S), g.py(p.n + t.vy_mps * ARROW_S)); c.stroke();
    c.fillStyle = hexA(col, 0.2); c.beginPath(); c.arc(x, y, 17, 0, 2 * Math.PI); c.fill();
    c.fillStyle = col; c.beginPath(); c.arc(x, y, 11, 0, 2 * Math.PI); c.fill();
    c.fillStyle = "#0f1419"; c.font = "bold 13px sans-serif"; c.textAlign = "center"; c.fillText(String(t.no), x, y + 4.5);
    c.fillStyle = "#cfd8e3"; c.font = "12px sans-serif"; c.textAlign = "left"; c.fillText(CLASS_TR[t.cls] || t.cls, x + 20, y + 4);
  });
  // watermark
  c.fillStyle = "rgba(255,90,90,0.9)"; c.font = "bold 14px sans-serif"; c.textAlign = "left";
  c.fillText("SİMÜLASYON", 10, 20);
}

function hexA(hex, a) {
  var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
  return "rgba(" + r + "," + g + "," + b + "," + Math.max(0, Math.min(1, a)).toFixed(3) + ")";
}

function renderTable() {
  var body = document.getElementById("rtbody");
  body.innerHTML = rtargets.map(function(t) {
    var col = TRACK_COLORS[(t.no - 1) % TRACK_COLORS.length];
    return '<tr><td><span class="rno" style="background:' + col + '">' + t.no + "</span></td><td>" +
      (CLASS_TR[t.cls] || t.cls) + "</td><td>" + t.range_m.toFixed(0) + "</td><td>" +
      t.azimuth_deg.toFixed(1) + "</td><td>" + t.speed_mps.toFixed(1) + "</td></tr>";
  }).join("");
}

function renderDev(dev) {
  if (!dev) return;
  rdev = dev;
  var ids = { power_db: "dev-power", cfar_mask: "dev-cfar", opened: "dev-open", closed: "dev-close" };
  Object.keys(ids).forEach(function(k) { document.getElementById(ids[k]).src = dev.images[k]; });
  document.getElementById("dev-plots").textContent = dev.plots.length
    ? dev.plots.map(function(p) { return p.range_m + " m / " + p.azimuth_deg + "°"; }).join("  ·  ") : "(yok)";
  var f = dev.found_by_chain || {};
  document.getElementById("dev-found").innerHTML = Object.keys(f).map(function(no) {
    return '<span class="rno" style="background:' + TRACK_COLORS[(no - 1) % TRACK_COLORS.length] + '">' + no + "</span> " +
      (f[no] ? "bulundu" : "<b>bulunamadı</b>");
  }).join(" &nbsp; ");
}

function onRadarMessage(m) {
  if (m.type === "started") {
    rgrid = m.grid;
    document.getElementById("rsource").textContent = m.source_name;
  } else if (m.type === "snapshot") {
    if (m.t_s < rlast_t) rtrails = {};
    rlast_t = m.t_s; rtargets = m.targets;
    rtargets.forEach(function(t) {
      var p = enu(t), tr = rtrails[t.no] = rtrails[t.no] || [];
      tr.push({ e: p.e, n: p.n, t: m.t_s });
      while (tr.length && m.t_s - tr[0].t > TRAIL_S) tr.shift();
    });
    document.getElementById("rstat").textContent = "t = " + m.t_s.toFixed(1) + " s · " + rtargets.length + " hedef";
    renderTable(); drawPlan(); renderDev(m.developer);
  } else if (m.type === "error") {
    document.getElementById("rstat").textContent = "Hata: " + m.message;
  }
}

function startRadar() {
  if (rws) return;
  var proto = location.protocol === "https:" ? "wss://" : "ws://";
  rws = new WebSocket(proto + location.host + "/ws/radar");
  rws.onopen = function() { rws.send(JSON.stringify({ type: "start" })); };
  rws.onmessage = function(ev) { onRadarMessage(JSON.parse(ev.data)); };
  rws.onclose = function() { rws = null; };
}

function stopRadar() { if (rws) { rws.close(); rws = null; } }

function showTab(name) {
  document.getElementById("tab-camera").hidden = name !== "camera";
  document.getElementById("tab-radar").hidden = name !== "radar";
  document.getElementById("nav-camera").classList.toggle("active", name === "camera");
  document.getElementById("nav-radar").classList.toggle("active", name === "radar");
  if (name === "radar") { drawPlan(); startRadar(); } else stopRadar();
}

document.getElementById("nav-camera").onclick = function() { showTab("camera"); };
document.getElementById("nav-radar").onclick = function() { showTab("radar"); };
