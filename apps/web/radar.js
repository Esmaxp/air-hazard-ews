"use strict";
// "Radar Simülasyonu" tab: a 360° PPI (radar in the middle), targets from the live Track P
// chain, alarms at the frozen operating point, and replay of a recorded session.
// Data comes from /ws/radar (a RadarTargetSource adapter on the server). SIMULATION only.
const TRACK_COLORS = ["#36c6a0", "#6aa9ff", "#e0b341", "#e06ab4", "#9d7bff", "#ff8a5c", "#5cd6ff", "#c3e05a"];
// "manned" is one class on purpose: the radar chain has no rotor micro-Doppler, so it cannot
// tell a helicopter from an aeroplane, and naming one of the two would be a coin flip.
const CLASS_TR = {
  airplane: "uçak", helicopter: "helikopter", drone: "drone", bird: "kuş",
  manned: "insanlı uçak", unknown: "bilinmeyen",
};
const LEVEL_TR = { advisory: "DANIŞMA", caution: "DİKKAT", warning: "ALARM" };
const TRAIL_S = 6, ARROW_S = 5;
let rgrid = null, rzone = null, rws = null, rtargets = [], rtrails = {}, rdev = null, rlast_t = -1;
let ralarms = [], rmode = "live", rscan_s = 0.5, rscene = null, rsession = null, rraf = null, ranim = 0;
let rview_m = 200;  // DISPLAY range only; the chain always measures to grid.range_max_m

// The grid handed to planGeometry: the server's, plus the display zoom. Clamped to what the
// chain actually renders, so the view can never promise coverage the radar does not have.
function viewGrid() {
  var base = rgrid || { range_max_m: 1000, azimuth_min_deg: -180, azimuth_max_deg: 180 };
  return {
    range_max_m: base.range_max_m,
    azimuth_min_deg: base.azimuth_min_deg,
    azimuth_max_deg: base.azimuth_max_deg,
    view_range_m: Math.min(rview_m, base.range_max_m),
  };
}

// Pure geometry: full circle (azimuth span >= 350°) puts the radar in the centre of the
// canvas; a narrower fan keeps the old bottom-centre wedge. +north up, +east right.
// Closing brace at column 0 on purpose: tests/unit/test_web_radar_geometry.py extracts this
// function and runs it in node, so every inner brace stays indented.
function planGeometry(grid, W, H, dpr) {
  // `view_range_m` zooms the DRAWING only: the chain keeps rendering and tracking out to
  // grid.range_max_m (1000 m, E1's geometry, which the frozen alarm is tied to). The 60 m
  // protected volume is 6% of a 1000 m radius and unreadable, hence the default 200 m view.
  // It arrives through `grid` and not a global because the test runs this function standalone.
  var rMax = grid.view_range_m || grid.range_max_m;
  var aMin = grid.azimuth_min_deg * Math.PI / 180, aMax = grid.azimuth_max_deg * Math.PI / 180;
  var pad = 30 * (dpr || 1);
  var span = grid.azimuth_max_deg - grid.azimuth_min_deg;
  if (span >= 350) {
    var s = (Math.min(W, H) / 2 - pad) / rMax;
    return { W: W, H: H, full: true, cx: W / 2, cy: H / 2, base: H / 2, scale: s,
             rMax: rMax, range_chain_m: grid.range_max_m, aMin: aMin, aMax: aMax,
             px: function(e) { return W / 2 + e * s; },
             py: function(n) { return H / 2 - n * s; } };
  }
  var side = Math.max(Math.abs(Math.sin(aMin)), Math.abs(Math.sin(aMax)));
  var scale = Math.min((H - 2 * pad) / rMax, (W - 2 * pad) / (2 * rMax * side));
  return { W: W, H: H, full: false, cx: W / 2, cy: H - pad, base: H - pad, scale: scale,
           rMax: rMax, range_chain_m: grid.range_max_m, aMin: aMin, aMax: aMax,
           px: function(e) { return W / 2 + e * scale; },
           py: function(n) { return H - pad - n * scale; } };
}

function enu(t) {
  var a = t.azimuth_deg * Math.PI / 180;
  return { e: t.range_m * Math.sin(a), n: t.range_m * Math.cos(a) };
}

function hexA(hex, a) {
  var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
  return "rgba(" + r + "," + g + "," + b + "," + Math.max(0, Math.min(1, a)).toFixed(3) + ")";
}

function colorOf(no) { return TRACK_COLORS[Math.abs(no) % TRACK_COLORS.length]; }

// Ring spacing follows the zoom: a single 200 m ring on a 200 m view says nothing.
function ringStep(rMax) {
  if (rMax <= 250) return 50;
  if (rMax <= 600) return 100;
  return 200;
}

function drawGrid360(c, g) {
  c.font = "12px ui-monospace, monospace";
  var step = ringStep(g.rMax);
  for (var r = step; r <= g.rMax + 1e-6; r += step) {
    c.beginPath(); c.arc(g.cx, g.cy, r * g.scale, 0, 2 * Math.PI);
    c.strokeStyle = "rgba(160,180,200,0.26)"; c.setLineDash([4, 4]); c.lineWidth = 1; c.stroke(); c.setLineDash([]);
    c.fillStyle = "#8fa3b8"; c.textAlign = "left"; c.fillText(r + " m", g.cx + 4, g.cy - r * g.scale - 3);
  }
  // bearing lines every 30°, north emphasised, cardinal points labelled
  c.textAlign = "center";
  for (var d = 0; d < 360; d += 30) {
    var a = d * Math.PI / 180;
    var x = g.cx + Math.sin(a) * g.rMax * g.scale, y = g.cy - Math.cos(a) * g.rMax * g.scale;
    c.beginPath(); c.moveTo(g.cx, g.cy); c.lineTo(x, y);
    c.strokeStyle = d === 0 ? "rgba(200,220,240,0.45)" : "rgba(160,180,200,0.17)"; c.stroke();
    var lx = g.cx + Math.sin(a) * (g.rMax * g.scale + 16), ly = g.cy - Math.cos(a) * (g.rMax * g.scale + 16);
    var card = { 0: "K", 90: "D", 180: "G", 270: "B" }[d];
    c.fillStyle = card ? "#dce6f2" : "#73869c";
    c.font = card ? "bold 13px sans-serif" : "11px ui-monospace, monospace";
    c.fillText(card || d + "°", lx, ly + 4);
  }
}

function drawZone(c, g) {
  if (!rzone) return;
  var x = g.px(rzone.center_e_m), y = g.py(rzone.center_n_m), rr = rzone.radius_m * g.scale;
  var hot = ralarms.length > 0;
  c.beginPath(); c.arc(x, y, Math.max(rr, 3), 0, 2 * Math.PI);
  c.fillStyle = hot ? "rgba(224,48,48,0.18)" : "rgba(224,168,0,0.10)"; c.fill();
  c.strokeStyle = hot ? "rgba(255,90,90,0.95)" : "rgba(224,168,0,0.65)"; c.lineWidth = 2; c.stroke();
  c.fillStyle = hot ? "#ff8a8a" : "#c8a53c"; c.font = "11px sans-serif"; c.textAlign = "center";
  c.fillText("korunan hacim " + rzone.radius_m.toFixed(0) + " m", x, y - Math.max(rr, 3) - 5);
}

// The cosmetic sweep is DECOUPLED from the data rate (owner decision 2026-12-05). It used to
// complete one revolution per `rscan_s`, which made the owner's two complaints a single number:
// at 2 Hz the line spun 2 rev/s ("too fast") and the blips updated at that same 2 Hz ("frozen
// jumps"). Lowering the rate would have fixed the line and worsened the blips. So the line now
// runs at a fixed, readable rate and claims nothing about when a scan happened, while the data
// rate is free to rise. Blips are still NOT interpolated between scans - that would draw
// positions nothing measured.
var SWEEP_PERIOD_S = 1.0;

function drawSweep(c, g) {
  if (!g.full) return;
  var phase = (ranim / 1000) % SWEEP_PERIOD_S / SWEEP_PERIOD_S, a = phase * 2 * Math.PI;
  var R = g.rMax * g.scale;
  var grad = c.createLinearGradient(g.cx, g.cy, g.cx + Math.sin(a) * R, g.cy - Math.cos(a) * R);
  grad.addColorStop(0, "rgba(90,230,170,0.45)"); grad.addColorStop(1, "rgba(90,230,170,0)");
  c.beginPath(); c.moveTo(g.cx, g.cy); c.lineTo(g.cx + Math.sin(a) * R, g.cy - Math.cos(a) * R);
  c.strokeStyle = grad; c.lineWidth = 2; c.stroke();
}

function drawPlan() {
  var cv = document.getElementById("rcv"), c = cv.getContext("2d");
  var g = planGeometry(viewGrid(), cv.width, cv.height, 1);
  c.fillStyle = "#0f1419"; c.fillRect(0, 0, g.W, g.H);
  if (g.full) {
    c.beginPath(); c.arc(g.cx, g.cy, g.rMax * g.scale, 0, 2 * Math.PI);
    c.fillStyle = "rgba(106,169,255,0.05)"; c.fill();
    c.strokeStyle = "rgba(106,169,255,0.4)"; c.lineWidth = 1; c.stroke();
    drawGrid360(c, g);
  } else {
    c.beginPath(); c.moveTo(g.cx, g.base);
    for (var k = 0; k <= 40; k++) {
      var az = g.aMin + (g.aMax - g.aMin) * k / 40;
      c.lineTo(g.px(g.rMax * Math.sin(az)), g.py(g.rMax * Math.cos(az)));
    }
    c.closePath(); c.fillStyle = "rgba(106,169,255,0.07)"; c.fill();
    c.strokeStyle = "rgba(106,169,255,0.5)"; c.lineWidth = 1; c.stroke();
    c.font = "12px ui-monospace, monospace"; c.textAlign = "left";
    var fanStep = ringStep(g.rMax);
    for (var r = fanStep; r <= g.rMax + 1e-6; r += fanStep) {
      c.beginPath();
      for (var j = 0; j <= 60; j++) {
        var a2 = g.aMin + (g.aMax - g.aMin) * j / 60;
        var x2 = g.px(r * Math.sin(a2)), y2 = g.py(r * Math.cos(a2));
        if (j === 0) c.moveTo(x2, y2); else c.lineTo(x2, y2);
      }
      c.strokeStyle = "rgba(160,180,200,0.28)"; c.setLineDash([4, 4]); c.stroke(); c.setLineDash([]);
      c.fillStyle = "#8fa3b8"; c.fillText(r + " m", g.px(4), g.py(r) - 3);
    }
    c.textAlign = "center";
    for (var d = Math.ceil(g.aMin * 180 / Math.PI / 10) * 10; d <= g.aMax * 180 / Math.PI + 1e-6; d += 10) {
      var ar = d * Math.PI / 180;
      c.beginPath(); c.moveTo(g.cx, g.base);
      c.lineTo(g.px(g.rMax * Math.sin(ar)), g.py(g.rMax * Math.cos(ar)));
      c.strokeStyle = d === 0 ? "rgba(160,180,200,0.4)" : "rgba(160,180,200,0.2)"; c.stroke();
      c.fillStyle = "#8fa3b8";
      c.fillText(d + "°", g.px((g.rMax + 16 / g.scale) * Math.sin(ar)), g.py((g.rMax + 16 / g.scale) * Math.cos(ar)) + 4);
    }
  }
  drawZone(c, g);

  var alarmNos = {};
  ralarms.forEach(function(a) { alarmNos[a.target_no] = a.level; });
  var hidden = 0, hiddenAlarm = 0;
  rtargets.forEach(function(t) {
    // Outside the zoom the target is NOT dropped from the system - it stays in the table and
    // is counted below. Drawing it would put a blip outside the ring that claims to bound
    // the view.
    if (t.range_m > g.rMax) {
      hidden += 1;
      if (alarmNos[t.no]) hiddenAlarm += 1;
      return;
    }
    var col = colorOf(t.no), p = enu(t), tr = rtrails[t.no] || [];
    for (var i = 1; i < tr.length; i++) {
      c.strokeStyle = hexA(col, 0.45 * (1 - (rlast_t - tr[i].t) / TRAIL_S)); c.lineWidth = 2;
      c.beginPath(); c.moveTo(g.px(tr[i - 1].e), g.py(tr[i - 1].n)); c.lineTo(g.px(tr[i].e), g.py(tr[i].n)); c.stroke();
    }
    var x = g.px(p.e), y = g.py(p.n);
    c.strokeStyle = hexA(col, 0.9); c.lineWidth = 2;
    c.beginPath(); c.moveTo(x, y); c.lineTo(g.px(p.e + t.vx_mps * ARROW_S), g.py(p.n + t.vy_mps * ARROW_S)); c.stroke();
    if (alarmNos[t.no]) {
      c.strokeStyle = "rgba(255,70,70,0.95)"; c.lineWidth = 2;
      c.beginPath(); c.arc(x, y, 22, 0, 2 * Math.PI); c.stroke();
    }
    c.fillStyle = hexA(col, 0.2); c.beginPath(); c.arc(x, y, 15, 0, 2 * Math.PI); c.fill();
    c.fillStyle = t.status === "coasting" ? hexA(col, 0.45) : col;
    c.beginPath(); c.arc(x, y, 10, 0, 2 * Math.PI); c.fill();
    c.fillStyle = "#0f1419"; c.font = "bold 12px sans-serif"; c.textAlign = "center"; c.fillText(String(t.no), x, y + 4);
    c.fillStyle = "#cfd8e3"; c.font = "12px sans-serif"; c.textAlign = "left";
    c.fillText((CLASS_TR[t.cls] || t.cls) + (t.status === "coasting" ? " (körleme)" : ""), x + 18, y + 4);
  });
  // radar marker, on top of everything in the middle
  c.fillStyle = "#e6edf5"; c.beginPath(); c.arc(g.cx, g.cy, 5, 0, 2 * Math.PI); c.fill();
  drawSweep(c, g);
  c.textAlign = "right"; c.font = "12px sans-serif";
  c.fillStyle = "#8fa3b8";
  c.fillText("görüş " + g.rMax.toFixed(0) + " m · zincir " + g.range_chain_m.toFixed(0) + " m", g.W - 10, g.H - 10);
  if (hidden > 0) {
    c.fillStyle = hiddenAlarm > 0 ? "#ff8a8a" : "#c8a53c";
    c.fillText("görüş dışı: " + hidden + " hedef" + (hiddenAlarm > 0 ? " (" + hiddenAlarm + " alarmlı!)" : ""),
               g.W - 10, g.H - 26);
  }
  c.fillStyle = "rgba(255,90,90,0.9)"; c.font = "bold 14px sans-serif"; c.textAlign = "left";
  c.fillText("SİMÜLASYON", 10, 20);
  if (rmode === "replay") {
    c.fillStyle = "rgba(106,169,255,0.95)"; c.fillText("REPLAY" + (rsession ? " · " + rsession : ""), 10, 38);
  }
}

function animate() {
  ranim = performance.now();
  drawPlan();
  rraf = requestAnimationFrame(animate);
}

function renderTable() {
  var body = document.getElementById("rtbody");
  if (!rtargets.length) {
    body.innerHTML = '<tr><td colspan="6" style="text-align:left">(izleyici onaylanmış hedef bildirmiyor)</td></tr>';
    return;
  }
  var alarmNos = {};
  ralarms.forEach(function(a) { alarmNos[a.target_no] = a.level; });
  body.innerHTML = rtargets.map(function(t) {
    // The name alone is not the claim: the confidence and how many scans it was computed from
    // travel with it, because a class read off 4 scans is not the class read off 40.
    var name = CLASS_TR[t.cls] || t.cls;
    var cls = t.class_confidence == null
      ? '<span class="dim">' + name + "</span>"
      : name + ' <span class="dim">' + Math.round(t.class_confidence * 100) + "%" +
        (t.class_n_obs ? " · " + t.class_n_obs + " tarama" : "") + "</span>";
    return '<tr><td><span class="rno" style="background:' + colorOf(t.no) + '">' + t.no + "</span></td>" +
      '<td class="cls">' + cls + "</td><td>" + t.range_m.toFixed(0) + "</td><td>" +
      t.azimuth_deg.toFixed(1) + "</td><td>" + t.speed_mps.toFixed(1) + "</td><td>" +
      (alarmNos[t.no] ? LEVEL_TR[alarmNos[t.no]] : t.status === "coasting" ? "körleme" : "–") + "</td></tr>";
  }).join("");
}

function renderAlarms() {
  var box = document.getElementById("ralarm"), list = document.getElementById("ralarm-list");
  var worst = null, order = { advisory: 1, caution: 2, warning: 3 };
  ralarms.forEach(function(a) { if (!worst || order[a.level] > order[worst.level]) worst = a; });
  box.dataset.l = worst ? LEVEL_TR[worst.level] : "";
  box.textContent = worst ? LEVEL_TR[worst.level] + " · hedef " + worst.target_no : "Alarm yok";
  list.innerHTML = ralarms.length ? ralarms.map(function(a) {
    return "<li><b>" + LEVEL_TR[a.level] + "</b> · hedef " + a.target_no + " · menzil " + a.range_m.toFixed(0) +
      " m · olaya kalan " + (a.tte_s === null ? "–" : a.tte_s.toFixed(1) + " s") +
      " · P(olay≤" + a.horizon_s + " s) = " + a.p_event.toFixed(3) + " · sınıf: " + (CLASS_TR[a.cls] || a.cls) + "</li>";
  }).join("") : "";
}

// Writes into the "alarm eşiği nereden geliyor?" disclosure, not onto the panel: the numbers
// are required evidence (SC5 - nothing on screen without an experiment id) but they are not
// what an operator reads while watching the scope.
function renderOperatingPoint(op, alarmsEnabled, _classNote) {
  var el = document.getElementById("rop");
  if (!alarmsEnabled || !op) {
    el.innerHTML = "<b>Bu kaynak alarm üretmez.</b>";
    return;
  }
  var m = op.measured || {};
  el.innerHTML =
    "Çalışma noktası <b>dondurulmuş</b>: p_raise " + op.p_raise + " / p_clear " + op.p_clear +
    " · ölçülen <b>" + (m.false_alerts_per_hour === undefined ? "?" : m.false_alerts_per_hour.toFixed(2)) +
    " yanlış alarm/saat</b> (" + (m.benign_hours === undefined ? "?" : m.benign_hours.toFixed(2)) + " saat iyi-niyetli trafik)" +
    " · ortanca lead <b>" + (m.lead_time_s_median === null || m.lead_time_s_median === undefined ? "–" : m.lead_time_s_median.toFixed(1) + " s") +
    "</b> · lead ≥ 20 s geri çağırma " + (m.recall_at_lead_ge_20s === undefined ? "?" : m.recall_at_lead_ge_20s.toFixed(3)) +
    " · deney <code>" + op.experiment_id + "</code>" +
    (op.sc2_rate_target_met === false ? ' · <b style="color:#ef6475">SC2 karşılanmadı</b>' : "");
  // The class note is NOT appended here any more: it already lives in the class disclosure
  // beside the target list, and printing it twice is how the panel became a wall of text.
}

// The caption over the target list, and the long version inside the disclosure, are both read
// from the frozen file the server loaded - never written into this page. No file, no claim.
function renderClassModel(cm, classNote) {
  var src = document.getElementById("rclass-src");
  var why = document.getElementById("rclass-why");
  if (!cm) {
    src.textContent = "sınıf: yok (zincir sınıf-bağımsız)";
    if (classNote && why) why.textContent = classNote;
    return;
  }
  var m = cm.measured || {};
  src.textContent = "sınıf: " + cm.arm + " · doğrulama macro-F1 " +
    (m.val_macro_f1 === undefined ? "?" : m.val_macro_f1.toFixed(3));
  if (!why) return;
  var ci = m.val_macro_f1_ci95 || [];
  // Which statistic, named: `macro_f1_present` averages over the classes a sample actually
  // contains, and an older frozen file may carry the uncorrected one. Two different numbers
  // under one label is how a reader stops trusting the label.
  var stat = m.val_macro_f1_statistic ? " (" + m.val_macro_f1_statistic + ")" : "";
  why.innerHTML = (classNote || "") +
    "<br>Deney <code>" + cm.experiment_id + "</code> · kol <b>" + cm.arm + "</b>" +
    " · doğrulama macro-F1" + stat + " <b>" +
    (m.val_macro_f1 === undefined ? "?" : m.val_macro_f1.toFixed(3)) + "</b>" +
    (ci.length === 2 ? " [" + ci[0].toFixed(3) + ", " + ci[1].toFixed(3) + "]" : "") +
    (m.test_macro_f1 === undefined || m.test_macro_f1 === null ? "" :
      " · test macro-F1 <b>" + m.test_macro_f1.toFixed(3) + "</b> (bir kez puanlandı)") +
    " · bir ize ad verilmesi için en az <b>" + cm.min_observations + "</b> gözlem gerekir;" +
    " o ana kadar 'bilinmeyen' yazar." +
    "<br>Bu bir <b>yöntem gösterimidir</b>: sınıflandırıcı da sahne de aynı simülatörden gelir," +
    " gerçek drone ve kuş RCS'i dalgalanır ve örtüşür.";
}

// --------------------------------------------------- developer: the power map and its axes
//
// A canvas rather than an <img>, because the map carries axes: range in metres up the left and
// azimuth 0-360 deg along the bottom. The server's image is (range, azimuth) with far range on
// top and columns running -180..+180, so an axis that reads 0->360 needs the image drawn in two
// halves - the half at and above 0 deg first. Nothing is resampled: the halves are blitted and
// smoothing is off, so what you see is the cells the chain worked on.
const DEV_MAP_PAD = { l: 52, r: 10, t: 10, b: 30 };
let rdevMapImg = null;

function devMapGeom(cv, dev) {
  var g = dev.grid || {};
  return {
    x0: DEV_MAP_PAD.l,
    y0: DEV_MAP_PAD.t,
    w: cv.width - DEV_MAP_PAD.l - DEV_MAP_PAD.r,
    h: cv.height - DEV_MAP_PAD.t - DEV_MAP_PAD.b,
    nR: g.n_range || 200,
    nA: g.n_azimuth || 360,
    azMin: g.azimuth_min_deg === undefined ? -180 : g.azimuth_min_deg,
    azCell: g.azimuth_cell_deg || 1,
    rCell: g.range_cell_m || 5,
  };
}

// Where display azimuth 0 deg sits in the source image's columns.
function devSplitCol(gm) { return Math.round((0 - gm.azMin) / gm.azCell); }

function devMapXY(gm, rCell, aCell) {
  var split = devSplitCol(gm);
  var col = ((aCell - split) % gm.nA + gm.nA) % gm.nA;   // source column -> display column
  return {
    x: gm.x0 + (col + 0.5) * (gm.w / gm.nA),
    // The image is flipped (far range on top), so a high range index is a low y.
    y: gm.y0 + (gm.nR - 0.5 - rCell) * (gm.h / gm.nR),
  };
}

function drawDevMap(dev) {
  var cv = document.getElementById("dev-map");
  if (!cv || !dev.images || !dev.images.power_db) return;
  // Painted ONLY from onload, with the payload that carried the image captured in the closure.
  // Painting eagerly would draw the previous scan's pixels under this scan's plot markers -
  // a one-frame lag in which the T-labels sit next to cells that are not theirs.
  var img = new Image();
  img.onload = function() { rdevMapImg = img; paintDevMap(dev); };
  img.src = dev.images.power_db;
}

function paintDevMap(dev) {
  var cv = document.getElementById("dev-map");
  if (!cv || !rdevMapImg) return;
  var c = cv.getContext("2d");
  var gm = devMapGeom(cv, dev);
  c.clearRect(0, 0, cv.width, cv.height);
  c.imageSmoothingEnabled = false;

  var split = devSplitCol(gm);
  var right = gm.nA - split;                       // source columns [split, nA) = 0..180 deg
  var pxPerCol = gm.w / gm.nA;
  c.drawImage(rdevMapImg, split, 0, right, gm.nR, gm.x0, gm.y0, right * pxPerCol, gm.h);
  c.drawImage(rdevMapImg, 0, 0, split, gm.nR,
              gm.x0 + right * pxPerCol, gm.y0, split * pxPerCol, gm.h);
  c.strokeStyle = "#24333f";
  c.lineWidth = 1;
  c.strokeRect(gm.x0 - 0.5, gm.y0 - 0.5, gm.w + 1, gm.h + 1);

  // axes
  c.font = "11px sans-serif";
  c.fillStyle = "#7a8fa3";
  c.strokeStyle = "rgba(122,143,163,0.35)";
  c.textAlign = "center";
  c.textBaseline = "top";
  for (var az = 0; az <= 360; az += 30) {
    var x = gm.x0 + (az / 360) * gm.w;
    c.beginPath(); c.moveTo(x, gm.y0 + gm.h); c.lineTo(x, gm.y0 + gm.h + 4); c.stroke();
    if (az < 360) c.fillText(String(az) + "°", x, gm.y0 + gm.h + 6);
  }
  var rMax = gm.nR * gm.rCell;
  var step = rMax > 600 ? 200 : 100;
  c.textAlign = "right";
  c.textBaseline = "middle";
  for (var rm = 0; rm <= rMax; rm += step) {
    var y = gm.y0 + gm.h * (1 - rm / rMax);
    c.beginPath(); c.moveTo(gm.x0 - 4, y); c.lineTo(gm.x0, y); c.stroke();
    c.fillText(String(rm), gm.x0 - 7, y);
  }
  c.save();
  c.translate(12, gm.y0 + gm.h / 2);
  c.rotate(-Math.PI / 2);
  c.textAlign = "center";
  c.fillText("menzil (m)", 0, 0);
  c.restore();
  c.textAlign = "center";
  c.textBaseline = "top";
  c.fillText("azimut (°)", gm.x0 + gm.w / 2, gm.y0 + gm.h + 17);

  // the plots, where the chain put them
  (dev.plot_rows || []).forEach(function(row) {
    var p = devMapXY(gm, row.cell[0], row.cell[1]);
    c.strokeStyle = "#f0b400";
    c.lineWidth = 1.5;
    c.beginPath(); c.arc(p.x, p.y, 7, 0, 2 * Math.PI); c.stroke();
    c.fillStyle = "#f0b400";
    c.font = "bold 11px sans-serif";
    c.textAlign = "left";
    c.textBaseline = "bottom";
    c.fillText(row.label, p.x + 9, p.y - 3);
  });
}

// --------------------------------------------------- developer: one row per plot
function devStepCaption(step) {
  if (!step) return "";
  if (step.removed === 0 && step.added === 0) {
    return '<small class="nochange">değişiklik yok</small>';
  }
  var parts = [];
  if (step.removed) parts.push("−" + step.removed);
  if (step.added) parts.push("+" + step.added);
  return '<small class="changed">' + parts.join(" / ") + " hücre · kalan " + step.kept +
    "</small>";
}

function renderDevRows(dev) {
  var host = document.getElementById("dev-rows");
  if (!host) return;
  var n = dev.cutout_cells || 21;
  var nEl = document.getElementById("dev-cut-n");
  if (nEl) { nEl.textContent = n; document.getElementById("dev-cut-n2").textContent = n; }
  var rows = dev.plot_rows || [];
  host.innerHTML = rows.map(function(row) {
    var cuts = [
      ["1 · Güç", row.cutouts.power, '<small>' + row.snr_db + " dB tepe</small>"],
      ["2 · CFAR", row.cutouts.cfar, '<small>' + row.steps.cfar.kept + " hücre işaretli</small>"],
      ["3 · Açma", row.cutouts.opened, devStepCaption(row.steps.opened)],
      ["4 · Kapama", row.cutouts.closed, devStepCaption(row.steps.closed)],
    ].map(function(t) {
      return '<figure class="dev-cut"><figcaption>' + t[0] + "</figcaption>" +
        '<img alt="' + t[0] + '" src="' + t[1] + '" />' + t[2] + "</figure>";
    }).join("");
    return '<div class="dev-row"><div class="dev-id"><b>' + row.label + "</b>" +
      row.range_m + " m · " + row.azimuth_deg + "°<br>SNR " + row.snr_db + " dB · " +
      row.area_cells + " hücre<br><span class='meta'>hücre [" + row.cell[0] + ", " +
      row.cell[1] + "]" + (row.window.clipped ? " · pencere kenarda kırpıldı" : "") +
      "</span></div>" + cuts + "</div>";
  }).join("");
  var shown = rows.length, total = dev.n_plots_total === undefined ? shown : dev.n_plots_total;
  if (total > shown) {
    host.innerHTML += '<p class="meta">' + (total - shown) +
      " plot daha var, en güçlü " + shown + " tanesi gösteriliyor (SNR sırası).</p>";
  }
}

// --------------------------------------------------- plots outside the PPI's display range
function renderPlotViewNote(dev) {
  var el = document.getElementById("rplot-note");
  if (!el) return;
  var plots = dev.plots || [];
  var out = plots.filter(function(p) { return p.range_m > rview_m; }).length;
  var chain = rgrid ? rgrid.range_max_m : 1000;
  el.innerHTML = out
    ? "<b>" + out + " plot görüş dışında</b> (> " + rview_m.toFixed(0) +
      " m) — zincir " + chain.toFixed(0) + " m'ye kadar tarıyor, bu plotlar ölçüldü ama " +
      "bu yakınlaştırmada çizilmiyor."
    : "";
}

function renderDev(dev) {
  if (!dev) return;
  rdev = dev;
  var ids = { power_db: "dev-power", cfar_mask: "dev-cfar", opened: "dev-open", closed: "dev-close" };
  Object.keys(ids).forEach(function(k) { document.getElementById(ids[k]).src = dev.images[k]; });
  // The mask images are single flagged cells on a 200x360 grid, so counting dots by eye is
  // hopeless; the counts say the same thing readably.
  //
  // What the dots are, measured on 2026-12-05 over 20 scans of the live chain rather than
  // asserted: of the cells further than 4 cells from any target, 95% sit within +-2 azimuth
  // cells of a target's bearing - they are the targets' own range sidelobes. Only ~6 cells per
  // scan line up with nothing, a rate of 8.5e-5 against a nominal 1e-4, and a target-free frame
  // of the same config gives 7.9 cells at 1.1e-4. So the CFAR's false-alarm rate is what it
  // claims; the picture is busy because strong targets have long range tails, and the next two
  // stages are what remove them.
  var c = dev.cells;
  if (c) {
    document.getElementById("dev-cells").innerHTML =
      "Hücre sayısı: CFAR <b>" + c.cfar + "</b> → açma <b>" + c.opened + "</b> → kapama <b>" +
      c.closed + "</b> → bileşen <b>" + dev.num_components + "</b> → plot <b>" +
      dev.plots.length + "</b> &nbsp;·&nbsp; <span class='meta'>" + c.total +
      " hücrenin tamamında; işaretli hücrelerin çoğu hedeflerin menzil yan-lobu, " +
      "hedefle hizasız (gerçek gürültü) ≈ 6 hücre/tarama</span>";
  }
  if (c && dev.eliminated_cfar_cells !== undefined) {
    document.getElementById("dev-cells").innerHTML +=
      "<br><b>CFAR'ın " + dev.eliminated_cfar_cells + " hücresi plota dönüşmedi</b> " +
      "<span class='meta'>(açmanın sildiği, artı en küçük-alan kuralına takılan bileşenler)" +
      "</span>";
  }
  drawDevMap(dev);
  renderDevRows(dev);
  renderPlotViewNote(dev);
  document.getElementById("dev-plots").textContent = dev.plots.length
    ? dev.plots.map(function(p) { return p.range_m + " m / " + p.azimuth_deg + "°"; }).join("  ·  ") : "(yok)";
  var found = document.getElementById("dev-found");
  if (dev.truth) {
    found.innerHTML = dev.truth.length ? dev.truth.map(function(t) {
      return "<span>" + t.cls + " @ " + t.range_m + " m / " + t.azimuth_deg + "°</span>";
    }).join(" &nbsp;·&nbsp; ") : "(sahnede hedef yok)";
  } else if (dev.found_by_chain) {
    found.innerHTML = Object.keys(dev.found_by_chain).map(function(no) {
      return '<span class="rno" style="background:' + colorOf(+no) + '">' + no + "</span> " +
        (dev.found_by_chain[no] ? "bulundu" : "<b>bulunamadı</b>");
    }).join(" &nbsp; ");
  }
}

function onRadarMessage(m) {
  if (m.type === "started") {
    rgrid = m.grid; rzone = m.zone || null; rmode = m.mode || "live";
    rscan_s = m.scan_period_s || 0.5;
    document.getElementById("rsource").textContent = m.source_name;
    renderOperatingPoint(m.operating_point, m.alarms_enabled, m.class_note);
    renderClassModel(m.class_model, m.class_note);
    // One line on screen. The reasoning behind it (why the sweep line is cosmetic and why no
    // blip is ever interpolated) is in the "ekranda ne görüyorum?" disclosure in index.html -
    // kept available, kept off the panel.
    document.getElementById("rsweep-note").textContent =
      "Veri: her " + rscan_s.toFixed(1) + " s'de bir tam 360° kare · süpürme çizgisi: süslemedir (" +
      SWEEP_PERIOD_S.toFixed(1) + " s/tur), tarama anını göstermez.";
  } else if (m.type === "recording") {
    rsession = m.session_id;
    document.getElementById("rrec").textContent = "kaydediliyor → " + m.session_id;
  } else if (m.type === "snapshot") {
    if (m.t_s < rlast_t) rtrails = {};
    rmode = m.mode || rmode;
    if (m.replay_session_id) rsession = m.replay_session_id;
    rlast_t = m.t_s; rtargets = m.targets; ralarms = m.alarms || [];
    if (m.scene_id && m.scene_id !== rscene) { rscene = m.scene_id; rtrails = {}; }
    rtargets.forEach(function(t) {
      var p = enu(t), tr = rtrails[t.no] = rtrails[t.no] || [];
      tr.push({ e: p.e, n: p.n, t: m.t_s });
      while (tr.length && m.t_s - tr[0].t > TRAIL_S) tr.shift();
    });
    document.getElementById("rstat").textContent =
      (rmode === "replay" ? "REPLAY · " : "canlı · ") + "t = " + m.t_s.toFixed(1) + " s · " +
      rtargets.length + " hedef · " + ralarms.length + " alarm" + (m.scene_id ? " · sahne " + m.scene_id : "");
    renderTable(); renderAlarms(); renderDev(m.developer);
  } else if (m.type === "ended") {
    document.getElementById("rstat").textContent += " · akış bitti";
  } else if (m.type === "error") {
    document.getElementById("rstat").textContent = "Hata: " + m.message;
    document.getElementById("rop").innerHTML = '<b style="color:#ff8a8a">' + m.message + "</b>";
  }
}

function radarStartMessage() {
  var mode = document.getElementById("rmode").value;
  if (mode === "replay") {
    var sid = document.getElementById("rsessions").value;
    if (!sid) { document.getElementById("rstat").textContent = "Önce bir oturum seçin."; return null; }
    return { type: "start", replay: sid };
  }
  // Recording is always on since 2026-12-05 (the owner asked for the checkbox to go). It is
  // what SC6's replay half rests on, it costs a JSONL file under git-ignored data/, and the
  // session id still appears in the status line so a recording can be found and replayed.
  return { type: "start", source: mode, record: true };
}

function startRadar() {
  if (rws) return;
  var msg = radarStartMessage();
  if (!msg) return;
  rtargets = []; ralarms = []; rtrails = {}; rlast_t = -1; rscene = null; rsession = null;
  rmode = msg.replay ? "replay" : "live";
  document.getElementById("rrec").textContent = "";
  var proto = location.protocol === "https:" ? "wss://" : "ws://";
  rws = new WebSocket(proto + location.host + "/ws/radar");
  rws.onopen = function() { rws.send(JSON.stringify(msg)); };
  rws.onmessage = function(ev) { onRadarMessage(JSON.parse(ev.data)); };
  rws.onclose = function() { rws = null; };
  if (!rraf) animate();
}

function stopRadar() {
  if (rws) { try { rws.send(JSON.stringify({ type: "stop" })); } catch (e) {} rws.close(); rws = null; }
  if (rraf) { cancelAnimationFrame(rraf); rraf = null; }
  loadSessions();
}

function loadSessions() {
  fetch("/api/sessions").then(function(r) { return r.json(); }).then(function(d) {
    var sel = document.getElementById("rsessions"), cur = sel.value;
    sel.innerHTML = (d.sessions || []).map(function(s) {
      return '<option value="' + s.session_id + '">' + s.session_id + " · " + s.messages +
        " mesaj · " + s.size_mb + " MB</option>";
    }).join("") || '<option value="">(kayıt yok)</option>';
    if (cur) sel.value = cur;
  }).catch(function() {});
}

var TABS = ["camera", "radar", "label"];

function showTab(name) {
  TABS.forEach(function(t) {
    document.getElementById("tab-" + t).hidden = t !== name;
    document.getElementById("nav-" + t).classList.toggle("active", t === name);
  });
  if (name === "radar") { drawPlan(); loadSessions(); startRadar(); } else stopRadar();
  if (name === "label" && window.labelOnShow) window.labelOnShow();
}

TABS.forEach(function(t) {
  document.getElementById("nav-" + t).onclick = function() { showTab(t); };
});
document.getElementById("rbtn-start").onclick = function() { startRadar(); };
document.getElementById("rbtn-stop").onclick = function() { stopRadar(); };
document.getElementById("rbtn-restart").onclick = function() { stopRadar(); startRadar(); };
// Display only: no message is sent, no session restarts, nothing measured changes.
document.getElementById("rzoom").onchange = function() {
  rview_m = parseFloat(this.value) || 200;
  if (!rraf) drawPlan();  // repaint even when the animation loop is not running
};
document.getElementById("rmode").onchange = function() {
  var replay = this.value === "replay";
  document.getElementById("rsessions").disabled = !replay;
  stopRadar();
};
