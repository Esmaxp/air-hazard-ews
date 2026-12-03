// Plain vanilla JS + Canvas frontend for the fused video+radar demo
// (T-5-01/T-5-05, ADR-005). No framework, no CDN - this file only displays
// contract objects (StreamMessage / VideoDetection / AlertView / ...)
// received over the WebSocket; it never computes a pipeline result itself.
// On-screen text is Turkish (owner decision 2026-12-01); identifiers stay English.

const $ = (id) => document.getElementById(id);

const videoPathInput = $("video-path");
const btnPreview = $("btn-preview");
const btnPickVideo = $("btn-pick-video");
const videoFileInput = $("video-file");
const videoLibrarySelect = $("video-library");
const uploadProgressEl = $("upload-progress");
const uploadBarEl = $("upload-bar");
const uploadLabelEl = $("upload-label");
const videoChosenEl = $("video-chosen");
const zoneControls = $("zone-controls");
const btnClearZone = $("btn-clear-zone");
const zoneStatus = $("zone-status");
const maxFpsInput = $("max-fps");
const seedInput = $("seed");
const recordEnable = $("record-enable");
const recordPathInput = $("record-path");
const realtimeEnable = $("realtime-enable");
const btnStart = $("btn-start");
const btnStop = $("btn-stop");
const statusEl = $("status");
const sourceLabelsEl = $("source-labels");
const assumptionsEl = $("assumptions-text");
const alertPanelEl = $("alert-panel");
const alertListEl = $("alert-list");
const alarmWordEl = $("alarm-word");
const alarmDetailEl = $("alarm-detail");
const videoStageStatusEl = $("video-stage-status");
const radarStageStatusEl = $("radar-stage-status");
const videoStageDescEl = $("video-stage-desc");
const radarStageDescEl = $("radar-stage-desc");
const radarAxisCaptionEl = $("radar-axis-caption");
const frameCounterEl = $("frame-counter");
const videoTimeEl = $("video-time");
const procRateEl = $("proc-rate");
const videoEmptyEl = $("video-empty");
const showCandidatesInput = $("show-candidates");
const candidateCountEl = $("candidate-count");
const classifierLineEl = $("classifier-line");
const radarEmptyEl = $("radar-empty");

const videoCanvas = $("video-canvas");
const videoOverlay = $("video-overlay");
const radarCanvas = $("radar-canvas");
const vctx = videoCanvas.getContext("2d");
const octx = videoOverlay.getContext("2d");
const rctx = radarCanvas.getContext("2d");

// Must match the custom properties in style.css (legend keys).
const OVERLAY_COLORS = {
  target: "#f0b400",
  targetFaint: "rgba(240, 180, 0, 0.55)",
  zone: "#a3336f",
  zoneFill: "rgba(163, 51, 111, 0.12)",
  plot: "#d7263d",
  ink: "#142231",
  warning: "#c0392b",
};
const DIN = '"Bahnschrift", "Segoe UI", system-ui, sans-serif';

const LEVEL_TR = { advisory: "Bilgi", caution: "Dikkat", warning: "Uyarı" };
const LEVEL_RANK = { advisory: 1, caution: 2, warning: 3 };
const CLASS_TR = { airplane: "uçak", helicopter: "helikopter", drone: "drone", bird: "kuş" };

const STAGE_INFO = {
  video: {
    "": "Canlı kare. Amber kutular en az 3 karedir izlenen nesneleri (sınıf iz boyunca çoğunluk oyuyla), kesikli çizgi iz geçmişini, macenta alan koruma bölgesini gösterir. Etiketteki 'hareket' nesneyi klasik zincirin (arka plan çıkarma) bulduğunu, 'görünüm' ise kameranın takip ettiği nesneleri de bulan ikinci dedektörün bulduğunu belirtir.",
    gray: "Renkli kare gri tona çevrilir; sonraki adımlar tek kanal üzerinde çalışır.",
    fg_mask: "Arka plan çıkarma (MOG2) her piksel için bir arka plan modeli öğrenir; bu kendi ikili maskesidir. Kamera hareketi önce ORB + RANSAC ile telafi edilir. Kameranın takip ettiği, görüntüde duran bir nesne arka plana karışır ve burada görünmez.",
    difference: "Fark görüntüsü: karenin MOG2'nin öğrendiği arka plandan mutlak farkı (0-255 gri ton). Parlak yerler arka plandan en çok ayrılan pikseller. Otsu bu görüntünün histogramına uygulanır.",
    otsu: "Otsu yöntemi fark görüntüsünün histogramını iki gruba (arka plan gürültüsü / değişen pikseller) en iyi ayıran eşiği seçer. Hedef yokken gürültüyü bölmesin diye eşik en az 25 gri seviyedir. Seçilen eşik panel altında yazar.",
    opened: "Morfolojik açma (aşındırma, sonra genişletme) küçük gürültü noktalarını siler.",
    closed: "Morfolojik kapama (genişletme, sonra aşındırma) nesne içindeki boşlukları doldurur.",
    labels: "Bağlı bileşen etiketleme her ayrı lekeyi bir aday nesne yapar. Sınıflandırıcı sonra bulutları eler.",
  },
  radar: {
    "": "Simüle radar görüntüsü. Koyu mavi yüksek yansıma demektir. Kırmızı noktalar CFAR tespitleri, amber halkalar tracker izleri, noktalı çizgi 10/30/60 s sonraki tahmini konumdur.",
    raw: "Video yörüngesinden üretilen ham radar gücü: hedef yansıması ve gürültü.",
    cfar_mask: "CA-CFAR her hücreyi çevresindeki hücrelerin ortalamasıyla karşılaştırır; yerel eşiği aşanlar tespit olur.",
    opened: "Morfolojik açma tek hücrelik yanlış alarmları temizler.",
    closed: "Morfolojik kapama aynı hedefe ait parçalanmış hücreleri birleştirir.",
    labelled: "Bağlı bileşen etiketleme her hedefi ayırır. Ağırlık merkezi bir plot olur ve tracker'a gider.",
  },
};

const SOURCE_LABEL_TR = {
  mode: "Mod",
  video_detector: "Video dedektörü",
  classifier: "Sınıflandırıcı",
  appearance_detector: "Görünüm dedektörü",
  radar_chain_status: "Radar zinciri durumu",
  image_plane_fallback: "Görüntü düzlemi yedeği",
};

let zonePoints = [];
let zoneClosed = false;
let ws = null;
let frameArrivals = [];
let lastTier = "none";
let lastMessage = null;

let latestStages = { video: {}, radar: {} };
let activeVideoStage = null;
let activeRadarStage = null;

// ---------------------------------------------------------------- state ---

function setStatus(text, state) {
  statusEl.textContent = text;
  if (state) document.body.dataset.state = state;
}

function markStep(n, done) {
  $("step-" + n).classList.toggle("is-done", !!done);
}

function resetMetrics() {
  frameArrivals = [];
  frameCounterEl.textContent = "–";
  videoTimeEl.textContent = "–";
  procRateEl.textContent = "–";
}

function updateMetrics(message) {
  var now = performance.now();
  frameArrivals.push(now);
  while (frameArrivals.length > 2 && now - frameArrivals[0] > 20000) frameArrivals.shift();
  var frameIdx = message.video_frame ? message.video_frame.frame_idx : null;
  frameCounterEl.textContent = frameIdx != null ? String(frameIdx) : "–";
  videoTimeEl.textContent = message.t_s != null ? message.t_s.toFixed(1) + " s" : "–";
  if (frameArrivals.length >= 2) {
    var spanS = (frameArrivals[frameArrivals.length - 1] - frameArrivals[0]) / 1000;
    var rate = spanS > 0 ? (frameArrivals.length - 1) / spanS : 0;
    procRateEl.textContent = (rate >= 1 ? rate.toFixed(1) : rate.toFixed(2)) + " kare/s";
  }
}

function setStageDesc(chain, stage) {
  var el = chain === "video" ? videoStageDescEl : radarStageDescEl;
  el.textContent = STAGE_INFO[chain][stage || ""] || "";
}

// --------------------------------------------------------------- images ---

function hasImage(tagged) {
  return !!tagged && (!!tagged.data_b64 || (tagged.__kind__ === "ndarray" && tagged.shape && tagged.shape.length === 2));
}

// Boolean masks (e.g. the radar CFAR mask) arrive as plain nested lists
// (wire.py only PNG-encodes numeric 2-D arrays); draw them min-max to gray.
function bitmapFromNdarray(tagged) {
  var h = tagged.shape[0], w = tagged.shape[1];
  var rows = tagged.data;
  var lo = Infinity, hi = -Infinity;
  for (var r = 0; r < h; r++) for (var c = 0; c < w; c++) {
    var v = +rows[r][c];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  var span = hi > lo ? hi - lo : 1;
  var img = new ImageData(w, h);
  for (var r2 = 0; r2 < h; r2++) for (var c2 = 0; c2 < w; c2++) {
    var g = Math.round(((+rows[r2][c2] - lo) / span) * 255);
    var i = (r2 * w + c2) * 4;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = g;
    img.data[i + 3] = 255;
  }
  return createImageBitmap(img);
}

function bitmapFromTagged(tagged) {
  if (!tagged.data_b64) return bitmapFromNdarray(tagged);
  var binary = atob(tagged.data_b64);
  var bytes = new Uint8Array(binary.length);
  for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  var blob = new Blob([bytes], { type: "image/" + (tagged.format === "png" ? "png" : "jpeg") });
  return createImageBitmap(blob);
}

// Radar intensity ramp: paper white (low) -> chart blue -> deep navy (high).
var RADAR_LUT = (function() {
  var stops = [
    [0.0, [246, 249, 251]],
    [0.35, [178, 204, 228]],
    [0.7, [28, 90, 158]],
    [1.0, [10, 31, 61]],
  ];
  var lut = new Uint8ClampedArray(256 * 3);
  for (var v = 0; v < 256; v++) {
    var t = v / 255;
    var k = 1;
    while (k < stops.length - 1 && t > stops[k][0]) k++;
    var a = stops[k - 1], b = stops[k];
    var f = (t - a[0]) / (b[0] - a[0]);
    for (var c = 0; c < 3; c++) lut[v * 3 + c] = a[1][c] + (b[1][c] - a[1][c]) * f;
  }
  return lut;
})();

// Returns an offscreen canvas holding the bitmap re-coloured with the radar ramp.
function chartColoured(bmp) {
  var off = document.createElement("canvas");
  off.width = bmp.width;
  off.height = bmp.height;
  var ctx = off.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  var img = ctx.getImageData(0, 0, off.width, off.height);
  var d = img.data;
  for (var i = 0; i < d.length; i += 4) {
    var v = d[i];
    d[i] = RADAR_LUT[v * 3];
    d[i + 1] = RADAR_LUT[v * 3 + 1];
    d[i + 2] = RADAR_LUT[v * 3 + 2];
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

function drawContain(ctx, src, cw, ch, smooth) {
  ctx.clearRect(0, 0, cw, ch);
  ctx.imageSmoothingEnabled = smooth !== false;
  var s = Math.min(cw / src.width, ch / src.height);
  var w = src.width * s, h = src.height * s;
  ctx.drawImage(src, (cw - w) / 2, (ch - h) / 2, w, h);
}

function drawThumb(chain, stage, tagged) {
  var btn = document.querySelector('.filmstrip[data-chain="' + chain + '"] button[data-stage="' + stage + '"]');
  if (!btn) return;
  var cv = btn.querySelector("canvas.thumb");
  if (!hasImage(tagged)) {
    btn.disabled = stage !== "";
    return;
  }
  btn.disabled = false;
  bitmapFromTagged(tagged).then(function(bmp) {
    var rect = cv.getBoundingClientRect();
    var dpr = window.devicePixelRatio || 1;
    cv.width = Math.max(32, Math.round(rect.width * dpr));
    cv.height = Math.max(18, Math.round(rect.height * dpr));
    var src = chain === "radar" ? chartColoured(bmp) : bmp;
    drawContain(cv.getContext("2d"), src, cv.width, cv.height, chain !== "radar");
    bmp.close();
  }).catch(function(err) { console.error("thumbnail decode failed:", err); });
}

function updateFilmstrips(message) {
  drawThumb("video", "", message.video_frame ? message.video_frame.image : null);
  ["gray", "fg_mask", "difference", "otsu", "opened", "closed", "labels"].forEach(function(k) {
    drawThumb("video", k, latestStages.video[k]);
  });
  drawThumb("radar", "", message.frame ? message.frame.image : null);
  ["raw", "cfar_mask", "opened", "closed", "labelled"].forEach(function(k) {
    drawThumb("radar", k, latestStages.radar[k]);
  });
}

// ---------------------------------------------------------- video panel ---

function drawZone(ctx) {
  if (zonePoints.length < 1) return;
  var lw = Math.max(2, videoOverlay.width / 480);
  ctx.strokeStyle = OVERLAY_COLORS.zone;
  ctx.lineWidth = lw;
  if (zonePoints.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(zonePoints[0][0], zonePoints[0][1]);
    for (const [x, y] of zonePoints.slice(1)) ctx.lineTo(x, y);
    if (zoneClosed) {
      ctx.closePath();
      ctx.fillStyle = OVERLAY_COLORS.zoneFill;
      ctx.fill();
    } else {
      ctx.setLineDash([lw * 4, lw * 3]);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = OVERLAY_COLORS.zone;
  for (const [x, y] of zonePoints) {
    ctx.beginPath();
    ctx.arc(x, y, lw * 2.2, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawTag(ctx, text, x, y, scale) {
  var fs = Math.round(13 * scale);
  ctx.font = "600 " + fs + "px " + DIN;
  var padX = 5 * scale, h = fs + 6 * scale;
  var w = ctx.measureText(text).width + padX * 2;
  var top = y - h - 2 * scale;
  if (top < 0) top = y + 2 * scale;
  ctx.fillStyle = OVERLAY_COLORS.target;
  ctx.fillRect(x, top, w, h);
  ctx.fillStyle = OVERLAY_COLORS.ink;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + padX, top + h / 2 + 0.5);
  ctx.textBaseline = "alphabetic";
}

function trackLabel(tr) {
  // No class yet: "sınıflanıyor…" while the classifier runs (first frames of a
  // track), "sınıfsız" only when the classifier itself is unavailable.
  var clfOk = latestStages.classifier ? latestStages.classifier.available : true;
  var cls = tr.visual_class
    ? (CLASS_TR[tr.visual_class] || tr.visual_class)
    : (clfOk ? "sınıflanıyor…" : "sınıfsız");
  var conf = tr.visual_class && tr.visual_class_confidence != null
    ? " %" + Math.round(tr.visual_class_confidence * 100) : "";
  // Which detector found the object this frame: motion chain (classical
  // image processing) or the appearance detector (ADR-007).
  var src = tr.detector === "appearance" ? " · görünüm" : tr.detector === "motion" ? " · hareket" : "";
  return "#" + tr.track_id + " " + cls + conf + src;
}

// Tracked objects (confirmed over >= 3 frames, class = majority vote along
// the track) are what the video panel shows. Raw per-frame candidates are
// optional, behind the toggle.
function redrawOverlay(detections) {
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
  drawZone(octx);
  var scale = Math.max(1, videoOverlay.width / 960);
  detections = detections || [];
  candidateCountEl.textContent = "(" + detections.length + ")";
  if (showCandidatesInput.checked) {
    octx.strokeStyle = OVERLAY_COLORS.targetFaint;
    octx.lineWidth = 1 * scale;
    for (const det of detections) {
      const [x, y, w, h] = det.bbox_xywh_px;
      octx.strokeRect(x, y, w, h);
    }
  }
  var tracks = latestStages.video_tracks || [];
  for (const tr of tracks) {
    var trail = tr.trail_xy_px || [];
    if (trail.length > 1) {
      octx.strokeStyle = OVERLAY_COLORS.target;
      octx.lineWidth = 2 * scale;
      octx.setLineDash([5 * scale, 4 * scale]);
      octx.beginPath();
      octx.moveTo(trail[0][0], trail[0][1]);
      for (var i = 1; i < trail.length; i++) octx.lineTo(trail[i][0], trail[i][1]);
      octx.stroke();
      octx.setLineDash([]);
    }
    if (tr.bbox_xywh_px) {
      const [x, y, w, h] = tr.bbox_xywh_px;
      octx.strokeStyle = OVERLAY_COLORS.target;
      octx.lineWidth = (tr.is_primary ? 3 : 2) * scale;
      octx.strokeRect(x, y, w, h);
      drawTag(octx, trackLabel(tr), x, y, scale);
    }
  }
}

var _videoSeq = 0;

function renderVideoPanel(message) {
  var stageKey = activeVideoStage;
  var imageObj = stageKey ? latestStages.video[stageKey] : (message.video_frame ? message.video_frame.image : null);
  if (!hasImage(imageObj)) {
    redrawOverlay(message.video_detections);
    return;
  }
  var seq = ++_videoSeq;
  bitmapFromTagged(imageObj).then(function(bmp) {
    if (_videoSeq !== seq) { bmp.close(); return; }
    videoCanvas.width = bmp.width;
    videoCanvas.height = bmp.height;
    videoOverlay.width = bmp.width;
    videoOverlay.height = bmp.height;
    vctx.drawImage(bmp, 0, 0);
    videoEmptyEl.hidden = true;
    if (!stageKey) redrawOverlay(message.video_detections);
    else octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
    bmp.close();
  }).catch(function(err) { console.error("video frame decode failed:", err); });
}

// ---------------------------------------------------------- radar panel ---

function nearestIndex(values, target) {
  var bestIdx = 0, bestDist = Infinity;
  for (var i = 0; i < values.length; i++) {
    var d = Math.abs(values[i] - target);
    if (d < bestDist) { bestDist = d; bestIdx = i; }
  }
  return bestIdx;
}

function niceStep(span, targetTicks) {
  var raw = span / targetTicks;
  var mag = Math.pow(10, Math.floor(Math.log10(raw)));
  var n = raw / mag;
  return (n < 1.5 ? 1 : n < 3.5 ? 2 : n < 7.5 ? 5 : 10) * mag;
}

function updateRadarAxisCaption(frame) {
  if (!frame || !frame.range_axis_m || !frame.azimuth_axis_rad) return;
  var r = frame.range_axis_m.data, a = frame.azimuth_axis_rad.data;
  if (!r || !a || !r.length || !a.length) return;
  var deg = function(rad) { return Math.round(rad * 180 / Math.PI) + "°"; };
  radarAxisCaptionEl.textContent =
    "Dikey eksen menzil: " + Math.round(r[0]) + " m (üst) ile " + Math.round(r[r.length - 1]) +
    " m (alt) arası. Yatay eksen azimut: " + deg(a[0]) + " ile " + deg(a[a.length - 1]) + " arası.";
}

// Chart graticule: faint range and azimuth lines with labels.
function drawRadarGraticule(frame) {
  var r = frame.range_axis_m.data, a = frame.azimuth_axis_rad.data;
  var W = radarCanvas.width, H = radarCanvas.height;
  var dpr = window.devicePixelRatio || 1;
  rctx.save();
  rctx.strokeStyle = "rgba(20, 34, 49, 0.18)";
  rctx.fillStyle = "rgba(20, 34, 49, 0.7)";
  rctx.lineWidth = dpr;
  rctx.font = "500 " + Math.round(12 * dpr) + "px " + DIN;
  var rStep = niceStep(r[r.length - 1] - r[0], 4);
  for (var rv = Math.ceil(r[0] / rStep) * rStep; rv <= r[r.length - 1]; rv += rStep) {
    var y = ((rv - r[0]) / (r[r.length - 1] - r[0])) * H;
    if (y < 4 || y > H - 4) continue;
    rctx.beginPath(); rctx.moveTo(0, y + 0.5); rctx.lineTo(W, y + 0.5); rctx.stroke();
    rctx.fillText(Math.round(rv) + " m", 6 * dpr, y - 4 * dpr);
  }
  var aDeg0 = a[0] * 180 / Math.PI, aDeg1 = a[a.length - 1] * 180 / Math.PI;
  var aStep = niceStep(aDeg1 - aDeg0, 4);
  for (var av = Math.ceil(aDeg0 / aStep) * aStep; av <= aDeg1; av += aStep) {
    var x = ((av - aDeg0) / (aDeg1 - aDeg0)) * W;
    if (x < 4 || x > W - 4) continue;
    rctx.beginPath(); rctx.moveTo(x + 0.5, 0); rctx.lineTo(x + 0.5, H); rctx.stroke();
    rctx.fillText(Math.round(av) + "°", x + 4 * dpr, H - 6 * dpr);
  }
  rctx.restore();
}

// ENU east/north (m) -> radar canvas pixel (continuous, cell centres at +0.5).
function enuToRadarCanvas(frame, east, north) {
  var r = frame.range_axis_m.data, a = frame.azimuth_axis_rad.data;
  var range = Math.hypot(east, north), az = Math.atan2(east, north);
  var nR = r.length, nA = a.length;
  var dr = nR > 1 ? (r[nR - 1] - r[0]) / (nR - 1) : 1;
  var da = nA > 1 ? (a[nA - 1] - a[0]) / (nA - 1) : 1;
  var col = (az - a[0]) / da + 0.5, row = (range - r[0]) / dr + 0.5;
  return [col * radarCanvas.width / nA, row * radarCanvas.height / nR];
}

// Mean predicted position per horizon (CV forecaster: Gaussian mixture).
function forecastMeans(fc) {
  var mm = fc.mixture_means && fc.mixture_means.data;
  if (mm) {
    return mm.map(function(comps) {
      var e = 0, n = 0;
      comps.forEach(function(c) { e += c[0]; n += c[1]; });
      return [e / comps.length, n / comps.length];
    });
  }
  var s = fc.samples && fc.samples.data;
  if (s) {
    return s.map(function(smp) {
      var e = 0, n = 0;
      smp.forEach(function(c) { e += c[0]; n += c[1]; });
      return [e / smp.length, n / smp.length];
    });
  }
  return [];
}

function drawRadarForecasts(frame, tracks, forecasts) {
  if (!forecasts || !forecasts.length) return;
  var dpr = window.devicePixelRatio || 1;
  var byId = {};
  (tracks || []).forEach(function(t) { byId[t.track_id] = t; });
  rctx.save();
  rctx.strokeStyle = OVERLAY_COLORS.target;
  rctx.fillStyle = OVERLAY_COLORS.target;
  rctx.lineWidth = 2 * dpr;
  rctx.font = "600 " + Math.round(11 * dpr) + "px " + DIN;
  forecasts.forEach(function(fc) {
    var tr = byId[fc.track_id];
    if (!tr) return;
    var start = enuToRadarCanvas(frame, tr.state_mean.data[0], tr.state_mean.data[1]);
    var pts = forecastMeans(fc).map(function(p) { return enuToRadarCanvas(frame, p[0], p[1]); });
    rctx.setLineDash([2 * dpr, 4 * dpr]);
    rctx.beginPath();
    rctx.moveTo(start[0], start[1]);
    pts.forEach(function(p) { rctx.lineTo(p[0], p[1]); });
    rctx.stroke();
    rctx.setLineDash([]);
    pts.forEach(function(p, i) {
      rctx.beginPath();
      rctx.arc(p[0], p[1], 3.5 * dpr, 0, 2 * Math.PI);
      rctx.fill();
      rctx.fillText(Math.round(fc.horizons_s[i]) + " s", p[0] + 6 * dpr, p[1] - 4 * dpr);
    });
  });
  rctx.restore();
}

function drawRadarOverlay(frame, plots, tracks) {
  if (!frame) return;
  var shape = frame.image.shape;
  var rangeAxis = frame.range_axis_m.data;
  var azimuthAxis = frame.azimuth_axis_rad.data;
  var sx = radarCanvas.width / shape[1];
  var sy = radarCanvas.height / shape[0];
  var dpr = window.devicePixelRatio || 1;
  drawRadarGraticule(frame);
  rctx.fillStyle = OVERLAY_COLORS.plot;
  for (const plot of plots || []) {
    var px = (nearestIndex(azimuthAxis, plot.azimuth_rad) + 0.5) * sx;
    var py = (nearestIndex(rangeAxis, plot.range_m) + 0.5) * sy;
    rctx.beginPath();
    rctx.arc(px, py, 4.5 * dpr, 0, 2 * Math.PI);
    rctx.fill();
  }
  drawRadarForecasts(frame, tracks, lastMessage ? lastMessage.forecasts : null);
  rctx.strokeStyle = OVERLAY_COLORS.target;
  rctx.lineWidth = 2.5 * dpr;
  for (const track of tracks || []) {
    var east = track.state_mean.data[0];
    var north = track.state_mean.data[1];
    var tx = (nearestIndex(azimuthAxis, Math.atan2(east, north)) + 0.5) * sx;
    var ty = (nearestIndex(rangeAxis, Math.hypot(east, north)) + 0.5) * sy;
    rctx.beginPath();
    rctx.arc(tx, ty, 10 * dpr, 0, 2 * Math.PI);
    rctx.stroke();
  }
}

var _radarSeq = 0;

// The radar canvas is a chart: fixed 4:3 frame at device resolution, the
// range-azimuth grid stretched to fill it, labels drawn crisp on top.
function sizeRadarCanvas() {
  var dpr = window.devicePixelRatio || 1;
  var w = Math.round((radarCanvas.clientWidth || 480) * dpr);
  radarCanvas.width = w;
  radarCanvas.height = Math.round(w * 0.75);
}

// Fixed dB colour scale: the server maps power to dB on a window that never changes
// (wire.encode_scalar_field_db), so one colour always means the same level. The legend is
// drawn from that window's own vmin/vmax; it is skipped for mask stages (no units).
const radarLegend = $("radar-legend");
function drawRadarLegend(imageObj) {
  if (!radarLegend) return;
  var c = radarLegend.getContext("2d");
  c.clearRect(0, 0, radarLegend.width, radarLegend.height);
  if (!imageObj || typeof imageObj.units !== "string") return;
  var W = radarLegend.width, barH = 12, x0 = 40, x1 = W - 40;
  for (var x = x0; x < x1; x++) {
    var v = Math.round((x - x0) / (x1 - x0) * 255);
    c.fillStyle = "rgb(" + RADAR_LUT[v * 3] + "," + RADAR_LUT[v * 3 + 1] + "," + RADAR_LUT[v * 3 + 2] + ")";
    c.fillRect(x, 2, 1, barH);
  }
  c.fillStyle = "#5b6b7c"; c.font = "11px sans-serif"; c.textAlign = "center";
  var lo = imageObj.vmin, hi = imageObj.vmax;
  for (var d = Math.ceil(lo / 10) * 10; d <= hi; d += 10) {
    var tx = x0 + (d - lo) / (hi - lo) * (x1 - x0);
    c.fillRect(tx, 2 + barH, 1, 3);
    c.fillText(d + " dB", tx, 2 + barH + 15);
  }
  c.textAlign = "right"; c.fillText("sabit ölçek: gürültü tabanı ≈ 0 dB", W - 2, radarLegend.height - 3);
}

function renderRadarPanel(message) {
  var stageKey = activeRadarStage;
  var imageObj = stageKey ? latestStages.radar[stageKey] : (message.frame ? message.frame.image : null);
  updateRadarAxisCaption(message.frame);
  if (!hasImage(imageObj)) return;
  drawRadarLegend(stageKey ? null : imageObj);
  var seq = ++_radarSeq;
  bitmapFromTagged(imageObj).then(function(bmp) {
    if (_radarSeq !== seq) { bmp.close(); return; }
    sizeRadarCanvas();
    rctx.imageSmoothingEnabled = false;
    rctx.drawImage(chartColoured(bmp), 0, 0, radarCanvas.width, radarCanvas.height);
    radarEmptyEl.hidden = true;
    if (!stageKey) drawRadarOverlay(message.frame, message.plots, message.tracks);
    else if (message.frame) drawRadarGraticule(message.frame);
    bmp.close();
  }).catch(function(err) { console.error("radar frame decode failed:", err); });
}

// ------------------------------------------------ top-down plan view ---
// Main radar view (sense-main style): sensor at the bottom centre, FOV wedge, range
// rings (m), bearing lines (deg), tracks with a stable colour per id, fading trail,
// velocity arrow, hollow = coasting. It draws the SIMULATED tracks only; the strip
// above it says so. The range-azimuth image lives in the developer tab.

const planCanvas = $("plan-canvas");
const pctx = planCanvas.getContext("2d");
const planEmptyEl = $("plan-empty");
const simStripMetaEl = $("sim-strip-meta");
const PLAN_COLORS = ["#36c6a0", "#6aa9ff", "#e0b341", "#e06ab4", "#9d7bff", "#ff8a5c", "#5cd6ff", "#c3e05a"];
const PLAN_TRAIL_MS = 4000;
let planTrails = {};   // track_id -> [{e, n, t}]

function hexAlpha(hex, a) {
  var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
  return "rgba(" + r + "," + g + "," + b + "," + Math.max(0, Math.min(1, a)).toFixed(3) + ")";
}

// ENU east/north (m) -> plan canvas pixel; sensor at (cx, base), north is up.
function planGeometry(frame) {
  var W = planCanvas.width, H = planCanvas.height;
  var r = frame.range_axis_m.data, a = frame.azimuth_axis_rad.data;
  var rMax = r[r.length - 1] + (r.length > 1 ? (r[1] - r[0]) / 2 : 0);
  var da = a.length > 1 ? (a[1] - a[0]) : 0;
  var aMin = a[0] - da / 2, aMax = a[a.length - 1] + da / 2;
  var pad = 28 * (window.devicePixelRatio || 1);
  var scale = Math.min((H - 2 * pad) / rMax, (W - 2 * pad) / (2 * rMax * Math.sin(Math.max(Math.abs(aMin), Math.abs(aMax)))));
  return { W: W, H: H, cx: W / 2, base: H - pad, scale: scale, rMax: rMax, aMin: aMin, aMax: aMax,
           px: function(e) { return W / 2 + e * scale; }, py: function(n) { return H - pad - n * scale; } };
}

function drawPlanGrid(g) {
  var dpr = window.devicePixelRatio || 1;
  pctx.save();
  pctx.fillStyle = "#0f1419";
  pctx.fillRect(0, 0, g.W, g.H);
  // FOV wedge
  pctx.beginPath();
  pctx.moveTo(g.cx, g.base);
  for (var k = 0; k <= 40; k++) {
    var az = g.aMin + (g.aMax - g.aMin) * k / 40;
    pctx.lineTo(g.px(g.rMax * Math.sin(az)), g.py(g.rMax * Math.cos(az)));
  }
  pctx.closePath();
  pctx.fillStyle = "rgba(224, 106, 180, 0.08)";
  pctx.fill();
  pctx.strokeStyle = "rgba(224, 106, 180, 0.45)";
  pctx.lineWidth = dpr;
  pctx.stroke();
  // range rings
  pctx.font = "500 " + Math.round(11 * dpr) + "px " + DIN;
  var step = niceStep(g.rMax, 4);
  pctx.strokeStyle = "rgba(155, 176, 192, 0.28)";
  pctx.fillStyle = "#9bb0c0";
  for (var rv = step; rv <= g.rMax + 1e-6; rv += step) {
    pctx.beginPath();
    for (var j = 0; j <= 40; j++) {
      var az2 = g.aMin + (g.aMax - g.aMin) * j / 40;
      var x = g.px(rv * Math.sin(az2)), y = g.py(rv * Math.cos(az2));
      if (j === 0) pctx.moveTo(x, y); else pctx.lineTo(x, y);
    }
    pctx.stroke();
    pctx.fillText(Math.round(rv) + " m", g.px(rv * Math.sin(g.aMax)) + 4 * dpr, g.py(rv * Math.cos(g.aMax)));
  }
  // bearing lines
  var aStep = niceStep((g.aMax - g.aMin) * 180 / Math.PI, 4);
  var d0 = Math.ceil(g.aMin * 180 / Math.PI / aStep) * aStep;
  for (var d = d0; d <= g.aMax * 180 / Math.PI + 1e-6; d += aStep) {
    var rad = d * Math.PI / 180;
    pctx.beginPath();
    pctx.moveTo(g.cx, g.base);
    pctx.lineTo(g.px(g.rMax * Math.sin(rad)), g.py(g.rMax * Math.cos(rad)));
    pctx.stroke();
    pctx.fillText(Math.round(d) + "°", g.px(g.rMax * 1.0 * Math.sin(rad)) - 8 * dpr, g.py(g.rMax * Math.cos(rad)) - 6 * dpr);
  }
  // sensor marker (diamond)
  pctx.fillStyle = "#e06ab4";
  pctx.beginPath();
  pctx.moveTo(g.cx, g.base - 8 * dpr); pctx.lineTo(g.cx + 7 * dpr, g.base);
  pctx.lineTo(g.cx, g.base + 8 * dpr); pctx.lineTo(g.cx - 7 * dpr, g.base);
  pctx.closePath(); pctx.fill();
  pctx.restore();
}

function renderPlanPanel(message) {
  var frame = message.frame;
  if (!frame || !frame.range_axis_m || !frame.azimuth_axis_rad) return;
  var dpr = window.devicePixelRatio || 1;
  var w = Math.round((planCanvas.clientWidth || 480) * dpr);
  if (planCanvas.width !== w) { planCanvas.width = w; planCanvas.height = Math.round(w * 0.9); }
  var g = planGeometry(frame);
  drawPlanGrid(g);

  var now = Date.now();
  var tracks = (message.tracks || []).filter(function(t) { return t.status !== "tentative"; });
  var seen = {};
  tracks.forEach(function(t) {
    var e = t.state_mean.data[0], n = t.state_mean.data[1];
    seen[t.track_id] = true;
    var tr = planTrails[t.track_id] || (planTrails[t.track_id] = []);
    tr.push({ e: e, n: n, t: now });
    while (tr.length && now - tr[0].t > PLAN_TRAIL_MS) tr.shift();
  });
  Object.keys(planTrails).forEach(function(id) { if (!seen[id]) delete planTrails[id]; });

  pctx.save();
  pctx.font = "600 " + Math.round(11 * dpr) + "px " + DIN;
  tracks.forEach(function(t) {
    var color = PLAN_COLORS[t.track_id % PLAN_COLORS.length];
    var tr = planTrails[t.track_id] || [];
    for (var i = 1; i < tr.length; i++) {
      pctx.strokeStyle = hexAlpha(color, 0.4 * (1 - (now - tr[i].t) / PLAN_TRAIL_MS));
      pctx.lineWidth = 2 * dpr;
      pctx.beginPath(); pctx.moveTo(g.px(tr[i - 1].e), g.py(tr[i - 1].n)); pctx.lineTo(g.px(tr[i].e), g.py(tr[i].n)); pctx.stroke();
    }
    var e = t.state_mean.data[0], n = t.state_mean.data[1];
    var ve = t.state_mean.data[3], vn = t.state_mean.data[4];
    var x = g.px(e), y = g.py(n);
    var speed = Math.hypot(ve, vn);
    if (speed > 0.15) {
      pctx.strokeStyle = hexAlpha(color, 0.85); pctx.lineWidth = 2 * dpr;
      pctx.beginPath(); pctx.moveTo(x, y); pctx.lineTo(g.px(e + ve * 0.5), g.py(n + vn * 0.5)); pctx.stroke();
    }
    if (t.status === "coasting") {
      pctx.strokeStyle = color; pctx.lineWidth = 2.5 * dpr;
      pctx.beginPath(); pctx.arc(x, y, 9 * dpr, 0, 2 * Math.PI); pctx.stroke();
    } else {
      pctx.fillStyle = hexAlpha(color, 0.18);
      pctx.beginPath(); pctx.arc(x, y, 15 * dpr, 0, 2 * Math.PI); pctx.fill();
      pctx.fillStyle = color;
      pctx.beginPath(); pctx.arc(x, y, 8 * dpr, 0, 2 * Math.PI); pctx.fill();
    }
    var range = Math.hypot(e, n), az = Math.atan2(e, n) * 180 / Math.PI;
    pctx.fillStyle = "#e8eef3";
    pctx.fillText("#" + t.track_id + "  " + Math.round(range) + " m  " + Math.round(az) + "°  " +
                  speed.toFixed(1) + " m/s", x + 14 * dpr, y - 12 * dpr);
  });
  pctx.fillStyle = tracks.length ? "#36c6a0" : "#9bb0c0";
  pctx.font = "700 " + Math.round(13 * dpr) + "px " + DIN;
  pctx.fillText(tracks.length ? tracks.length + (tracks.length === 1 ? " iz" : " iz") + " · SİMÜLASYON"
                              : "Tespit yok · SİMÜLASYON", 10 * dpr, 20 * dpr);
  pctx.restore();
  planEmptyEl.hidden = true;
  var lbl = message.source_labels || {};
  simStripMetaEl.textContent = " · t = " + (message.t_s != null ? message.t_s.toFixed(2) : "–") + " s" +
    (lbl.mode ? " · " + lbl.mode : "");
  var rangeUnknown = typeof lbl.range_estimate === "string" && lbl.range_estimate.indexOf("range unknown") === 0;
  $("plan-caption").textContent = rangeUnknown
    ? "Menzil bilinmiyor: nesnenin sınıfı güvenilir değil, menzil uydurulmadı. Alarm görüntüdeki koruma bölgesinden gelir."
    : "Radar altta ortada. Halkalar menzil (m), çizgiler açı (°). Menzil, sınıfın varsayılan boyutundan tahmin edilir [A].";
}

// --------------------------------------------------------------- alarms ---

// Image-plane fallback alerts are issued by src/airews/video/risk.py as "AL-video-...".
function isImagePlane(alertId) {
  return alertId.startsWith("AL-video-");
}

function sourceOf(alertId) {
  return isImagePlane(alertId) ? "görüntü düzlemi (yedek)" : "radar zinciri";
}

// Per tier: does the forecast of the most dangerous radar track enter the zone
// within that tier's horizon? Fills the tier scale and returns a reason sentence.
function explainRisk(top) {
  var risk = latestStages.risk || [];
  var focus = null;
  if (top && !isImagePlane(top.alert.alert_id)) {
    focus = risk.find(function(r) { return r.track_id === top.alert.track_ids[0]; }) || null;
  }
  if (!focus && risk.length) {
    focus = risk.reduce(function(best, r) {
      var s = r.p_event.reduce(function(a, b) { return a + b; }, 0);
      var bs = best ? best.p_event.reduce(function(a, b) { return a + b; }, 0) : -1;
      return s > bs ? r : best;
    }, null);
  }
  document.querySelectorAll(".tier-scale li").forEach(function(li) {
    var em = li.querySelector(".tier-p");
    var h = parseFloat(li.dataset.horizon);
    li.classList.remove("is-hit");
    if (!focus) { em.textContent = "–"; return; }
    var i = focus.horizons_s.findIndex(function(x) { return Math.abs(x - h) < 1e-6; });
    if (i < 0) { em.textContent = "–"; return; }
    var hit = focus.p_event[i] > 0.5;
    li.classList.toggle("is-hit", hit);
    em.textContent = hit ? "Tahmin: giriyor" : "Tahmin: girmiyor";
  });

  if (top && isImagePlane(top.alert.alert_id)) {
    var tte = top.time_to_event_s != null ? " yaklaşık " + top.time_to_event_s.toFixed(0) + " s içinde" : "";
    return "Nesne #" + top.alert.track_ids[0] + " ekrandaki hızını korursa" + tte +
      " bölgeye giriyor. Radar zincirinde alarm olmadığı için görüntü düzlemi yedeği gösteriliyor.";
  }
  if (top && focus) {
    var hz = focus.horizons_s.find(function(x, k) { return focus.p_event[k] > 0.5; });
    return "Radar izi #" + focus.track_id + " için tahmin edilen yol " +
      (hz != null ? Math.round(hz) + " s içinde " : "") + "koruma bölgesine giriyor.";
  }
  if (zonePoints.length < 3) return "Alarm için önce bir koruma bölgesi çizin.";
  if (!lastMessage) return "Akış başlayınca izlenen nesnelerin tahmini yolu burada değerlendirilir.";
  if (!risk.length) return "Radar henüz bir iz oluşturmadı; alarm için radar izi gerekir.";
  return "Radar izlerinin tahmini yolu 60 s içinde koruma bölgesine girmiyor.";
}

function renderAlerts(alerts) {
  var active = (alerts || []).filter(function(av) { return av.alert.t_clear_s == null; });
  var top = null;
  active.forEach(function(av) {
    if (!top || LEVEL_RANK[av.alert.level] > LEVEL_RANK[top.alert.level]) top = av;
  });
  var tier = top ? top.alert.level : "none";

  if (tier !== lastTier) {
    alertPanelEl.classList.remove("just-changed");
    void alertPanelEl.offsetWidth; // restart the one-shot highlight
    if (tier !== "none") alertPanelEl.classList.add("just-changed");
    lastTier = tier;
  }
  alertPanelEl.dataset.tier = tier;

  alarmWordEl.textContent = top ? (LEVEL_TR[tier] || tier) : "Alarm yok";
  alarmDetailEl.textContent = explainRisk(top);

  alertListEl.innerHTML = "";
  // the readout already tells the single-alert story; list only when there is more
  if ((alerts || []).length < 2) return;
  alerts.forEach(function(av) {
    var lvl = av.alert.level;
    var row = document.createElement("div");
    row.className = "alert-row tier-" + lvl;
    var strong = document.createElement("strong");
    strong.textContent = LEVEL_TR[lvl] || lvl;
    row.appendChild(strong);
    var parts = ["iz " + av.alert.track_ids.join(", "), sourceOf(av.alert.alert_id)];
    if (av.alert.t_clear_s != null) parts.push("kalktı");
    row.appendChild(document.createTextNode(parts.join(", ")));
    alertListEl.appendChild(row);
  });
}

function renderSourceLabels(labels) {
  sourceLabelsEl.innerHTML = "";
  if (!labels) return;
  var clf = latestStages.classifier;
  if (clf) {
    var reasonTr = {
      "torch not installed":
        "torch kurulu değil. Kurmak için: uv sync --extra video-classifier, sonra demoyu yeniden başlatın",
      "weights missing": "models/visual_classifier.pth bulunamadı",
      "disabled": "sınıflandırıcı kapalı",
    };
    var reason = clf.reason || "";
    var reasonText = reasonTr[reason] ||
      (reason.indexOf("weights unreadable") === 0 ? "model dosyası okunamadı (" + reason + ")" : reason);
    classifierLineEl.textContent = clf.available
      ? "Sınıflandırıcı: eğitilmiş MobileNetV2 yüklü (uçak, helikopter, drone, kuş; bulutlar elenir)."
      : "Sınıflandırıcı yüklenemedi, nesneler sınıfsız gösteriliyor: " + reasonText + ".";
    classifierLineEl.classList.toggle("is-missing", !clf.available);
  }
  for (var k in labels) {
    if (k === "radar_sim_assumptions") {
      assumptionsEl.textContent = labels[k];
      continue;
    }
    var dt = document.createElement("dt");
    dt.textContent = SOURCE_LABEL_TR[k] || k;
    var dd = document.createElement("dd");
    dd.textContent = labels[k];
    sourceLabelsEl.appendChild(dt);
    sourceLabelsEl.appendChild(dd);
  }
}

function renderMessage(message, stages) {
  lastMessage = message;
  latestStages = stages || { video: {}, radar: {} };
  videoStageStatusEl.textContent = latestStages.video.status || "";
  radarStageStatusEl.textContent = latestStages.radar.status || "";
  updateMetrics(message);
  renderVideoPanel(message);
  renderRadarPanel(message);
  renderPlanPanel(message);
  updateFilmstrips(message);
  renderAlerts(message.alerts);
  renderSourceLabels(message.source_labels);
}

// ------------------------------------------------- preview + zone drawing ---

btnPreview.addEventListener("click", function() {
  var path = videoPathInput.value.trim();
  if (!path) {
    setStatus("Önce bir video seçin.", "error");
    btnPickVideo.focus();
    return;
  }
  setStatus("Önizleme yükleniyor…", "idle");
  fetch("/api/video/preview?path=" + encodeURIComponent(path))
    .then(function(res) { return res.json(); })
    .then(function(data) {
      if (data.error) {
        setStatus("Video açılamadı: " + data.error, "error");
        markStep(1, false);
        return;
      }
      var img = new Image();
      img.onload = function() {
        videoCanvas.width = data.resolution_wh[0];
        videoCanvas.height = data.resolution_wh[1];
        videoOverlay.width = data.resolution_wh[0];
        videoOverlay.height = data.resolution_wh[1];
        vctx.drawImage(img, 0, 0);
        videoEmptyEl.hidden = true;
        drawZone(octx);
        zoneControls.disabled = false;
        btnStart.disabled = false;
        markStep(1, true);
        setStatus(
          "Önizleme hazır: " + data.resolution_wh[0] + "×" + data.resolution_wh[1] +
          ", " + data.source_fps.toFixed(0) + " kare/s. Şimdi bölge çizebilir ya da akışı başlatabilirsiniz.",
          "ready"
        );
      };
      img.src = "data:image/jpeg;base64," + data.image_b64;
    })
    .catch(function(err) {
      setStatus("Önizleme isteği başarısız: " + err, "error");
    });
});

videoPathInput.addEventListener("keydown", function(ev) {
  if (ev.key === "Enter") btnPreview.click();
});

// ------------------------------------------------------------ video picker ---
// Browsers never reveal a picked file's real path, so the picked video is
// uploaded to the local server (data/uploads/, gitignored) and its server
// path then drives preview + stream exactly like a typed path.

function useServerVideo(path, name) {
  videoPathInput.value = path;
  videoChosenEl.textContent = "Seçilen video: " + name;
  btnPreview.click();
}

function loadVideoLibrary(selectPath) {
  fetch("/api/videos")
    .then(function(res) { return res.json(); })
    .then(function(data) {
      var groups = { clips: "Hazır klipler (data/video)", uploads: "Yüklenenler (data/uploads)" };
      videoLibrarySelect.innerHTML = '<option value="">Hazır klipler…</option>';
      Object.keys(groups).forEach(function(g) {
        var items = (data.videos || []).filter(function(v) { return v.group === g; });
        if (!items.length) return;
        var og = document.createElement("optgroup");
        og.label = groups[g];
        items.forEach(function(v) {
          var opt = document.createElement("option");
          opt.value = v.path;
          opt.textContent = v.name + " (" + v.size_mb + " MB)";
          og.appendChild(opt);
        });
        videoLibrarySelect.appendChild(og);
      });
      if (selectPath) videoLibrarySelect.value = selectPath;
    })
    .catch(function() { /* list is a convenience; picker still works */ });
}

btnPickVideo.addEventListener("click", function() {
  videoFileInput.value = "";
  videoFileInput.click();
});

videoFileInput.addEventListener("change", function() {
  var file = videoFileInput.files && videoFileInput.files[0];
  if (!file) return;
  var form = new FormData();
  form.append("file", file, file.name);
  var xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/video/upload");
  uploadProgressEl.hidden = false;
  uploadBarEl.value = 0;
  uploadLabelEl.textContent = "0%";
  btnPickVideo.disabled = true;
  setStatus("Video yükleniyor: " + file.name, "idle");
  xhr.upload.onprogress = function(ev) {
    if (!ev.lengthComputable) return;
    var pct = Math.round((ev.loaded / ev.total) * 100);
    uploadBarEl.value = pct;
    uploadLabelEl.textContent = pct + "%";
  };
  xhr.onload = function() {
    btnPickVideo.disabled = false;
    uploadProgressEl.hidden = true;
    var data = {};
    try { data = JSON.parse(xhr.responseText); } catch (e) { /* handled below */ }
    if (xhr.status !== 200 || !data.path) {
      var err = data.error || ("HTTP " + xhr.status);
      if (err.indexOf("unsupported file type") === 0) err = "desteklenmeyen dosya türü (mp4, avi, mov, mkv, webm)";
      else if (err.indexOf("not a readable video") === 0) err = "dosya video olarak açılamadı";
      setStatus("Video yüklenemedi: " + err, "error");
      markStep(1, false);
      return;
    }
    loadVideoLibrary(data.path);
    useServerVideo(data.path, data.name);
  };
  xhr.onerror = function() {
    btnPickVideo.disabled = false;
    uploadProgressEl.hidden = true;
    setStatus("Video yüklenemedi: sunucuya ulaşılamadı.", "error");
  };
  xhr.send(form);
});

videoLibrarySelect.addEventListener("change", function() {
  var path = videoLibrarySelect.value;
  if (!path) return;
  var name = videoLibrarySelect.options[videoLibrarySelect.selectedIndex].textContent;
  useServerVideo(path, name);
});

loadVideoLibrary();

function updateZoneStatus() {
  zoneStatus.textContent = zonePoints.length + " nokta" + (zoneClosed ? ", kapalı" : "");
  markStep(2, zoneClosed);
  if (!lastMessage) renderAlerts([]);
}

videoOverlay.addEventListener("click", function(ev) {
  if (zoneClosed || zoneControls.disabled) return;
  var rect = videoOverlay.getBoundingClientRect();
  var x = ((ev.clientX - rect.left) * videoOverlay.width) / rect.width;
  var y = ((ev.clientY - rect.top) * videoOverlay.height) / rect.height;
  zonePoints.push([x, y]);
  updateZoneStatus();
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
  drawZone(octx);
});

videoOverlay.addEventListener("dblclick", function(ev) {
  ev.preventDefault();
  if (zonePoints.length >= 3) zoneClosed = true;
  updateZoneStatus();
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
  drawZone(octx);
});

btnClearZone.addEventListener("click", function() {
  zonePoints = [];
  zoneClosed = false;
  updateZoneStatus();
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
});

showCandidatesInput.addEventListener("change", function() {
  if (lastMessage && !activeVideoStage) redrawOverlay(lastMessage.video_detections);
});

recordEnable.addEventListener("change", function() {
  recordPathInput.disabled = !recordEnable.checked;
});

document.querySelectorAll(".stage-switcher button").forEach(function(btn) {
  btn.addEventListener("click", function() {
    var chain = btn.parentElement.dataset.chain;
    var stage = btn.dataset.stage || null;
    btn.parentElement.querySelectorAll("button").forEach(function(b) {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    });
    if (chain === "video") activeVideoStage = stage;
    else activeRadarStage = stage;
    setStageDesc(chain, stage);
    if (lastMessage) {
      if (chain === "video") renderVideoPanel(lastMessage);
      else renderRadarPanel(lastMessage);
    }
  });
});

setStageDesc("video", null);
setStageDesc("radar", null);
renderAlerts([]);
document.body.dataset.state = "idle";

// ------------------------------------------------------------ start/stop ---

btnStart.addEventListener("click", function() {
  if (zonePoints.length > 0 && zonePoints.length < 3) {
    setStatus("Koruma bölgesi için en az 3 nokta gerekir (ya da bölgeyi temizleyin).", "error");
    return;
  }
  resetMetrics();
  lastMessage = null;
  planTrails = {};
  ws = new WebSocket("ws://" + location.host + "/ws/video");
  ws.onopen = function() {
    ws.send(
      JSON.stringify({
        type: "start",
        video_path: videoPathInput.value.trim(),
        zone_polygon_xy: zonePoints,
        max_fps: parseFloat(maxFpsInput.value) || 15,
        seed: parseInt(seedInput.value, 10) || 0,
        record_mp4_path: recordEnable.checked ? recordPathInput.value.trim() || null : null,
        realtime: realtimeEnable.checked,
      })
    );
    setStatus("Başlatılıyor…", "ready");
  };
  ws.onmessage = function(ev) {
    var data;
    try {
      data = JSON.parse(ev.data);
    } catch (e) {
      console.error("JSON parse error:", e);
      return;
    }
    if (data.type === "started") {
      setStatus("Akış başladı. İlk kare işlenirken birkaç saniye bekleyin.", "live");
      markStep(3, true);
      btnStart.disabled = true;
      btnStop.disabled = false;
    } else if (data.type === "frame") {
      try {
        renderMessage(data.message, data.stages);
        setStatus("Akış sürüyor.", "live");
      } catch (e) {
        console.error("renderMessage error:", e);
        setStatus("Kare gösterilemedi: " + e.message, "error");
      }
    } else if (data.type === "error") {
      setStatus("Sunucu hatası: " + data.message, "error");
      console.error("server error:", data.message);
    } else if (data.type === "ended") {
      if (document.body.dataset.state !== "error") setStatus("Akış bitti.", "ready");
      markStep(3, false);
      btnStart.disabled = false;
      btnStop.disabled = true;
    }
  };
  ws.onerror = function() { setStatus("Sunucuya bağlanılamadı. Sunucunun çalıştığını kontrol edin.", "error"); };
  ws.onclose = function() {
    btnStart.disabled = false;
    btnStop.disabled = true;
  };
});

btnStop.addEventListener("click", function() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "stop" }));
    ws.close();
  }
  markStep(3, false);
  setStatus("Akış durduruldu.", "ready");
});

// test hook: lets a local harness render a recorded frame without a server
window.__airewsRender = renderMessage;
