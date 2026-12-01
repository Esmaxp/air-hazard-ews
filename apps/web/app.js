// Plain vanilla JS + Canvas frontend for the fused video+radar demo
// (T-5-01/T-5-05, ADR-005). No framework, no CDN - this file only displays
// contract objects (StreamMessage / VideoDetection / AlertView / ...)
// received over the WebSocket; it never computes a pipeline result itself.

const videoPathInput = document.getElementById("video-path");
const btnPreview = document.getElementById("btn-preview");
const zoneControls = document.getElementById("zone-controls");
const btnClearZone = document.getElementById("btn-clear-zone");
const zoneStatus = document.getElementById("zone-status");
const maxFpsInput = document.getElementById("max-fps");
const seedInput = document.getElementById("seed");
const recordEnable = document.getElementById("record-enable");
const recordPathInput = document.getElementById("record-path");
const realtimeEnable = document.getElementById("realtime-enable");
const btnStart = document.getElementById("btn-start");
const btnStop = document.getElementById("btn-stop");
const statusEl = document.getElementById("status");
const sourceLabelsEl = document.getElementById("source-labels");
const assumptionsEl = document.getElementById("assumptions-text");
const alertListEl = document.getElementById("alert-list");
const videoStageStatusEl = document.getElementById("video-stage-status");
const radarStageStatusEl = document.getElementById("radar-stage-status");

const videoCanvas = document.getElementById("video-canvas");
const videoOverlay = document.getElementById("video-overlay");
const radarCanvas = document.getElementById("radar-canvas");
const vctx = videoCanvas.getContext("2d");
const octx = videoOverlay.getContext("2d");
const rctx = radarCanvas.getContext("2d");

let zonePoints = [];
let zoneClosed = false;
let ws = null;
let trail = [];
const TRAIL_MAX = 60;

let latestStages = { video: {}, radar: {} };
let activeVideoStage = null;
let activeRadarStage = null;

function setStatus(text) {
  statusEl.textContent = text;
}

function drawZone(ctx) {
  if (zonePoints.length < 2) return;
  ctx.strokeStyle = "#ffd166";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(zonePoints[0][0], zonePoints[0][1]);
  for (const [x, y] of zonePoints.slice(1)) ctx.lineTo(x, y);
  if (zoneClosed) ctx.closePath();
  ctx.stroke();
  for (const [x, y] of zonePoints) {
    ctx.fillStyle = "#ffd166";
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function redrawOverlay(detections, alerts) {
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
  drawZone(octx);
  if (detections) {
    for (const det of detections) {
      const [x, y, w, h] = det.bbox_xywh_px;
      octx.strokeStyle = "#00ff66";
      octx.lineWidth = 2;
      octx.strokeRect(x, y, w, h);
      const [cx, cy] = det.centroid_xy_px;
      octx.fillStyle = "#00ff66";
      octx.beginPath();
      octx.arc(cx, cy, 3, 0, 2 * Math.PI);
      octx.fill();
      trail.push([cx, cy]);
      if (trail.length > TRAIL_MAX) trail.shift();
      if (det.visual_class) {
        octx.fillStyle = "#00ff66";
        octx.font = "12px sans-serif";
        octx.fillText(
          det.visual_class + " (" + (det.visual_class_confidence || 0).toFixed(2) + ")",
          x,
          Math.max(0, y - 4)
        );
      }
    }
  }
  if (trail.length > 1) {
    octx.strokeStyle = "rgba(0, 255, 102, 0.5)";
    octx.lineWidth = 1;
    octx.beginPath();
    octx.moveTo(trail[0][0], trail[0][1]);
    for (const [x, y] of trail.slice(1)) octx.lineTo(x, y);
    octx.stroke();
  }
  if (alerts && alerts.length) {
    octx.fillStyle = "#ff3b3b";
    octx.font = "16px sans-serif";
    octx.fillText("ALERT: " + alerts[0].alert.level.toUpperCase(), 10, 20);
  }
}

function imageSrcFromTagged(tagged) {
  if (!tagged) return null;
  var fmt = tagged.format === "png" ? "png" : "jpeg";
  return "data:image/" + fmt + ";base64," + tagged.data_b64;
}

function nearestIndex(values, target) {
  var bestIdx = 0;
  var bestDist = Infinity;
  for (var i = 0; i < values.length; i++) {
    var d = Math.abs(values[i] - target);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function drawRadarOverlay(frame, plots, tracks) {
  if (!frame) return;
  var shape = frame.image.shape;
  var nRange = shape[0];
  var nAzimuth = shape[1];
  var rangeAxis = frame.range_axis_m.data;
  var azimuthAxis = frame.azimuth_axis_rad.data;
  var sx = radarCanvas.width / nAzimuth;
  var sy = radarCanvas.height / nRange;
  rctx.fillStyle = "#ff3b3b";
  for (var pi = 0; pi < (plots || []).length; pi++) {
    var plot = plots[pi];
    var azIdx = nearestIndex(azimuthAxis, plot.azimuth_rad);
    var rIdx = nearestIndex(rangeAxis, plot.range_m);
    rctx.beginPath();
    rctx.arc((azIdx + 0.5) * sx, (rIdx + 0.5) * sy, 3, 0, 2 * Math.PI);
    rctx.fill();
  }
  rctx.fillStyle = "#3bffea";
  for (var ti = 0; ti < (tracks || []).length; ti++) {
    var track = tracks[ti];
    var east = track.state_mean.data[0];
    var north = track.state_mean.data[1];
    var rangeM = Math.hypot(east, north);
    var azimuthRad = Math.atan2(east, north);
    var azIdx2 = nearestIndex(azimuthAxis, azimuthRad);
    var rIdx2 = nearestIndex(rangeAxis, rangeM);
    rctx.beginPath();
    rctx.arc((azIdx2 + 0.5) * sx, (rIdx2 + 0.5) * sy, 4, 0, 2 * Math.PI);
    rctx.fill();
  }
}

function renderVideoPanel(message) {
  var stageKey = activeVideoStage;
  var stageTagged = stageKey ? latestStages.video[stageKey] : null;
  var src = stageKey ? imageSrcFromTagged(stageTagged) : imageSrcFromTagged(message.video_frame ? message.video_frame.image : null);
  if (!src) {
    octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
    return;
  }
  var img = new Image();
  img.onload = function() {
    videoCanvas.width = img.width;
    videoCanvas.height = img.height;
    videoOverlay.width = img.width;
    videoOverlay.height = img.height;
    vctx.drawImage(img, 0, 0);
    if (!stageKey) {
      redrawOverlay(message.video_detections, message.alerts);
    } else {
      octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
    }
  };
  img.src = src;
}

function renderRadarPanel(message) {
  var stageKey = activeRadarStage;
  var stageTagged = stageKey ? latestStages.radar[stageKey] : null;
  var src = stageKey ? imageSrcFromTagged(stageTagged) : imageSrcFromTagged(message.frame ? message.frame.image : null);
  if (!src) return;
  var img = new Image();
  img.onload = function() {
    radarCanvas.width = img.width * 4;
    radarCanvas.height = img.height * 4;
    rctx.imageSmoothingEnabled = false;
    rctx.drawImage(img, 0, 0, radarCanvas.width, radarCanvas.height);
    if (!stageKey) {
      drawRadarOverlay(message.frame, message.plots, message.tracks);
    }
  };
  img.src = src;
}

function sourceOf(alertId) {
  if (alertId.startsWith("AL-H1") || alertId.startsWith("radar-chain")) return "radar chain (primary)";
  if (alertId.startsWith("image-plane-fallback")) return "image-plane fallback";
  return "radar chain";
}

function renderAlerts(alerts) {
  alertListEl.innerHTML = "";
  if (!alerts || !alerts.length) {
    var div = document.createElement("div");
    div.className = "alert-row tier-none";
    div.textContent = "no active alert";
    alertListEl.appendChild(div);
    return;
  }
  for (var i = 0; i < alerts.length; i++) {
    var av = alerts[i];
    var div = document.createElement("div");
    div.className = "alert-row tier-" + av.alert.level;
    var tte = av.time_to_event_s != null ? ", time to event: " + av.time_to_event_s.toFixed(1) + " s" : "";
    div.textContent = av.alert.level.toUpperCase() + " - source: " + sourceOf(av.alert.alert_id) + tte;
    alertListEl.appendChild(div);
  }
}

function renderSourceLabels(labels) {
  sourceLabelsEl.innerHTML = "";
  if (!labels) return;
  for (var k in labels) {
    if (k === "radar_sim_assumptions") {
      assumptionsEl.textContent = labels[k];
      continue;
    }
    var p = document.createElement("p");
    p.textContent = k + ": " + labels[k];
    sourceLabelsEl.appendChild(p);
  }
}

function renderMessage(message, stages) {
  latestStages = stages || { video: {}, radar: {} };
  videoStageStatusEl.textContent = latestStages.video.status || "";
  radarStageStatusEl.textContent = latestStages.radar.status || "";
  renderVideoPanel(message);
  renderRadarPanel(message);
  renderAlerts(message.alerts);
  renderSourceLabels(message.source_labels);
}

// ---- preview + zone drawing ----

btnPreview.addEventListener("click", function() {
  var path = videoPathInput.value.trim();
  if (!path) return;
  setStatus("loading preview...");
  fetch("/api/video/preview?path=" + encodeURIComponent(path))
    .then(function(res) { return res.json(); })
    .then(function(data) {
      if (data.error) {
        setStatus("error: " + data.error);
        return;
      }
      var img = new Image();
      img.onload = function() {
        videoCanvas.width = data.resolution_wh[0];
        videoCanvas.height = data.resolution_wh[1];
        videoOverlay.width = data.resolution_wh[0];
        videoOverlay.height = data.resolution_wh[1];
        vctx.drawImage(img, 0, 0);
        zoneControls.disabled = false;
        btnStart.disabled = false;
        setStatus(
          "preview loaded (" + data.resolution_wh[0] + "x" + data.resolution_wh[1] +
          " @ " + data.source_fps.toFixed(1) + " fps)"
        );
      };
      img.src = "data:image/jpeg;base64," + data.image_b64;
    })
    .catch(function(err) {
      setStatus("preview request failed: " + err);
    });
});

videoOverlay.addEventListener("click", function(ev) {
  if (zoneClosed) return;
  var rect = videoOverlay.getBoundingClientRect();
  var x = ((ev.clientX - rect.left) * videoOverlay.width) / rect.width;
  var y = ((ev.clientY - rect.top) * videoOverlay.height) / rect.height;
  zonePoints.push([x, y]);
  zoneStatus.textContent = zonePoints.length + " points";
  drawZone(octx);
});

videoOverlay.addEventListener("dblclick", function(ev) {
  ev.preventDefault();
  if (zonePoints.length >= 3) zoneClosed = true;
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
  drawZone(octx);
});

btnClearZone.addEventListener("click", function() {
  zonePoints = [];
  zoneClosed = false;
  zoneStatus.textContent = "0 points";
  octx.clearRect(0, 0, videoOverlay.width, videoOverlay.height);
});

recordEnable.addEventListener("change", function() {
  recordPathInput.disabled = !recordEnable.checked;
});

document.querySelectorAll(".stage-switcher button").forEach(function(btn) {
  btn.addEventListener("click", function() {
    var chain = btn.parentElement.dataset.chain;
    var stage = btn.dataset.stage;
    var buttons = btn.parentElement.querySelectorAll("button");
    if (chain === "video") {
      if (activeVideoStage === stage) {
        activeVideoStage = null;
        btn.classList.remove("active");
      } else {
        activeVideoStage = stage;
        buttons.forEach(function(b) { b.classList.remove("active"); });
        btn.classList.add("active");
      }
    } else {
      if (activeRadarStage === stage) {
        activeRadarStage = null;
        btn.classList.remove("active");
      } else {
        activeRadarStage = stage;
        buttons.forEach(function(b) { b.classList.remove("active"); });
        btn.classList.add("active");
      }
    }
  });
});

// ---- start / stop ----

btnStart.addEventListener("click", function() {
  if (zonePoints.length > 0 && zonePoints.length < 3) {
    setStatus("a zone needs at least 3 points, or none");
    return;
  }
  trail = [];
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
    setStatus("starting...");
  };
  ws.onmessage = function(ev) {
    var data = JSON.parse(ev.data);
    if (data.type === "started") {
      setStatus(
        "streaming (display " + data.display_resolution_wh[0] + "x" +
        data.display_resolution_wh[1] + " @ up to " + maxFpsInput.value + " fps)"
      );
      btnStart.disabled = true;
      btnStop.disabled = false;
    } else if (data.type === "frame") {
      renderMessage(data.message, data.stages);
    } else if (data.type === "error") {
      setStatus("error: " + data.message);
    } else if (data.type === "ended") {
      setStatus("stream ended");
      btnStart.disabled = false;
      btnStop.disabled = true;
    }
  };
  ws.onerror = function() { setStatus("websocket error"); };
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
});
