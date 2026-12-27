// =========================================================================
// عدّل سطر key ده بس بمفتاح Supabase الـ Publishable / Anon Key
// =========================================================================
const DEFAULTS = {
  url: "https://bohmywmdkmsuveaolpbv.supabase.co",
  key: "sb_publishable_2oAfi4bGtRyerMGpxbJ47w_oXQ1Dg2C",
  device: "16606cfab2c7f493",
};

const $ = (id) => document.getElementById(id);

const state = {
  createClient: null,
  model: null,
  landmarker: null,
  stream: null,
  running: false,
  busy: false,
  lastTs: 0,
  base: null,
  calReadyAt: 0,
  lastCalSampleAt: 0,
  calSamples: [],
  bgImage: null,
  sb: null,
  channel: null,
  connected: false,
  deviceId: "",
  events: [],
  eventIds: new Set(),
  pending: [],
  synced: 0,
  prevObs: null,
  latestStable: null,
  lastSent: null,
};

// Web Worker keeps Edge AI ticking even when switching tabs or minimizing
const workerCode = `
  let timer = null;
  onmessage = (e) => {
    if (e.data === 'start') {
      clearInterval(timer);
      timer = setInterval(() => postMessage(0), 120);
    } else if (e.data === 'stop') {
      clearInterval(timer);
      timer = null;
    }
  };
`;
const ticker = new Worker(URL.createObjectURL(new Blob([workerCode], { type: "application/javascript" })));
ticker.onmessage = () => runTick();

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function log(msg) {
  const el = $("log");
  if (!el) return;
  const ts = new Date().toLocaleTimeString();
  el.textContent = `[${ts}] ${msg}\n` + el.textContent.slice(0, 2200);
}

function fmtMs(ms) {
  const s = Math.max(0, Math.floor((ms || 0) / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function withTimeout(promise, ms, label) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(`${label} timed out (${ms / 1000}s)`)), ms)),
  ]);
}

async function importWithFallback(urls, label, timeoutMs = 60000) {
  let lastErr;
  for (const url of urls) {
    try {
      return await withTimeout(import(url), timeoutMs, `${label} (${new URL(url).host})`);
    } catch (err) {
      lastErr = err;
      log(`Fallback: ${err.message}`);
    }
  }
  throw lastErr;
}

// --- Dark / Light Mode ---
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("pn_theme", theme);
  $("themeToggleBtn").textContent = theme === "dark" ? "☀️" : "🌙";
}
applyTheme(localStorage.getItem("pn_theme") || "dark");
$("themeToggleBtn").onclick = () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  applyTheme(next);
};

// --- View Switcher (Workspace <-> Analytics Dashboard) ---
function switchView(name) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach((el) => el.classList.remove("active"));
  const target = $(`view-${name}`);
  if (target) target.classList.add("active");
  const btn = document.querySelector(`.nav-tab[data-view="${name}"]`);
  if (btn) btn.classList.add("active");
  if (name === "test") resetTestView();
  if (name === "dashboard") renderDashboard();
}
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.view);
});
$("toggleSettingsDrawerBtn").onclick = () => $("settingsDrawer").classList.toggle("open");
$("closeDrawerBtn").onclick = () => $("settingsDrawer").classList.remove("open");

// --- Pose & RBF SVM ---
function inv3(m) {
  const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const A = e*i - f*h, B = -(d*i - f*g), C = d*h - e*g;
  const det = a*A + b*B + c*C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-10) return null;
  const inv = 1 / det;
  return [
    A*inv, -(b*i - c*h)*inv, (b*f - c*e)*inv,
    B*inv, (a*i - c*g)*inv, -(a*f - c*d)*inv,
    C*inv, -(a*h - b*g)*inv, (a*e - b*d)*inv,
  ];
}

function det3(m) {
  return m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6]);
}

function poseFromMatrix(matObj) {
  if (!matObj || !matObj.data || matObj.data.length !== 16) return null;
  const d = matObj.data;
  let r;
  if (Math.abs(d[12]) < 1e-4 && Math.abs(d[13]) < 1e-4 && Math.abs(d[14]) < 1e-4 && Math.abs(d[15] - 1) < 1e-4) {
    r = [d[0], d[1], d[2], d[4], d[5], d[6], d[8], d[9], d[10]];
  } else if (Math.abs(d[3]) < 1e-4 && Math.abs(d[7]) < 1e-4 && Math.abs(d[11]) < 1e-4 && Math.abs(d[15] - 1) < 1e-4) {
    r = [d[0], d[4], d[8], d[1], d[5], d[9], d[2], d[6], d[10]];
  } else {
    return null;
  }
  if (det3(r) <= 0) return null;
  const frob = Math.sqrt(r.reduce((acc, v) => acc + v * v, 0) / 3);
  if (frob < 1e-8) return null;
  let Q = r.map((v) => v / frob);
  for (let iter = 0; iter < 5; iter++) {
    const Qi = inv3(Q);
    if (!Qi) return null;
    Q = [
      0.5*(Q[0]+Qi[0]), 0.5*(Q[1]+Qi[3]), 0.5*(Q[2]+Qi[6]),
      0.5*(Q[3]+Qi[1]), 0.5*(Q[4]+Qi[4]), 0.5*(Q[5]+Qi[7]),
      0.5*(Q[6]+Qi[2]), 0.5*(Q[7]+Qi[5]), 0.5*(Q[8]+Qi[8]),
    ];
  }
  const cosY = Math.hypot(Q[0], Q[3]);
  if (cosY < 1e-3) return null;
  const rawPitch = Math.atan2(Q[7], Q[8]) * (180 / Math.PI);
  const rawYaw = Math.atan2(-Q[6], cosY) * (180 / Math.PI);
  return { yaw: state.model.yaw_sign * rawYaw, pitch: state.model.pitch_sign * rawPitch };
}

function predictSvm(dYaw, dPitch) {
  const m = state.model;
  const x0 = Math.fround((dYaw - m.mean[0]) / m.scale[0]);
  const x1 = Math.fround((dPitch - m.mean[1]) / m.scale[1]);
  const votes = new Array(m.labels.length).fill(0);
  const sv = m.support_vectors;
  const gamma = m.gamma;
  for (const df of m.decision_functions) {
    let s = -df.rho;
    const alpha = df.alpha, svidx = df.svidx;
    for (let t = 0; t < alpha.length; t++) {
      const k = svidx[t];
      const dx = x0 - sv[k][0], dy = x1 - sv[k][1];
      s += alpha[t] * Math.exp(-gamma * (dx * dx + dy * dy));
    }
    votes[s > 0 ? df.i : df.j] += 1;
  }
  let best = 0;
  for (let i = 1; i < votes.length; i++) if (votes[i] > votes[best]) best = i;
  return best;
}

function observeState(value, nowSec) {
  const prev = state.prevObs;
  state.prevObs = [value, nowSec];
  const maxGap = document.hidden ? 3.0 : 1.0;
  const stable = prev && prev[0] === value && nowSec - prev[1] >= 0 && nowSec - prev[1] <= maxGap;
  state.latestStable = value && (stable || value === "CAMERA_UNAVAILABLE") ? [value, nowSec] : null;
}

function takeState(nowSec) {
  const maxAge = document.hidden ? 3.0 : 1.0;
  if (!state.latestStable || nowSec - state.latestStable[1] > maxAge) return null;
  const [value, captured] = state.latestStable;
  if (state.lastSent && (captured <= state.lastSent[1] || (value === state.lastSent[0] && nowSec - state.lastSent[2] < 0.5))) {
    return null;
  }
  state.lastSent = [value, captured, nowSec];
  return value;
}

function buildBackground() {
  const canvas = $("poseMap");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const img = ctx.createImageData(w, h);
  const palette = [[164, 213, 240], [250, 221, 155], [218, 181, 213]];
  for (let y = 0; y < h; y++) {
    const dp = ((h / 2) - y) / 3.2;
    for (let x = 0; x < w; x++) {
      const dy = (x - (w / 2)) / 3.75;
      const rgb = palette[predictSvm(dy, dp)];
      const idx = (y * w + x) * 4;
      img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 255;
    }
  }
  state.bgImage = img;
  drawPoseMap(null, "Ready — click Start Camera & Calibrate");
}

function drawPoseMap(pt, caption) {
  const canvas = $("poseMap");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  if (state.bgImage) ctx.putImageData(state.bgImage, 0, 0);
  ctx.strokeStyle = "rgba(15,23,42,0.45)";
  ctx.beginPath();
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.stroke();

  ctx.fillStyle = "rgba(7,11,20,0.82)";
  ctx.fillRect(0, 0, w, 32);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText(caption, 12, 21);

  if (pt) {
    const px = Math.max(8, Math.min(w - 8, w / 2 + pt[0] * 3.75));
    const py = Math.max(38, Math.min(h - 8, h / 2 - pt[1] * 3.2));
    ctx.beginPath(); ctx.arc(px, py, 9, 0, Math.PI * 2); ctx.fillStyle = "#ffffff"; ctx.fill();
    ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fillStyle = "#0f172a"; ctx.fill();
  }
}

function drawCalibrationScreen(secLeft, count) {
  const canvas = $("poseMap");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#0b1526";
  ctx.fillRect(0, 0, w, h);
  ctx.beginPath(); ctx.arc(w / 2, h / 2, 13, 0, Math.PI * 2); ctx.fillStyle = "#facc15"; ctx.fill();
  ctx.fillStyle = "#f8fafc";
  ctx.font = "15px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`Look at the yellow dot | ready in ${secLeft}s | samples ${count}/10`, w / 2, 42);
  ctx.textAlign = "left";
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// --- Local Cache + Streaming Progress Loader for face_landmarker.task ---
async function loadModelBuffer(url, onProgress) {
  const cacheName = "procrastinot-models-v1";
  try {
    if ("caches" in window) {
      const cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached) {
        log("Loaded face_landmarker.task from local cache.");
        return new Uint8Array(await cached.arrayBuffer());
      }
    }
  } catch (_) {}

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`face_landmarker.task HTTP ${resp.status}`);
  const total = Number(resp.headers.get("content-length") || 0);

  let bytes;
  if (resp.body && resp.body.getReader) {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (onProgress) onProgress(received, total);
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  try {
    if ("caches" in window) {
      const cache = await caches.open(cacheName);
      await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    }
  } catch (_) {}

  return bytes;
}

// --- Resilient Edge AI Loader (Slow-Network Friendly + Local Cache) ---
async function initModels() {
  try {
    $("edgeBadge").className = "pill";
    $("edgeBadge").textContent = "Edge AI: 1/3 SVM…";
    const resp = await fetch("./models/svm72-web.json");
    if (!resp.ok) throw new Error(`svm72-web.json HTTP ${resp.status}`);
    state.model = await resp.json();
    const [exX, exY] = state.model.example;
    if (predictSvm(exX[0], exX[1]) !== exY) throw new Error("SVM self-check failed");
    buildBackground();

    $("edgeBadge").textContent = "Edge AI: 2/3 Model 0%…";
    const modelBytes = await loadModelBuffer("./models/face_landmarker.task", (rec, tot) => {
      if (tot > 0) {
        $("edgeBadge").textContent = `Edge AI: 2/3 Model ${Math.min(100, Math.round((rec / tot) * 100))}%`;
      } else {
        $("edgeBadge").textContent = `Edge AI: 2/3 Model ${(rec / 1048576).toFixed(1)}MB`;
      }
    });

    $("edgeBadge").textContent = "Edge AI: 3/3 WASM…";
    const mpSources = [
      {
        js: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14",
        wasm: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
      },
      {
        js: "https://unpkg.com/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs",
        wasm: "https://unpkg.com/@mediapipe/tasks-vision@0.10.14/wasm",
      },
    ];

    let loaded = false;
    let lastErr;
    for (const src of mpSources) {
      try {
        const mp = await withTimeout(import(src.js), 60000, `MediaPipe JS (${new URL(src.js).host})`);
        const vision = await withTimeout(mp.FilesetResolver.forVisionTasks(src.wasm), 120000, "MediaPipe WASM");
        state.landmarker = await withTimeout(
          mp.FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetBuffer: modelBytes.slice(), delegate: "CPU" },
            runningMode: "VIDEO",
            numFaces: 2,
            outputFacialTransformationMatrixes: true,
          }),
          240000,
          "WASM engine init"
        );
        loaded = true;
        break;
      } catch (err) {
        lastErr = err;
        log(`MediaPipe retry: ${err.message}`);
      }
    }
    if (!loaded) throw lastErr;

    $("edgeBadge").textContent = "Edge AI: Ready";
    $("edgeBadge").className = "pill ok";
    log("Edge AI ready locally (svm72 + MediaPipe WASM).");
  } catch (err) {
    $("edgeBadge").textContent = "Edge AI: Failed";
    $("edgeBadge").className = "pill warn";
    log(`Edge AI error: ${err.message}`);
  }
}

// --- Camera & Inference ---
async function startCamera() {
  if (!state.landmarker) return alert("Edge AI is not ready yet — check Live Link Diagnostics log.");
  if (!state.connected) connectCloud();
  const video = $("webcam");
  state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  video.srcObject = state.stream;
  await video.play();
  state.running = true;
  startCalibration();
  $("startAiBtn").disabled = true;
  $("recalBtn").disabled = false;
  $("stopAiBtn").disabled = false;
  ticker.postMessage("start");
}

const testCanvas = $("testFace");
const testContext = testCanvas.getContext("2d");

function resetTestView() {
  testContext.clearRect(0, 0, testCanvas.width, testCanvas.height);
  $("testStatus").textContent = !state.running ? "Camera off" : state.base ? "Waiting for frame" : "Calibrating · look straight ahead";
  $("testYaw").textContent = $("testPitch").textContent = $("testLast").textContent = "—";
  $("testYaw").classList.remove("extreme");
  $("testCamera").textContent = state.running ? "Recalibrate" : "Start Camera & Calibrate";
  $("testStop").style.display = state.running ? "inline-flex" : "none";
  $("testStop").hidden = !state.running;
}

function drawTestFace(video, faces, point) {
  if (!$("view-test").classList.contains("active")) return;
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (testCanvas.width !== width || testCanvas.height !== height) {
    testCanvas.width = width;
    testCanvas.height = height;
  }
  testContext.drawImage(video, 0, 0, width, height);
  if (faces.length === 1) {
    testContext.fillStyle = "#5fffe3";
    const size = Math.max(2, width / 320);
    for (const dot of faces[0]) {
      testContext.fillRect(dot.x * width - size / 2, dot.y * height - size / 2, size, size);
    }
  }
  const valid = point && point.every(Number.isFinite);
  const extreme = Boolean(valid && Math.abs(point[0]) > 50);
  $("testStatus").textContent = !faces.length ? "NO FACE" : faces.length > 1 ? "Multiple faces" :
    !state.base ? "Calibrating · look straight ahead" : !valid ? "Pose unavailable" :
    extreme ? "|ΔYaw| > 50°" : "Tracking";
  $("testYaw").classList.toggle("extreme", extreme);
  $("testYaw").textContent = valid ? point[0].toFixed(2) + "°" : "—";
  $("testPitch").textContent = valid ? point[1].toFixed(2) + "°" : "—";
  if (valid) $("testLast").textContent = $("testYaw").textContent;
}

function startCalibration() {
  state.base = null;
  resetTestView();
  state.calSamples = [];
  state.calReadyAt = performance.now() + 2500;
  state.lastCalSampleAt = 0;
  observeState(null, performance.now() / 1000);
}

function stopCamera() {
  state.running = false;
  resetTestView();
  ticker.postMessage("stop");
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  $("startAiBtn").disabled = false;
  $("recalBtn").disabled = true;
  $("stopAiBtn").disabled = true;
  $("predTxt").textContent = "Stopped";
  sendToPico("CAMERA_UNAVAILABLE");
}

function runTick() {
  if (!state.running || state.busy) return;
  const video = $("webcam");
  if (video.readyState < 2 || video.videoWidth === 0) return;
  if (video.paused) video.play().catch(() => {});

  state.busy = true;
  try {
    const nowMs = performance.now();
    const nowSec = nowMs / 1000;
    const ts = Math.max(state.lastTs + 1, Math.round(nowMs));
    state.lastTs = ts;

    const t0 = performance.now();
    const res = state.landmarker.detectForVideo(video, ts);

    if (!state.base) {
      if (nowMs >= state.calReadyAt && nowMs - state.lastCalSampleAt >= 180 && state.calSamples.length < 10) {
        state.lastCalSampleAt = nowMs;
        const pose = res.faceLandmarks.length === 1 ? poseFromMatrix(res.facialTransformationMatrixes[0]) : null;
        state.calSamples.push(pose);
      }
      if (!document.hidden) {
        drawCalibrationScreen(Math.max(0, Math.ceil((state.calReadyAt - nowMs) / 1000)), state.calSamples.length);
        drawTestFace(video, res.faceLandmarks, null);
      }
      if (state.calSamples.length >= 10) {
        const valid = state.calSamples.filter(Boolean);
        if (valid.length >= 7) {
          state.base = [median(valid.map((p) => p.yaw)), median(valid.map((p) => p.pitch))];
          log(`Calibrated neutral pose: yaw=${state.base[0].toFixed(1)}°, pitch=${state.base[1].toFixed(1)}°`);
        } else {
          state.calSamples = [];
          state.calReadyAt = nowMs + 2000;
          log("Calibration retry — keep 1 face visible.");
        }
      }
    } else {
      let label = null, pt = null;
      if (res.faceLandmarks.length === 0) {
        label = "NO_FACE";
      } else if (res.faceLandmarks.length === 1) {
        const pose = poseFromMatrix(res.facialTransformationMatrixes[0]);
        if (pose) {
          pt = [pose.yaw - state.base[0], pose.pitch - state.base[1]];
          label = state.model.labels[predictSvm(pt[0], pt[1])];
        }
      }
      const inferMs = performance.now() - t0;
      observeState(label, nowSec);
      const token = takeState(nowSec);
      if (token) sendToPico(token);
      if (!document.hidden) {
        $("latencyTxt").textContent = `${inferMs.toFixed(1)} ms`;
        $("predTxt").textContent = label || (res.faceLandmarks.length > 1 ? "MULTIPLE_FACES" : "ABSTAIN");
        const cap = pt
          ? `LIVE ${label} | dYaw ${pt[0].toFixed(1)}° dPitch ${pt[1].toFixed(1)}° | ${inferMs.toFixed(1)}ms`
          : `LIVE ${$("predTxt").textContent}`;
        if ($("view-test").classList.contains("active")) drawTestFace(video, res.faceLandmarks, pt);
        else drawPoseMap(pt, cap);
      }
    }
  } catch (err) {
    log(`AI tick error: ${err.message}`);
  } finally {
    state.busy = false;
  }
}

// --- Supabase Realtime + Cloud DB ---
function sendToPico(line) {
  if (!state.channel || !state.connected) {
    $("sentTxt").textContent = "Not connected";
    return false;
  }
  state.channel.send({ type: "broadcast", event: "host_cmd", payload: { line } });
  $("sentTxt").textContent = `${line} (${new Date().toLocaleTimeString()})`;
  return true;
}

function updateLiveOverview(ev) {
  if (!ev) return;
  $("stSubject").textContent = ev.subject || "—";
  $("stState").textContent = ev.system_state || "—";
  $("stFocus").textContent = fmtMs(ev.focus_ms);
  $("stOther").textContent = `${fmtMs(ev.break_ms)} / ${fmtMs(ev.wasted_ms)}`;
  $("stUs").textContent = ev.ultrasonic_state || "—";
  $("stCam").textContent = ev.camera_state || "—";
}

function addEventRecord(ev, receivedAt, synced) {
  const key = `${ev.device_id || ""}|${ev.event_id || ""}`;
  if (ev.event_id && state.eventIds.has(key)) return false;
  if (ev.event_id) state.eventIds.add(key);
  ev._received_at = receivedAt;
  ev._synced = synced;
  state.events.push(ev);
  return true;
}

async function loadCloudHistory() {
  if (!state.sb || !state.deviceId) return;
  const { data, error } = await state.sb
    .from("canvas_events")
    .select("device_id, event_id, received_at, stored_at, payload")
    .eq("device_id", state.deviceId)
    .order("received_at", { ascending: false })
    .limit(250);

  if (error) {
    log(`Cloud history error: ${error.message}`);
    $("cloudBadge").textContent = "Cloud: Error";
    $("cloudBadge").className = "pill warn";
    return;
  }

  let added = 0;
  for (const row of data || []) {
    if (row.payload && typeof row.payload === "object") {
      if (addEventRecord(row.payload, row.received_at || row.stored_at || new Date().toISOString(), true)) added++;
    }
  }
  state.events.sort((a, b) => String(b._received_at).localeCompare(String(a._received_at)));
  if (state.events.length > 300) state.events.length = 300;
  if (state.events.length) updateLiveOverview(state.events[0]);

  state.synced = state.events.filter((e) => e._synced).length;
  $("syncTxt").textContent = `${state.synced} synced / ${state.pending.length} pending`;
  $("cloudBadge").textContent = "Cloud: OK";
  $("cloudBadge").className = "pill ok";
  renderDashboard();
  log(`Loaded ${added} cloud event(s).`);
}

async function flushPending() {
  if (!state.sb || !state.pending.length) return;
  const batch = [...state.pending];
  const { error } = await state.sb
    .from("canvas_events")
    .upsert(batch, { onConflict: "device_id,event_id", ignoreDuplicates: true });
  if (!error) {
    state.pending = [];
    for (const ev of state.events) ev._synced = true;
    state.synced = state.events.filter((e) => e._synced).length;
    $("cloudBadge").textContent = "Cloud: OK";
    $("cloudBadge").className = "pill ok";
    renderDashboard();
  } else {
    $("cloudBadge").textContent = "Cloud: Pending";
    $("cloudBadge").className = "pill warn";
    log(`Supabase insert error: ${error.message}`);
  }
  $("syncTxt").textContent = `${state.synced} synced / ${state.pending.length} pending`;
}

function handlePicoLine(line) {
  if (line.startsWith("ProcrastiNoT Canvas")) {
    $("bannerTxt").textContent = line;
    log(`Pico online: ${line}`);
    return;
  }
  if (!line.startsWith("[EVENT] ")) return;
  try {
    const ev = JSON.parse(line.slice(8));
    const receivedAt = new Date().toISOString();
    addEventRecord(ev, receivedAt, false);
    state.events.sort((a, b) => String(b._received_at).localeCompare(String(a._received_at)));
    if (state.events.length > 300) state.events.length = 300;

    updateLiveOverview(ev);
    if (ev.event_type === "SUBJECTS_UPDATED" || ev.event_type === "LEAVE_MINUTES_UPDATED") {
      $("settingsStatus").textContent = `✅ Pico acknowledged: ${ev.event_type} (${ev.detail || "ok"})`;
    }

    state.pending.push({
      device_id: ev.device_id,
      event_id: ev.event_id,
      received_at: receivedAt,
      payload: ev,
    });
    $("syncTxt").textContent = `${state.synced} synced / ${state.pending.length} pending`;
    renderDashboard();
    flushPending();
  } catch (e) {
    log(`Invalid event: ${e.message}`);
  }
}

// --- Analytics Dashboard Rendering ---
function renderDashboard() {
  const sessions = new Map();
  const aiCounts = { SCREEN: 0, DESK: 0, LOOKING_AWAY: 0, NO_FACE: 0 };

  for (const ev of state.events) {
    if (ev.camera_state in aiCounts) aiCounts[ev.camera_state]++;
    const sid = ev.session_id || (ev.focus_ms || ev.break_ms || ev.wasted_ms ? `solo:${ev.boot_id || ev.event_id}` : null);
    if (!sid) continue;
    const prev = sessions.get(sid) || { subject: ev.subject || "Unassigned", focus: 0, brk: 0, wasted: 0 };
    if (ev.subject) prev.subject = ev.subject;
    prev.focus = Math.max(prev.focus, Number(ev.focus_ms) || 0);
    prev.brk = Math.max(prev.brk, Number(ev.break_ms) || 0);
    prev.wasted = Math.max(prev.wasted, Number(ev.wasted_ms) || 0);
    sessions.set(sid, prev);
  }

  let totalFocus = 0, totalWasted = 0;
  const bySubject = new Map();
  for (const s of sessions.values()) {
    totalFocus += s.focus;
    totalWasted += s.wasted;
    if (s.focus > 0) bySubject.set(s.subject, (bySubject.get(s.subject) || 0) + s.focus);
  }

  const activeMs = totalFocus + totalWasted;
  const aiTotal = aiCounts.SCREEN + aiCounts.DESK + aiCounts.LOOKING_AWAY + aiCounts.NO_FACE;
  $("kpiFocus").textContent = fmtMs(totalFocus);
  $("kpiEfficiency").textContent = activeMs > 0 ? `${((totalFocus / activeMs) * 100).toFixed(1)}%` : "—";
  $("kpiAiOnTask").textContent = aiTotal > 0 ? `${(((aiCounts.SCREEN + aiCounts.DESK) / aiTotal) * 100).toFixed(1)}%` : "—";
  $("kpiEvents").textContent = String(state.events.length);

  const subjEntries = [...bySubject.entries()].sort((a, b) => b[1] - a[1]);
  $("subjectBars").innerHTML = subjEntries.length
    ? subjEntries.map(([name, ms]) => `
        <div>
          <div class="bar-item-head"><span>${esc(name)}</span><span class="mono" style="color:var(--muted)">${fmtMs(ms)}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, (ms / (subjEntries[0][1] || 1)) * 100).toFixed(1)}%"></div></div>
        </div>`).join("")
    : `<span style="color:var(--muted);font-size:0.84rem">No subject sessions recorded yet.</span>`;

  const aiPalette = {
    SCREEN: "linear-gradient(90deg, #38bdf8, #0ea5e9)",
    DESK: "linear-gradient(90deg, #4ade80, #22c55e)",
    LOOKING_AWAY: "linear-gradient(90deg, #fbbf24, #f59e0b)",
    NO_FACE: "linear-gradient(90deg, #f87171, #ef4444)",
  };
  $("aiBars").innerHTML = aiTotal > 0
    ? Object.entries(aiCounts).map(([label, cnt]) => {
        const pct = ((cnt / aiTotal) * 100).toFixed(1);
        return `
          <div>
            <div class="bar-item-head"><span class="mono">${label}</span><span class="mono" style="color:var(--muted)">${pct}% (${cnt})</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${aiPalette[label]}"></div></div>
          </div>`;
      }).join("")
    : `<span style="color:var(--muted);font-size:0.84rem">No AI telemetry recorded yet.</span>`;

  const filter = $("eventFilter").value;
  const rows = filter === "ALL" ? state.events : state.events.filter((e) => e.event_type === filter);
  $("eventsCountTxt").textContent = `${rows.length} rows`;
  $("eventsBody").innerHTML = rows.slice(0, 120).map((ev) => {
    const stCls = ev.system_state === "FOCUS" ? "focus" : ev.system_state === "PAUSED" ? "warn" : "info";
    return `<tr>
      <td class="mono">${esc(new Date(ev._received_at).toLocaleTimeString())}</td>
      <td class="mono">${esc(ev.event_type)}</td>
      <td><span class="tag ${stCls}">${esc(ev.system_state || "—")}</span></td>
      <td>${esc(ev.subject || "—")}</td>
      <td class="mono">${fmtMs(ev.focus_ms)}</td>
      <td>${esc(ev.ultrasonic_state || "—")}</td>
      <td class="mono">${esc(ev.camera_state || "—")}</td>
      <td>${ev._synced ? "✅" : "⏳"}</td>
    </tr>`;
  }).join("");
}

function exportCsv() {
  if (!state.events.length) return alert("No events available to export.");
  const cols = ["received_at", "device_id", "event_id", "session_id", "event_type", "system_state", "subject", "ultrasonic_state", "camera_state", "focus_ms", "break_ms", "wasted_ms"];
  const lines = [cols.join(",")];
  for (const ev of state.events) {
    lines.push(cols.map((k) => `"${String(k === "received_at" ? ev._received_at : (ev[k] ?? "")).replace(/"/g, '""')}"`).join(","));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" }));
  a.download = `procrastinot-${state.deviceId.slice(-6) || "events"}.csv`;
  a.click();
}

async function connectCloud() {
  const url = $("sbUrl").value.trim();
  const key = $("sbKey").value.trim();
  const dev = $("deviceId").value.trim().toLowerCase();
  if (!url || !key || !dev || key.includes("PUT_YOUR_")) {
    $("settingsDrawer").classList.add("open");
    $("picoBadge").textContent = "Pico: Set API Key";
    $("picoBadge").className = "pill warn";
    log("Set your Supabase Publishable/Anon Key in DEFAULTS (app.js) or ⚙️ settings.");
    return;
  }

  try {
    if (!state.createClient) {
      const mod = await importWithFallback(
        [
          "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm",
          "https://esm.sh/@supabase/supabase-js@2",
        ],
        "Supabase JS"
      );
      state.createClient = mod.createClient;
    }
  } catch (err) {
    $("picoBadge").textContent = "Pico: SDK Error";
    $("picoBadge").className = "pill warn";
    log(`Supabase SDK load failed: ${err.message}`);
    return;
  }

  localStorage.setItem("pn_url", url);
  localStorage.setItem("pn_key", key);
  localStorage.setItem("pn_dev", dev);
  state.deviceId = dev;

  if (state.channel && state.sb) state.sb.removeChannel(state.channel);
  state.sb = state.createClient(url, key);
  state.channel = state.sb.channel(`procrastinot:${dev}`, { config: { broadcast: { self: false } } });
  state.channel
    .on("broadcast", { event: "pico_msg" }, ({ payload }) => {
      if (payload && payload.line) handlePicoLine(payload.line);
    })
    .subscribe((status) => {
      if (status === "SUBSCRIBED") {
        state.connected = true;
        $("picoBadge").textContent = `Pico: Live (${dev.slice(-6)})`;
        $("picoBadge").className = "pill ok";
        $("connectBtn").disabled = true;
        $("disconnectBtn").disabled = false;
        $("pushSettingsBtn").disabled = false;
        $("readbackBtn").disabled = false;
        log(`Subscribed to realtime channel procrastinot:${dev}`);
      } else {
        state.connected = false;
        log(`Channel status: ${status}`);
      }
    });

  loadCloudHistory();
}

async function disconnectCloud() {
  if (state.channel && state.sb) await state.sb.removeChannel(state.channel);
  state.channel = null;
  state.connected = false;
  $("picoBadge").textContent = "Pico: Disconnected";
  $("picoBadge").className = "pill warn";
  $("connectBtn").disabled = false;
  $("disconnectBtn").disabled = true;
  $("pushSettingsBtn").disabled = true;
  $("readbackBtn").disabled = true;
}

async function cloudReadback() {
  if (!state.sb || !state.events.length) return alert("No events received yet to verify.");
  const latest = state.events[0];
  const { data, error } = await state.sb
    .from("canvas_events")
    .select("event_id, payload, stored_at")
    .eq("device_id", latest.device_id)
    .eq("event_id", latest.event_id)
    .maybeSingle();
  $("readbackStatus").textContent = (error || !data)
    ? `❌ Readback failed: ${error ? error.message : "record not found"}`
    : `✅ Verified in Supabase: event ${data.event_id} stored at ${new Date(data.stored_at).toLocaleString()}`;
}

// --- UI Event Wiring ---
$("connectBtn").onclick = connectCloud;
$("disconnectBtn").onclick = disconnectCloud;
$("retryModelsBtn").onclick = initModels;
$("startAiBtn").onclick = startCamera;
$("testCamera").onclick = () => state.running ? startCalibration() : startCamera();
$("testStop").onclick = stopCamera;
$("recalBtn").onclick = startCalibration;
$("stopAiBtn").onclick = stopCamera;
$("togglePreviewBtn").onclick = () => {
  const v = $("webcam");
  v.classList.toggle("hidden-keep-alive");
  v.classList.toggle("pip-visible");
};
$("pushSettingsBtn").onclick = () => {
  const subs = $("subjectsInput").value.trim();
  const mins = $("leaveInput").value.trim();
  sendToPico(`SUBJECTS:${subs}`);
  setTimeout(() => sendToPico(`LEAVE_MINUTES:${mins}`), 400);
  $("settingsStatus").textContent = "Sent settings wirelessly to Pico… waiting for acknowledgment.";
};
$("refreshCloudBtn").onclick = loadCloudHistory;
$("readbackBtn").onclick = cloudReadback;
$("exportCsvBtn").onclick = exportCsv;
$("eventFilter").onchange = renderDashboard;

window.addEventListener("keydown", (e) => {
  if ((e.key === "r" || e.key === "R") && state.running) startCalibration();
});
setInterval(flushPending, 5000);

// --- Auto-fill from URL params -> localStorage -> DEFAULTS ---
const params = new URLSearchParams(location.search);
const hasDefaultKey = DEFAULTS.key && !DEFAULTS.key.includes("PUT_YOUR_");
$("sbUrl").value = params.get("url") || localStorage.getItem("pn_url") || DEFAULTS.url;
$("sbKey").value = params.get("key") || localStorage.getItem("pn_key") || (hasDefaultKey ? DEFAULTS.key : "");
$("deviceId").value = params.get("device") || params.get("d") || localStorage.getItem("pn_dev") || DEFAULTS.device;

initModels();
connectCloud();
