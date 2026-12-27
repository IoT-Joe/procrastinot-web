import { alerts, publish, health } from './phone.mjs?v=262';
import { openUSB } from './serial.mjs';
import { commands, exchange } from './settings.mjs';
import { FilesetResolver, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { createClient } from "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm";

// =========================================================================
// عدّل سطر key ده بس بمفتاح Supabase الـ Publishable / Anon Key
// =========================================================================
const DEFAULTS = {url:"", key:"", device:""};

const $ = (id) => document.getElementById(id);

const state = {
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

// Web Worker keeps Edge AI ticking even when switching browser tabs or minimizing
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

// --- Smooth Top Site Switcher (Workspace <-> Analytics Dashboard) ---
function switchView(name) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach((el) => el.classList.remove("active"));
  const target = $(`view-${name}`);
  if (target) target.classList.add("active");
  const btn = document.querySelector(`.nav-tab[data-view="${name}"]`);
  if (btn) btn.classList.add("active");
  if (name === "test") resetTestView();
  if (name === "dashboard") {
    renderDashboard();
  }
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.view);
});

$("toggleSettingsDrawerBtn").onclick = () => $("settingsDrawer").classList.toggle("open");
$("closeDrawerBtn").onclick = () => $("settingsDrawer").classList.remove("open");

// --- Exact Polar Decomposition + Euler Angles matching camera_ai/pose.py ---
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
  return {
    yaw: state.model.yaw_sign * rawYaw,
    pitch: state.model.pitch_sign * rawPitch,
  };
}

// --- Exact RBF SVM matching OpenCV delta72-svm ---
function predictSvm(dYaw, dPitch) {
  const m = state.model;
  const x0 = Math.fround((dYaw - m.mean[0]) / m.scale[0]);
  const x1 = Math.fround((dPitch - m.mean[1]) / m.scale[1]);
  const votes = new Array(m.labels.length).fill(0);
  const sv = m.support_vectors;
  const gamma = m.gamma;
  for (const df of m.decision_functions) {
    let s = -df.rho;
    const alpha = df.alpha;
    const svidx = df.svidx;
    for (let t = 0; t < alpha.length; t++) {
      const k = svidx[t];
      const dx = x0 - sv[k][0];
      const dy = x1 - sv[k][1];
      s += alpha[t] * Math.exp(-gamma * (dx * dx + dy * dy));
    }
    votes[s > 0 ? df.i : df.j] += 1;
  }
  let best = 0;
  for (let i = 1; i < votes.length; i++) if (votes[i] > votes[best]) best = i;
  return best;
}

// --- Background-safe FreshStates matching gateway/camera.py ---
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

// --- Decision Boundary Canvas ---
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
      const cls = predictSvm(dy, dp);
      const rgb = palette[cls];
      const idx = (y * w + x) * 4;
      img.data[idx] = rgb[0];
      img.data[idx + 1] = rgb[1];
      img.data[idx + 2] = rgb[2];
      img.data[idx + 3] = 255;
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

  ctx.fillStyle = "rgba(7,11,20,0.8)";
  ctx.fillRect(0, 0, w, 32);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText(caption, 12, 21);

  if (pt) {
    const px = Math.max(8, Math.min(w - 8, w / 2 + pt[0] * 3.75));
    const py = Math.max(38, Math.min(h - 8, h / 2 - pt[1] * 3.2));
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#0f172a";
    ctx.fill();
  }
}

function drawCalibrationScreen(secLeft, count) {
  const canvas = $("poseMap");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#0b1526";
  ctx.fillRect(0, 0, w, h);
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, 13, 0, Math.PI * 2);
  ctx.fillStyle = "#facc15";
  ctx.fill();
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

// --- Load Edge AI Models Locally in Browser ---
async function initModels() {
  try {
    const resp = await fetch("./models/svm72-web.json");
    if (!resp.ok) throw new Error(`svm72-web.json HTTP ${resp.status}`);
    state.model = await resp.json();
    const [exX, exY] = state.model.example;
    const got = predictSvm(exX[0], exX[1]);
    if (got !== exY) throw new Error(`SVM self-check failed (${got} != ${exY})`);
    buildBackground();

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    state.landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "./models/face_landmarker.task", delegate: "CPU" },
      runningMode: "VIDEO",
      numFaces: 2,
      outputFacialTransformationMatrixes: true,
    });
    $("edgeBadge").textContent = "Edge AI: Ready";
    $("edgeBadge").className = "pill ok";
    log("Edge AI loaded locally (svm72-web.json + MediaPipe WASM).");
  } catch (err) {
    $("edgeBadge").textContent = "Edge AI: Error";
    $("edgeBadge").className = "pill warn";
    log(`Model load error: ${err.message}`);
  }
}

// --- Camera & Inference Loop ---
async function startCamera() {
  if (!state.landmarker) return alert("Wait for Edge AI models to finish loading.");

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
          log("Calibration retry — keep 1 face clearly visible.");
        }
      }
    } else {
      let label = null;
      let pt = null;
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

// --- Supabase Realtime + Cloud PostgreSQL ---
function sendToPico(line) {
  if (!state.channel || !state.connected || (pair && !state.channel.usb && Date.now()-lastHello>10000)) {
    $("sentTxt").textContent = "Not connected";
    return false;
  }
  state.channel.send({ type: "broadcast", event: "host_cmd", payload: { line } })
    .catch(err => { $("sentTxt").textContent = "Send failed · " + err.message; });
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
    log(`Cloud history load error: ${error.message}`);
    $("cloudBadge").textContent = "Cloud: Auth/RLS";
    $("cloudBadge").className = "pill warn";
    return;
  }

  let added = 0;
  for (const row of data || []) {
    if (row.payload && typeof row.payload === "object") {
      if (addEventRecord(row.payload, row.received_at || row.stored_at || new Date().toISOString(), true)) {
        added++;
      }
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
  log(`Loaded ${added} cloud event(s) from Supabase.`);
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

const notifyBreak=alerts((url,options)=>window.fetch(url,options));
let phoneEnabled=false;
let topic=localStorage.getItem("pn_ntfy");
if(!/^[a-f0-9]{32}$/.test(topic||"")) {
  topic=Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,"0")).join("");
  localStorage.setItem("pn_ntfy",topic);
}
$("phoneTopic").value="pn-"+topic;
const phoneStatus=text=>{$("phoneStatus").textContent=text;};
$("copyTopic").onclick=async()=>{
  try {await navigator.clipboard.writeText($("phoneTopic").value);phoneStatus("Topic copied");}
  catch { $("phoneTopic").select();phoneStatus("Copy the selected topic manually."); }
};
$("phoneToggle").onclick=()=>{
  phoneEnabled=!phoneEnabled;
  $("phoneToggle").setAttribute("aria-pressed",String(phoneEnabled));
  $("phoneToggle").textContent=phoneEnabled?"Disable reminders":"Enable reminders";
  phoneStatus(phoneEnabled?"Enabled for planned breaks on the active link":"Off for this tab");
};
async function checkPhone(test) {
  $("phoneCheck").disabled=$("phoneTest").disabled=true;
  phoneStatus(test?"Sending one test…":"Checking ntfy.sh…");
  try {
    const send=(url,options)=>window.fetch(url,options);
    if(test) await publish(send,topic,"ProcrastiNoT test reminder");
    else await health(send);
    phoneStatus(test?"Test accepted by ntfy. Check the subscribed topic on your phone.":"ntfy.sh reachable. Now press Send test.");
  } catch(error) {phoneStatus((test?"Test: ":"Connection: ")+error.message);}
  finally { $("phoneCheck").disabled=$("phoneTest").disabled=false; }
}
$("phoneCheck").onclick=()=>checkPhone(false);
$("phoneTest").onclick=()=>checkPhone(true);
function handlePicoLine(line) {
  if (line.startsWith("ProcrastiNoT Canvas")) {
    $("bannerTxt").textContent = line;
    log(`Pico online: ${line}`);
    return;
  }
  if (!line.startsWith("[EVENT] ")) return;
  try {
    const ev = JSON.parse(line.slice(8));
    if (phoneEnabled && (state.channel?.usb || (pair && ev.device_id===state.deviceId && Date.now()-lastHello<10000))) notifyBreak(ev,topic)
      .then(sent=>{if(sent)phoneStatus("Reminder accepted by ntfy.");})
      .catch(error=>phoneStatus("Reminder: "+error.message));
    const receivedAt = new Date().toISOString();
    addEventRecord(ev, receivedAt, false);
    state.events.sort((a, b) => String(b._received_at).localeCompare(String(a._received_at)));
    if (state.events.length > 300) state.events.length = 300;

    updateLiveOverview(ev);
    if (state.channel?.usb) {
      state.deviceId = ev.device_id;
      $("picoBadge").textContent = "Pico USB · device replied";
      $("usbStatus").textContent = ev.camera_link === "LIVE" && ev.camera_state !== "CAMERA_UNAVAILABLE" ? "Camera link live" : "Waiting for AI";
    }
    if (ev.device_id === state.deviceId) settingsExchange.ack(ev.event_type, ev.detail);

    if (!state.channel?.usb) state.pending.push({
      device_id: ev.device_id,
      event_id: ev.event_id,
      received_at: receivedAt,
      payload: ev,
    });
    $("syncTxt").textContent = `${state.synced} synced / ${state.pending.length} pending`;
    renderDashboard();
    flushPending();
  } catch (e) {
    log(`Invalid event line: ${e.message}`);
  }
}

// --- Analytics Dashboard Rendering ---
function renderDashboard() {
  // 1) Aggregate per-session counters so cumulative focus_ms is not double-counted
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

  let totalFocus = 0, totalBreak = 0, totalWasted = 0;
  const bySubject = new Map();
  for (const s of sessions.values()) {
    totalFocus += s.focus;
    totalBreak += s.brk;
    totalWasted += s.wasted;
    if (s.focus > 0) {
      bySubject.set(s.subject, (bySubject.get(s.subject) || 0) + s.focus);
    }
  }

  const activeMs = totalFocus + totalWasted;
  const eff = activeMs > 0 ? `${((totalFocus / activeMs) * 100).toFixed(1)}%` : "—";
  const aiTotal = aiCounts.SCREEN + aiCounts.DESK + aiCounts.LOOKING_AWAY + aiCounts.NO_FACE;
  const aiOnTask = aiTotal > 0 ? `${(((aiCounts.SCREEN + aiCounts.DESK) / aiTotal) * 100).toFixed(1)}%` : "—";

  $("kpiFocus").textContent = fmtMs(totalFocus);
  $("kpiEfficiency").textContent = eff;
  $("kpiAiOnTask").textContent = aiOnTask;
  $("kpiEvents").textContent = String(state.events.length);

  // 2) Subject Bars
  const subjEntries = [...bySubject.entries()].sort((a, b) => b[1] - a[1]);
  if (!subjEntries.length) {
    $("subjectBars").innerHTML = `<span style="color:var(--muted);font-size:0.84rem">Start a study session on Pico to populate subject analytics.</span>`;
  } else {
    const maxSubj = subjEntries[0][1] || 1;
    $("subjectBars").innerHTML = subjEntries
      .map(([name, ms]) => `
        <div>
          <div class="bar-item-head">
            <span>${esc(name)}</span>
            <span class="mono" style="color:var(--muted)">${fmtMs(ms)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, (ms / maxSubj) * 100).toFixed(1)}%"></div></div>
        </div>`)
      .join("");
  }

  // 3) AI State Distribution Bars
  const aiPalette = {
    SCREEN: "linear-gradient(90deg, #38bdf8, #0ea5e9)",
    DESK: "linear-gradient(90deg, #4ade80, #22c55e)",
    LOOKING_AWAY: "linear-gradient(90deg, #fbbf24, #f59e0b)",
    NO_FACE: "linear-gradient(90deg, #f87171, #ef4444)",
  };
  if (aiTotal === 0) {
    $("aiBars").innerHTML = `<span style="color:var(--muted);font-size:0.84rem">Run Browser Edge AI with Pico connected to see attention breakdown.</span>`;
  } else {
    $("aiBars").innerHTML = Object.entries(aiCounts)
      .map(([label, cnt]) => {
        const pct = ((cnt / aiTotal) * 100).toFixed(1);
        return `
          <div>
            <div class="bar-item-head">
              <span class="mono">${label}</span>
              <span class="mono" style="color:var(--muted)">${pct}% (${cnt})</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${aiPalette[label]}"></div></div>
          </div>`;
      })
      .join("");
  }

  // 4) Events Table with Filter
  const filter = $("eventFilter").value;
  const rows = filter === "ALL" ? state.events : state.events.filter((e) => e.event_type === filter);
  $("eventsCountTxt").textContent = `${rows.length} rows`;
  $("eventsBody").innerHTML = rows
    .slice(0, 120)
    .map((ev) => {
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
    })
    .join("");
}

function exportCsv() {
  if (!state.events.length) return alert("No events available to export.");
  const cols = ["received_at", "device_id", "event_id", "session_id", "event_type", "system_state", "subject", "ultrasonic_state", "camera_state", "focus_ms", "break_ms", "wasted_ms"];
  const lines = [cols.join(",")];
  for (const ev of state.events) {
    lines.push(cols.map((k) => {
      const v = k === "received_at" ? ev._received_at : (ev[k] ?? "");
      return `"${String(v).replace(/"/g, '""')}"`;
    }).join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `procrastinot-${state.deviceId.slice(-6) || "events"}.csv`;
  a.click();
}

function claimUSB() {
  if (state.channel?.usb) state.channel.send({payload:{line:"USB_ACTIVE"}}).catch(()=>{});
}
setInterval(claimUSB,1000);
let lastHello = 0;
let pair = localStorage.getItem('pn_pair') || '';
$("pairFile").onchange = async e => {
  try {
    const data = JSON.parse(await e.target.files[0].text());
    if (!/^https:\/\/[a-z0-9]+\.supabase\.co$/.test(data.url) ||
        !/^sb_publishable_[a-zA-Z0-9_-]+$/.test(data.key) ||
        !/^[0-9a-f]{48}$/.test(data.pair)) throw Error();
    await disconnectCloud();
    pair = data.pair;
    localStorage.setItem("pn_pair",pair);
    $("sbUrl").value=data.url;
    $("sbKey").value=data.key;
    $("deviceId").value="";
    connectCloud();
  } catch { $("usbStatus").textContent="Choose the local pair.json file."; }
};
setInterval(()=>{
  if (pair && !state.channel?.usb && state.connected && Date.now()-lastHello>10000) {
    $("picoBadge").textContent="Wi-Fi · waiting for Pico";
    $("picoBadge").className="pill warn";
    $("pushSettingsBtn").disabled=true;
  }
},1000);
function connectCloud() {
  if (state.channel?.usb || usbOpening) return;
  const url = $("sbUrl").value.trim();
  const key = $("sbKey").value.trim();
  const dev = $("deviceId").value.trim().toLowerCase();
  if (!url || !key || (!dev && !pair) || key.includes("PUT_YOUR_")) {
    $("settingsDrawer").classList.add("open");
    $("picoBadge").textContent = "Pico: Set API Key";
    $("picoBadge").className = "pill warn";
    log("Paste your Supabase Publishable/Anon Key in DEFAULTS (app.js) or in ⚙️ settings.");
    return;
  }

  localStorage.setItem("pn_url", url);
  localStorage.setItem("pn_key", key);
  localStorage.setItem("pn_dev", dev);
  state.deviceId = dev;
  lastHello=0;

  if (state.channel && state.sb) state.sb.removeChannel(state.channel);
  state.sb = createClient(url, key);
  state.channel = state.sb.channel(`procrastinot:${pair || dev}`, { config: { broadcast: { self: false } } });
  const subscribed = state.channel;
  state.channel
    .on("broadcast", { event: "pico_msg" }, ({ payload }) => {
      if (state.channel !== subscribed || typeof payload?.line !== "string") return;
      if (pair && /^\[HELLO\] [0-9a-f]{8,32}$/.test(payload.line)) {
        const actual=payload.line.slice(8);
        const first=!lastHello;
        lastHello=Date.now();
        state.deviceId=actual;
        $("deviceId").value=actual;
        localStorage.setItem("pn_dev",actual);
        $("picoBadge").textContent="Pico Wi-Fi · online";
        $("picoBadge").className="pill ok";
        $("pushSettingsBtn").disabled=false;
        if(first && actual!==dev) loadCloudHistory();
        return;
      }
      handlePicoLine(payload.line);
    })
    .subscribe((status) => {
      if (state.channel !== subscribed) return;
      if (status === "SUBSCRIBED") {
        state.connected = true;
        $("picoBadge").textContent = `Channel joined (${dev.slice(-6)})`;
        $("picoBadge").className = "pill ok";
        $("connectBtn").disabled = true;
        $("disconnectBtn").disabled = false;
        $("pushSettingsBtn").disabled = !!pair;
        if (pair) {
          $("picoBadge").textContent="Wi-Fi · waiting for Pico";
          $("picoBadge").className="pill warn";
        }
        $("readbackBtn").disabled = false;
        log(`Subscribed to realtime channel procrastinot:${dev}`);
      } else {
        state.connected = false;
        settingsExchange.cancel();
        $("pushSettingsBtn").disabled = true;
        $("picoBadge").textContent = "Channel unavailable";
        log(`Channel status: ${status}`);
      }
    });

  loadCloudHistory();
}

async function disconnectCloud() {
  settingsExchange.cancel();
  const previous = state.channel;
  state.channel = null;
  if (previous?.usb) {
    await previous.send({payload:{line:"USB_RELEASE"}}).catch(()=>{});
    await previous.close();
  }
  else if (previous && state.sb) await state.sb.removeChannel(previous);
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
  if (error || !data) {
    $("readbackStatus").textContent = `❌ Readback failed: ${error ? error.message : "record not found"}`;
  } else {
    $("readbackStatus").textContent = `✅ Verified in Supabase: event ${data.event_id} stored at ${new Date(data.stored_at).toLocaleString()}`;
  }
}

// --- UI Event Wiring ---
let usbOpening = false;
$("usbBtn").onclick = async () => {
  if (state.channel?.usb) {
    await disconnectCloud();
    if(pair) connectCloud();
    return;
  }
  if (!navigator.serial) {
    $("usbStatus").textContent = "Use desktop Chrome or Edge over HTTPS.";
    return;
  }
  usbOpening = true;
  $("usbBtn").disabled = true;
  try {
    const port = await navigator.serial.requestPort({filters:[{usbVendorId:0x2e8a}]});
    await disconnectCloud();
    let link;
    link = await openUSB(port, handlePicoLine, error => {
      $("usbBtn").textContent = "Connect Pico USB";
      $("usbStatus").textContent = error ? error.message : "USB closed";
      if (state.channel === link) {
        state.channel = null;
        disconnectCloud().then(()=>{ if(pair && !usbOpening) connectCloud(); });
      }
    });
    state.channel = link;
    claimUSB();
    state.connected = true;
    $("connectBtn").disabled = true;
    $("disconnectBtn").disabled = false;
    $("pushSettingsBtn").disabled = false;
    $("usbBtn").textContent = "Disconnect USB";
    $("picoBadge").textContent = "USB open · waiting for Pico";
    $("usbStatus").textContent = "Start camera and calibrate · USB events stay local";
  } catch (e) {
    $("usbStatus").textContent = e.name === "NotFoundError" ? "No Pico selected" : "Close Thonny and the Python gateway, then retry. " + e.message;
  } finally {
    usbOpening = false;
    if (!state.channel && pair) connectCloud();
    $("usbBtn").disabled = false;
  }
};
$("connectBtn").onclick = connectCloud;
$("disconnectBtn").onclick = () => state.channel?.usb ? $("usbBtn").click() : disconnectCloud();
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
const settingsExchange = exchange(async line => {
  if (!state.connected || !state.channel) throw Error("Disconnected");
  const status = await state.channel.send({type:"broadcast",event:"host_cmd",payload:{line}});
  if (status !== "ok") throw Error(status);
}, (message, busy) => {
  $("settingsStatus").textContent = message;
  $("pushSettingsBtn").disabled = busy || !state.connected;
});
$("pushSettingsBtn").onclick = () => {
  try {
    settingsExchange.start(commands($("subjectsInput").value,["Prayer","Meal","Bathroom","Other"].map(n=>$("min"+n).value).join("|"),$("fusionMode").value));
  } catch (error) {
    $("settingsStatus").textContent = error.message;
  }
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
if (pair && $("sbUrl").value && $("sbKey").value) connectCloud();
else $("usbStatus").textContent="Wi-Fi setup · open ⚙ and select pair.json once";
