import { FilesetResolver, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { createClient } from "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm";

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
  pending: [],
  synced: 0,
  prevObs: null,
  latestStable: null,
  lastSent: null,
};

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

function log(msg) {
  const el = $("log");
  const ts = new Date().toLocaleTimeString();
  el.textContent = `[${ts}] ${msg}\n` + el.textContent.slice(0, 2000);
}

function fmtMs(ms) {
  const s = Math.max(0, Math.floor((ms || 0) / 1000));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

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
  drawPoseMap(null, "Ready — click Start Camera");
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

  ctx.fillStyle = "rgba(15,23,42,0.78)";
  ctx.fillRect(0, 0, w, 30);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText(caption, 10, 20);

  if (pt) {
    const px = Math.max(8, Math.min(w - 8, w / 2 + pt[0] * 3.75));
    const py = Math.max(36, Math.min(h - 8, h / 2 - pt[1] * 3.2));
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
  ctx.fillStyle = "#0f2030";
  ctx.fillRect(0, 0, w, h);
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, 12, 0, Math.PI * 2);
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

async function initModels() {
  try {
    const resp = await fetch("./models/svm72-web.json");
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
    $("edgeBadge").textContent = "Edge AI: Ready (Local WASM)";
    $("edgeBadge").className = "badge ok";
    log("Loaded svm72-web.json + MediaPipe FaceLandmarker (CPU/WASM background-safe).");
  } catch (err) {
    $("edgeBadge").textContent = "Edge AI: Load Error";
    $("edgeBadge").className = "badge warn";
    log(`Model load error: ${err.message}`);
  }
}

async function startCamera() {
  if (!state.landmarker) return alert("Wait for Edge AI models to finish loading.");
  if (!state.connected && $("sbUrl").value.trim() && $("sbKey").value.trim() && $("deviceId").value.trim()) {
    connectCloud();
  }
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

function startCalibration() {
  state.base = null;
  state.calSamples = [];
  state.calReadyAt = performance.now() + 2500;
  state.lastCalSampleAt = 0;
  observeState(null, performance.now() / 1000);
}

function stopCamera() {
  state.running = false;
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
      }
      if (state.calSamples.length >= 10) {
        const valid = state.calSamples.filter(Boolean);
        if (valid.length >= 7) {
          state.base = [median(valid.map((p) => p.yaw)), median(valid.map((p) => p.pitch))];
          log(`Calibrated neutral pose: yaw=${state.base[0].toFixed(1)}, pitch=${state.base[1].toFixed(1)}`);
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
      if (token) {
        sendToPico(token);
      }
      if (!document.hidden) {
        $("latencyTxt").textContent = `${inferMs.toFixed(1)} ms`;
        $("predTxt").textContent = label || (res.faceLandmarks.length > 1 ? "MULTIPLE_FACES" : "ABSTAIN");
        const cap = pt
          ? `LIVE ${label} | dYaw ${pt[0].toFixed(1)}° dPitch ${pt[1].toFixed(1)}° | ${inferMs.toFixed(1)}ms`
          : `LIVE ${$("predTxt").textContent}`;
        drawPoseMap(pt, cap);
      }
    }
  } catch (err) {
    log(`AI tick error: ${err.message}`);
  } finally {
    state.busy = false;
  }
}

function sendToPico(line) {
  if (!state.channel || !state.connected) {
    $("sentTxt").textContent = "Not connected — click Connect Pico & Cloud";
    return false;
  }
  state.channel.send({ type: "broadcast", event: "host_cmd", payload: { line } });
  $("sentTxt").textContent = `${line} (${new Date().toLocaleTimeString()})`;
  return true;
}

async function flushPending() {
  if (!state.sb || !state.pending.length) return;
  const batch = [...state.pending];
  const { error } = await state.sb
    .from("canvas_events")
    .upsert(batch, { onConflict: "device_id,event_id", ignoreDuplicates: true });
  if (!error) {
    state.synced += batch.length;
    state.pending = [];
    for (const ev of state.events) ev._synced = true;
    $("cloudBadge").textContent = "Cloud Sync: OK";
    $("cloudBadge").className = "badge ok";
    renderEvents();
  } else {
    $("cloudBadge").textContent = "Cloud Sync: Pending";
    $("cloudBadge").className = "badge warn";
    log(`Supabase insert error: ${error.message}`);
  }
  $("syncTxt").textContent = `${state.synced} / ${state.pending.length}`;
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
    ev._received_at = new Date().toISOString();
    ev._synced = false;
    state.events.unshift(ev);
    if (state.events.length > 50) state.events.pop();

    $("stSubject").textContent = ev.subject || "—";
    $("stState").textContent = ev.system_state || "—";
    $("stFocus").textContent = fmtMs(ev.focus_ms);
    $("stOther").textContent = `${fmtMs(ev.break_ms)} / ${fmtMs(ev.wasted_ms)}`;
    $("stUs").textContent = ev.ultrasonic_state || "—";
    $("stCam").textContent = ev.camera_state || "—";
    if (ev.event_type === "SUBJECTS_UPDATED" || ev.event_type === "LEAVE_MINUTES_UPDATED") {
      $("settingsStatus").textContent = `Pico acknowledged: ${ev.event_type} (${ev.detail || "ok"})`;
    }

    state.pending.push({
      device_id: ev.device_id,
      event_id: ev.event_id,
      received_at: ev._received_at,
      payload: ev,
    });
    $("syncTxt").textContent = `${state.synced} / ${state.pending.length}`;
    renderEvents();
    flushPending();
  } catch (e) {
    log(`Invalid event line: ${e.message}`);
  }
}

function renderEvents() {
  $("eventsBody").innerHTML = state.events
    .map((ev) => `<tr>
      <td class="mono">${new Date(ev._received_at).toLocaleTimeString()}</td>
      <td class="mono">${ev.event_type}</td>
      <td>${ev.system_state}</td>
      <td>${ev.subject || "—"}</td>
      <td>${ev.ultrasonic_state}</td>
      <td>${ev.camera_state}</td>
      <td>${ev._synced ? "✅" : "⏳"}</td>
    </tr>`)
    .join("");
}

function connectCloud() {
  const url = $("sbUrl").value.trim();
  const key = $("sbKey").value.trim();
  const dev = $("deviceId").value.trim().toLowerCase();
  if (!url || !key || !dev) return alert("Enter Supabase URL, Publishable/Anon Key, and Pico Device ID.");
  localStorage.setItem("pn_url", url);
  localStorage.setItem("pn_key", key);
  localStorage.setItem("pn_dev", dev);
  state.deviceId = dev;

  if (state.channel && state.sb) {
    state.sb.removeChannel(state.channel);
  }
  state.sb = createClient(url, key);
  state.channel = state.sb.channel(`procrastinot:${dev}`, { config: { broadcast: { self: false } } });
  state.channel
    .on("broadcast", { event: "pico_msg" }, ({ payload }) => {
      if (payload && payload.line) handlePicoLine(payload.line);
    })
    .subscribe((status) => {
      if (status === "SUBSCRIBED") {
        state.connected = true;
        $("picoBadge").textContent = `Pico Link: Subscribed (${dev.slice(-6)})`;
        $("picoBadge").className = "badge ok";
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
}

async function disconnectCloud() {
  if (state.channel && state.sb) await state.sb.removeChannel(state.channel);
  state.channel = null;
  state.connected = false;
  $("picoBadge").textContent = "Pico Link: Disconnected";
  $("picoBadge").className = "badge warn";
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
    $("settingsStatus").textContent = `Readback failed: ${error ? error.message : "record not found"}`;
  } else {
    $("settingsStatus").textContent = `✅ Cloud record matches local event ${data.event_id} (stored ${data.stored_at})`;
  }
}

$("connectBtn").onclick = connectCloud;
$("disconnectBtn").onclick = disconnectCloud;
$("startAiBtn").onclick = startCamera;
$("recalBtn").onclick = startCalibration;
$("stopAiBtn").onclick = stopCamera;
$("togglePreviewBtn").onclick = () => {
  $("webcam").classList.toggle("hidden-keep-alive");
};
$("pushSettingsBtn").onclick = () => {
  const subs = $("subjectsInput").value.trim();
  const mins = $("leaveInput").value.trim();
  sendToPico(`SUBJECTS:${subs}`);
  setTimeout(() => sendToPico(`LEAVE_MINUTES:${mins}`), 400);
  $("settingsStatus").textContent = "Sent settings wirelessly to Pico… waiting for acknowledgment.";
};
$("readbackBtn").onclick = cloudReadback;
window.addEventListener("keydown", (e) => {
  if ((e.key === "r" || e.key === "R") && state.running) startCalibration();
});
setInterval(flushPending, 5000);

const params = new URLSearchParams(location.search);
$("sbUrl").value = params.get("url") || localStorage.getItem("pn_url") || $("sbUrl").value;
$("sbKey").value = params.get("key") || localStorage.getItem("pn_key") || "";
$("deviceId").value = params.get("device") || localStorage.getItem("pn_dev") || "";

initModels();
if ($("sbUrl").value.trim() && $("sbKey").value.trim() && $("deviceId").value.trim()) {
  connectCloud();
}
