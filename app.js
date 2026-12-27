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
  const
