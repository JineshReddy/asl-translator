/**
 * ISL Translator — script.js  v3.0
 * ====================================
 * Uses the same camera + MediaPipe Hands approach as collect.html.
 * Predictions via simple HTTP POST /api/predict (no WebSocket needed).
 *
 * Pipeline: Camera → rAF loop → hands.send() → onHandResults → POST /api/predict → UI
 */

"use strict";

// ═══════════════════════════════════════════════════════════
//  NGROK-COMPATIBLE FETCH
//  Adds header to bypass ngrok's free-tier browser warning page
// ═══════════════════════════════════════════════════════════
function apiFetch(url, options = {}) {
  const headers = {
    "ngrok-skip-browser-warning": "true",
    ...(options.headers || {}),
  };
  return fetch(url, { ...options, headers });
}

// ═══════════════════════════════════════════════════════════
//  DOM REFERENCES
// ═══════════════════════════════════════════════════════════
const $ = (id) => document.getElementById(id);

const videoEl       = $("videoElement");
const canvas        = $("displayCanvas");
const ctx           = canvas.getContext("2d");

const startOverlay  = $("startOverlay");
const startBtn      = $("startBtn");
const stopBtn       = $("stopBtn");
const flipBtn       = $("flipBtn");
const camErrorMsg   = $("camErrorMsg");
const overlayIcon   = $("overlayIcon");
const overlayTitle  = $("overlayTitle");
const overlayMsg    = $("overlayMsg");
const startBtnText  = $("startBtnText");

const connectionStatus = $("connectionStatus");
const statusDot     = $("statusDot");

const letterDisplay = $("letterDisplay");
const confFill      = $("confFill");
const lockFill      = $("lockFill");
const confPct       = $("confPct");
const confHint      = $("confHint");
const lockBadge     = $("lockBadge");

const formedDisplay = $("formedDisplay");
const addSpaceBtn   = $("addSpaceBtn");
const backspaceBtn  = $("backspaceBtn");
const clearBtn      = $("clearBtn");
const speakBtn      = $("speakBtn");
const downloadBtn   = $("downloadBtn");
const suggestions   = $("suggestions");

const historyList   = $("historyList");
const clearHistBtn  = $("clearHistoryBtn");

const themeToggle   = $("themeToggle");
const networkBanner = $("networkBanner");
const networkUrl    = $("networkUrl");
const closeBannerBtn= $("closeBannerBtn");
const modeChip      = $("modeChip");
const footerMode    = $("footerMode");
const fpsCounter    = $("fpsCounter");
const handPrompt    = $("handPrompt");

// ═══════════════════════════════════════════════════════════
//  CONFIG
// ═══════════════════════════════════════════════════════════
const CONFIG = {
  LOCK_DURATION_MS:  800,    // ms to hold a letter sign before it locks in
  WORD_LOCK_MS:      1500,   // ms to hold a word-gesture sign before it locks in
  MIN_CONFIDENCE:    0.40,   // show prediction above this confidence
  LOCK_CONFIDENCE:   0.55,   // minimum to start lock timer
};

// Set of word-gesture class names — loaded dynamically from /api/classes
// so it always matches whatever model was trained. Falls back to the full
// set of 75 trained word signs if the fetch fails.
const WORD_GESTURE_CLASSES = new Set([
  'AGAIN','ALWAYS','BABY','BAD','BALL','BIG','BIRD','BOOK','BUY','CAR',
  'CAT','COLD','COME','DAD','DAY','DIFFERENT','DOG','DONE','DRINK','EAT',
  'EVERY','FOOD','FRIEND','GIVE','GO','GOOD','HAPPY','HAVE','HELLO','HELP',
  'HOME','HOT','HOW','KNOW','LEARN','LIKE','LOVE','MAKE','MEET','MOM',
  'MORE','NAME','NEED','NEVER','NEW','NO','NOW','PLAY','PLEASE','RIGHT',
  'SAD','SAME','SCHOOL','SEE','SICK','SLEEP','SMALL','SORRY','STOP','TAKE',
  'THANK_YOU','THINK','TIME','UNDERSTAND','WAIT','WALK','WANT','WATER',
  'WHAT','WHERE','WHO','WHY','WORK','WRONG','YES'
]);

// Keep the set up-to-date with whatever classes.json says
apiFetch('/api/classes').then(r => r.json()).then(d => {
  if (d.word_classes && d.word_classes.length) {
    WORD_GESTURE_CLASSES.clear();
    d.word_classes.forEach(w => WORD_GESTURE_CLASSES.add(w));
    console.log(`[Classes] Loaded ${WORD_GESTURE_CLASSES.size} word gesture classes from server`);
  }
}).catch(() => { /* use fallback set defined above */ });

// ═══════════════════════════════════════════════════════════
//  STATE
// ═══════════════════════════════════════════════════════════
const state = {
  mpHands:       null,
  mediaStream:   null,
  isCameraOn:    false,
  facingMode:    "user",
  sentence:      "",
  history:       [],
  lastLetter:    "",
  lockStart:     null,
  lockProgress:  0,
  fpsTimestamps: [],
  rafId:         null,
  lastSendTs:    0,
  predicting:    false,   // debounce concurrent POST requests
  modelType:     "dense", // "dense" or "lstm" — loaded from server
  isBuffering:   false,   // LSTM: true while accumulating frames
  bufferCount:   0,       // LSTM: frames buffered so far
  bufferTotal:   20,      // LSTM: total frames needed
};

// Fetch model type on load
apiFetch('/api/status').then(r => r.json()).then(d => {
  if (d.model_type) {
    state.modelType  = d.model_type;
    state.bufferTotal = d.seq_len || 20;
    console.log(`[Model] Type: ${d.model_type}, seq_len: ${d.seq_len}`);
  }
}).catch(() => {});

// ═══════════════════════════════════════════════════════════
//  WORD LIST for autocomplete
// ═══════════════════════════════════════════════════════════
const WORD_DICT = [
  "HELLO","HI","HELP","HOW","HOME","HAND","HAVE",
  "WATER","WORK","WANT","WALK","WAIT","WELL","WITH","WORLD",
  "GOOD","GO","GET","GIVE","GREAT","GAME","GIRL","BOY",
  "YES","NO","PLEASE","SORRY","THANK","YOU","YOUR","OVER",
  "NAME","NEED","NICE","NEW","NOW","NEXT","NOT","NOTE",
  "FOOD","FINE","FRIEND","FAMILY","FROM","FULL","FEEL","FIND",
  "INDIA","ISL","IT","IS","IN","INTO","INTERESTING",
  "SCHOOL","SIGN","SPEAK","SEE","STOP","START","STAY","STAND",
  "APPLE","AND","ALL","ARE","AFTER","AGAIN","ASK","ANIMAL",
  "BOOK","BAD","BACK","BEFORE","BRING","BUSY","BETTER","BIG",
  "TIME","TALK","TELL","TAKE","TEACH","THINK","TODAY","THAT",
  "CALL","COME","CAN","CAR","CARE","CORRECT","COLOR",
  "DRINK","DO","DONE","DAY","DOWN","DIFFERENT","DOOR","DARK",
  "EARLY","EASY","EAT","EVERY","ELSE","END","ENJOY","EARN",
  "LIKE","LEARN","LEAVE","LIVE","LOOK","LOVE","LONG","LIGHT",
  "MAKE","MEET","MORE","MY","MOTHER","MAN","MANY","MOVE",
  "PLAY","PEOPLE","PUT","PARK","PICTURE","PLACE","PLAN",
  "READ","RUN","READY","REAL","REMEMBER","REACH","RETURN","RIGHT",
  "UNDERSTAND","UP","USE","UNTIL","UNDER","UNCLE",
  "AWAY","ABOUT","ANOTHER","ALWAYS","ALREADY","ALSO",
];

// ═══════════════════════════════════════════════════════════
//  THEME
// ═══════════════════════════════════════════════════════════
themeToggle.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
});

// ═══════════════════════════════════════════════════════════
//  NETWORK BANNER
// ═══════════════════════════════════════════════════════════
(function initBanner() {
  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1") {
    networkBanner.classList.add("hidden");
  } else {
    networkUrl.textContent = `https://${host}:${window.location.port || 8443}`;
  }
})();
closeBannerBtn.addEventListener("click", () => networkBanner.classList.add("hidden"));

// ═══════════════════════════════════════════════════════════
//  MEDIAPIPE INIT  (same as collect.html — known to work)
// ═══════════════════════════════════════════════════════════
async function initMediaPipe() {
  overlayIcon.textContent  = "⏳";
  overlayTitle.textContent = "Loading AI Model";
  overlayMsg.textContent   = "Please wait — loading hand tracking…";
  startBtn.disabled = true;
  startBtnText.textContent = "Loading…";
  setStatus("connecting", "Loading AI model…");

  try {
    const hands = new Hands({   // global from @mediapipe/hands CDN script tag
      locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
    });
    hands.setOptions({
      maxNumHands:            2,
      modelComplexity:        1,
      minDetectionConfidence: 0.55,
      minTrackingConfidence:  0.5,
    });
    hands.onResults(onHandResults);
    await hands.initialize();
    state.mpHands = hands;

    overlayIcon.textContent  = "📷";
    overlayTitle.textContent = "Camera Required";
    overlayMsg.textContent   = "Grant camera access and click Start to begin real-time ISL detection.";
    startBtn.disabled = false;
    startBtnText.textContent = "Start Camera";
    setStatus("disconnected", "Ready — tap Start Camera");

    // Check if model is loaded (AI vs demo mode)
    apiFetch("/api/status").then(r => r.json()).then(d => {
      updateModeDisplay(d.model_loaded ? "model" : "demo");
    }).catch(() => {});
  } catch (err) {
    console.error("[MediaPipe] Failed:", err);
    overlayIcon.textContent  = "❌";
    overlayTitle.textContent = "Failed to Load";
    overlayMsg.textContent   = "Hand tracking failed. Check internet and refresh.";
    startBtn.disabled = true;
    startBtnText.textContent = "Cannot Start";
  }
}
initMediaPipe();

// ═══════════════════════════════════════════════════════════
//  CAMERA
// ═══════════════════════════════════════════════════════════
startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click",  stopCamera);
flipBtn.addEventListener("click",  flipCamera);

async function startCamera() {
  setCamError("");
  if (!state.mpHands) {
    setCamError("Model not ready yet — please wait.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facingMode, width: {ideal:640}, height: {ideal:480} },
      audio: false,
    });
    state.mediaStream = stream;
    videoEl.srcObject = stream;
    await new Promise(res => { videoEl.onloadedmetadata = res; });
    videoEl.play();

    state.isCameraOn = true;
    startOverlay.style.display = "none";
    stopBtn.style.display      = "inline-flex";
    flipBtn.style.display      = "inline-flex";
    setStatus("connected", "Camera active — show a sign");

    requestAnimationFrame(renderLoop);
  } catch (err) {
    console.error("[Camera]", err);
    setCamError(err.name === "NotAllowedError"
      ? "Camera permission denied — allow camera in browser settings."
      : "Could not open camera: " + err.message);
  }
}

function stopCamera() {
  state.isCameraOn = false;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  if (state.mediaStream) state.mediaStream.getTracks().forEach(t => t.stop());
  state.mediaStream = null;
  videoEl.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  startOverlay.style.display = "";
  stopBtn.style.display      = "none";
  flipBtn.style.display      = "none";
  setStatus("disconnected", "Camera stopped");

  // Reset server-side LSTM frame buffer
  if (state.modelType === "lstm") {
    state.isBuffering = false;
    state.bufferCount = 0;
    apiFetch("/api/reset_buffer", { method: "POST" }).catch(() => {});
  }
}

function flipCamera() {
  state.facingMode = state.facingMode === "user" ? "environment" : "user";
  stopCamera();
  setTimeout(startCamera, 300);
}

function setCamError(msg) {
  camErrorMsg.textContent = msg;
}

// ═══════════════════════════════════════════════════════════
//  RENDER LOOP — same rAF pattern as collect.html
// ═══════════════════════════════════════════════════════════
async function renderLoop(ts) {
  if (!state.isCameraOn) return;
  state.rafId = requestAnimationFrame(renderLoop);

  // FPS counter
  const now = performance.now();
  state.fpsTimestamps.push(now);
  state.fpsTimestamps = state.fpsTimestamps.filter(t => now - t < 1000);
  fpsCounter.textContent = state.fpsTimestamps.length + " FPS";

  // Throttle sends to ~10 fps
  if (ts - state.lastSendTs < 100) return;
  state.lastSendTs = ts;

  if (state.mpHands && videoEl.readyState >= 2) {
    try { await state.mpHands.send({ image: videoEl }); } catch (_) {}
  }
}

// ═══════════════════════════════════════════════════════════
//  MEDIAPIPE RESULTS  — builds 126-float array, sends to backend
// ═══════════════════════════════════════════════════════════
function onHandResults(results) {
  if (!state.isCameraOn) return;

  // Sync canvas size
  if (canvas.width  !== videoEl.videoWidth)  canvas.width  = videoEl.videoWidth;
  if (canvas.height !== videoEl.videoHeight) canvas.height = videoEl.videoHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);

  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    handPrompt.classList.add("hidden");

    const leftSlot  = new Array(63).fill(0);
    const rightSlot = new Array(63).fill(0);

    results.multiHandLandmarks.forEach((lms) => {
      // Draw skeleton
      drawConnectors(ctx, lms, HAND_CONNECTIONS, { color: "rgba(139,92,246,0.85)", lineWidth: 2.5 });
      drawLandmarks(ctx, lms, { color: "#10b981", radius: 4, lineWidth: 1 });
    });

    // ASL is one-handed — always use leftSlot for any detected hand.
    // Fixes front-camera mirroring: MediaPipe flips Left/Right on selfie cameras,
    // so ignoring the label keeps training & inference consistent.
    const flat = results.multiHandLandmarks[0].flatMap(p => [p.x, p.y, p.z]);
    for (let k = 0; k < 63; k++) leftSlot[k] = flat[k];

    sendPrediction([...leftSlot, ...rightSlot]);
  } else {
    handPrompt.classList.remove("hidden");
    handlePrediction({ prediction: "", confidence: 0 });
  }
}

// ═══════════════════════════════════════════════════════════
//  PREDICTION — simple HTTP POST, no WebSocket needed
//  Backend handles frame buffering for LSTM mode
// ═══════════════════════════════════════════════════════════
async function sendPrediction(landmarks126) {
  if (state.predicting) return;   // skip frame if previous request still running
  state.predicting = true;
  try {
    const resp = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ landmarks: landmarks126 }),
    });
    if (!resp.ok) {
      console.warn(`[Predict] HTTP ${resp.status}`);
      return;
    }
    const text = await resp.text();
    // Guard against ngrok HTML interstitial
    if (text.startsWith("<")) {
      console.warn("[Predict] Got HTML instead of JSON — ngrok interstitial?");
      return;
    }
    const data = JSON.parse(text);

    // Track LSTM buffer state
    if (data.model_type === "lstm") {
      state.modelType   = "lstm";
      state.isBuffering = !!data.buffering;
      state.bufferCount = data.buffer_count || 0;
      state.bufferTotal = data.buffer_total || 20;
    }

    handlePrediction(data);
  } catch (err) {
    console.warn("[Predict] Error:", err.message);
  } finally {
    state.predicting = false;
  }
}

// ═══════════════════════════════════════════════════════════
//  PREDICTION HANDLER — lock-in, word building, UI updates
// ═══════════════════════════════════════════════════════════
function handlePrediction(data) {
  const label      = data.prediction || "";
  const confidence = data.confidence || 0;
  const mode       = data.mode || "demo";
  const buffering  = !!data.buffering;

  updateModeDisplay(mode);

  // LSTM buffering state — show progress while accumulating frames
  if (buffering && state.modelType === "lstm") {
    const pct = Math.round((state.bufferCount / state.bufferTotal) * 100);
    letterDisplay.textContent = "⏳";
    letterDisplay.style.fontSize = "";
    letterDisplay.style.color    = "var(--warning, #f59e0b)";
    confFill.style.width      = pct + "%";
    lockFill.style.width      = "0%";
    confPct.textContent       = pct + "%";
    confHint.textContent      = `Buffering: ${state.bufferCount}/${state.bufferTotal} frames`;
    lockBadge.classList.add("hidden");
    return;
  }

  const isWord     = WORD_GESTURE_CLASSES.has(label);
  const lockMs     = isWord ? CONFIG.WORD_LOCK_MS : CONFIG.LOCK_DURATION_MS;

  if (!label || confidence < CONFIG.MIN_CONFIDENCE) {
    // No confident prediction
    letterDisplay.textContent = "—";
    letterDisplay.style.fontSize = "";
    letterDisplay.style.color    = "";
    confFill.style.width      = "0%";
    lockFill.style.width      = "0%";
    confPct.textContent       = "0%";
    confHint.textContent      = "Hold a sign in front of the camera";
    state.lockStart           = null;
    state.lastLetter          = "";
    state.lockProgress        = 0;
    lockBadge.classList.add("hidden");
    return;
  }

  // Display label — word gestures get smaller font + different colour
  const displayLabel = label.replace(/_/g, ' ');
  letterDisplay.textContent   = displayLabel;
  letterDisplay.style.fontSize = isWord ? "clamp(1.5rem, 6vw, 2.8rem)" : "";
  letterDisplay.style.color    = isWord ? "#ffa733" : "";

  const pct = Math.round(confidence * 100);
  confFill.style.width  = pct + "%";
  confPct.textContent   = pct + "%";
  confHint.textContent  = `Detected: ${displayLabel} (${pct}% confidence)`;

  // Lock-in timer
  if (label !== state.lastLetter || confidence < CONFIG.LOCK_CONFIDENCE) {
    state.lastLetter  = label;
    state.lockStart   = confidence >= CONFIG.LOCK_CONFIDENCE ? performance.now() : null;
    state.lockProgress = 0;
    lockFill.style.width = "0%";
    lockBadge.classList.add("hidden");
    return;
  }

  if (!state.lockStart) {
    state.lockStart = performance.now();
  }

  const elapsed  = performance.now() - state.lockStart;
  const progress = Math.min(100, (elapsed / lockMs) * 100);
  lockFill.style.width = progress + "%";

  if (progress >= 100 && state.lockProgress < 100) {
    // Sign locked in!
    lockBadge.classList.remove("hidden");

    if (isWord) {
      // Word gesture: add as a whole word with spaces around it
      const trimmed = state.sentence.trimEnd();
      state.sentence = (trimmed ? trimmed + " " : "") + displayLabel + " ";
    } else {
      // Letter: append to current word
      state.sentence += label;
    }

    updateFormedDisplay();
    updateSuggestions();
    state.lockStart    = null;
    state.lockProgress = 100;

    // Visual flash — green for letter, orange for word
    letterDisplay.style.color = isWord ? "#ffa733" : "#10b981";
    setTimeout(() => {
      letterDisplay.style.color = isWord ? "#ffa733" : "";
    }, 400);
  }
  state.lockProgress = progress;
}

function updateModeDisplay(mode) {
  const isModel = mode === "model";
  const typeLabel = state.modelType === "lstm" ? "LSTM" : "Dense";
  modeChip.textContent  = isModel ? `AI ${typeLabel}` : "DEMO";
  modeChip.className    = "mode-chip " + (isModel ? "mode-ai" : "mode-demo");
  footerMode.textContent = `Mode: ${isModel ? `AI ${typeLabel}` : "Demo"}`;
}

// ═══════════════════════════════════════════════════════════
//  WORD / SENTENCE EDITOR
// ═══════════════════════════════════════════════════════════
function updateFormedDisplay() {
  if (!state.sentence) {
    formedDisplay.innerHTML = "<span class=\"formed-placeholder\">Your translated sentence will appear here…</span>";
    speakBtn.disabled   = true;
    downloadBtn.disabled = true;
  } else {
    formedDisplay.textContent = state.sentence;
    speakBtn.disabled   = false;
    downloadBtn.disabled = false;
  }
}

addSpaceBtn.addEventListener("click", () => {
  if (state.sentence && !state.sentence.endsWith(" ")) {
    state.sentence += " ";
    updateFormedDisplay();
    updateSuggestions();
  }
});

backspaceBtn.addEventListener("click", () => {
  state.sentence = state.sentence.slice(0, -1);
  updateFormedDisplay();
  updateSuggestions();
});

clearBtn.addEventListener("click", () => {
  if (state.sentence) {
    if (state.sentence.trim()) {
      addToHistory(state.sentence.trim());
    }
    state.sentence = "";
    updateFormedDisplay();
    updateSuggestions();
  }
});

// ═══════════════════════════════════════════════════════════
//  AUTOCOMPLETE SUGGESTIONS
// ═══════════════════════════════════════════════════════════
function updateSuggestions() {
  const words = state.sentence.trim().split(/\s+/);
  const cur   = words[words.length - 1] || "";
  if (cur.length < 2) {
    suggestions.classList.add("hidden");
    return;
  }
  const matches = WORD_DICT.filter(w => w.startsWith(cur) && w !== cur).slice(0, 5);
  if (!matches.length) {
    suggestions.classList.add("hidden");
    return;
  }
  suggestions.innerHTML = matches.map(w =>
    `<button class="suggestion-chip" onclick="applySuggestion('${w}')">${w}</button>`
  ).join("");
  suggestions.classList.remove("hidden");
}

window.applySuggestion = function(word) {
  const words    = state.sentence.trim().split(/\s+/);
  words[words.length - 1] = word;
  state.sentence = words.join(" ") + " ";
  updateFormedDisplay();
  updateSuggestions();
};

// ═══════════════════════════════════════════════════════════
//  TEXT-TO-SPEECH
// ═══════════════════════════════════════════════════════════
speakBtn.addEventListener("click", () => {
  if (!state.sentence.trim()) return;
  const utt = new SpeechSynthesisUtterance(state.sentence.trim());
  utt.lang  = "en-IN";
  utt.rate  = 0.9;
  window.speechSynthesis.speak(utt);
});

// ═══════════════════════════════════════════════════════════
//  DOWNLOAD
// ═══════════════════════════════════════════════════════════
downloadBtn.addEventListener("click", () => {
  if (!state.sentence.trim()) return;
  const blob = new Blob([state.sentence.trim()], { type: "text/plain" });
  const a    = Object.assign(document.createElement("a"), {
    href:     URL.createObjectURL(blob),
    download: "isl_translation.txt",
  });
  a.click();
  URL.revokeObjectURL(a.href);
});

// ═══════════════════════════════════════════════════════════
//  HISTORY
// ═══════════════════════════════════════════════════════════
function addToHistory(sentence) {
  state.history.unshift(sentence);
  if (state.history.length > 20) state.history.pop();
  renderHistory();
}

function renderHistory() {
  if (!state.history.length) {
    historyList.innerHTML = "<li class=\"history-empty\">No sentences yet — start translating!</li>";
    return;
  }
  historyList.innerHTML = state.history.map((s, i) =>
    `<li class="history-item">
      <span class="history-text">${s}</span>
      <button class="btn btn-ghost btn-sm" onclick="reuseHistory(${i})">Reuse</button>
    </li>`
  ).join("");
}

window.reuseHistory = function(i) {
  state.sentence = state.history[i] + " ";
  updateFormedDisplay();
  updateSuggestions();
};

clearHistBtn.addEventListener("click", () => {
  state.history = [];
  renderHistory();
});

// ═══════════════════════════════════════════════════════════
//  STATUS DOT
// ═══════════════════════════════════════════════════════════
function setStatus(type, label) {
  connectionStatus.textContent = label;
  statusDot.className = "status-dot " + type;
}

// ═══════════════════════════════════════════════════════════
//  INITIAL UI STATE
// ═══════════════════════════════════════════════════════════
updateFormedDisplay();
renderHistory();
