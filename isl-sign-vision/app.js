/* SignVision — ISL detector.
   Pipeline: MediaPipe Hands (21 landmarks × ≤2 hands) → wrist-centred,
   hand-size-normalised 127-vector → MLP exported in model.json.
   Feature extraction here MUST match train/extract.py exactly. */
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  accBadge: $("accBadge"), statAcc: $("statAcc"), statTrain: $("statTrain"), statClasses: $("statClasses"),
  demoLetter: $("demoLetter"),
  tabLive: $("tabLiveBtn"), tabUpload: $("tabUploadBtn"),
  livePane: $("livePane"), uploadPane: $("uploadPane"),
  videoWrap: $("videoWrap"), cam: $("cam"), liveCanvas: $("liveCanvas"),
  camPlaceholder: $("camPlaceholder"), liveStatus: $("liveStatus"),
  startCam: $("startCamBtn"), startCam2: $("startCamBtn2"), stopCam: $("stopCamBtn"), mirrorCheck: $("mirrorCheck"),
  imgWrap: $("imgWrap"), uploadImg: $("uploadImg"), uploadCanvas: $("uploadCanvas"),
  uploadPlaceholder: $("uploadPlaceholder"), fileInput: $("fileInput"),
  pick: $("pickBtn"), pick2: $("pickBtn2"), clearUpload: $("clearUploadBtn"), resetCrop: $("resetCropBtn"),
  modelNote: $("modelNote"),
  predLetter: $("predLetter"), predConf: $("predConf"), confBarFill: $("confBarFill"),
  predStatus: $("predStatus"), top3: $("top3"),
  sentence: $("sentence"), speak: $("speakBtn"), space: $("spaceBtn"), back: $("backBtn"),
  clearSentence: $("clearSentenceBtn"), addLetter: $("addLetterBtn"),
  alphaGrid: $("alphaGrid"), reportAcc: $("reportAcc"), reportAccNote: $("reportAccNote"), kvTable: $("kvTable"),
  toast: $("toast"),
};

const CONF_OK = 0.60;          // below this we warn instead of trusting
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17],
];

let model = null;              // {labels, layers, meta}
let landmarkerImage = null;    // MediaPipe Tasks HandLandmarker (IMAGE mode; fresh detection every frame, live + upload)
let mode = "live";             // "live" | "upload"
let camStream = null, camRunning = false, sendBusy = false, rafId = null;
let lastPrediction = null;     // {label, conf} of latest frame/image
let streakLabel = null, streakCount = 0, noHandFrames = 0;
let lastCommitted = null, lastCommitAt = 0;
let sentenceText = "";
let toastTimer = null;

function toast(msg, ms = 4200) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { els.toast.hidden = true; }, ms);
}

/* ---------- model loading ---------- */
async function loadModel() {
  try {
    const res = await fetch("model.json");
    if (!res.ok) throw new Error("model.json not found (HTTP " + res.status + ")");
    model = await res.json();
  } catch (e) {
    els.modelNote.classList.add("err");
    els.modelNote.textContent =
      "⚠️ Model failed to load (" + e.message + "). Serve this folder over http, e.g. " +
      "python3 -m http.server 8000 — opening index.html via file:// blocks the model fetch.";
    els.accBadge.textContent = "model: not loaded";
    return false;
  }
  const m = model.meta || {};
  const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(2) + "%" : "—");
  els.accBadge.textContent = "test accuracy " + pct(m.testAccuracy);
  els.statAcc.textContent = pct(m.testAccuracy);
  els.statTrain.textContent = m.nTrain ? m.nTrain.toLocaleString() : "—";
  els.statClasses.textContent = String(model.labels.length);
  els.reportAcc.textContent = pct(m.testAccuracy);
  els.reportAccNote.textContent =
    `on ${m.nTest?.toLocaleString() || "—"} held-out images the model never trained on`;
  els.kvTable.innerHTML = [
    ["Dataset images", m.nImages?.toLocaleString()],
    ["Usable (hand found)", m.nUsable?.toLocaleString()],
    ["Train / Test split", `${m.nTrain?.toLocaleString()} / ${m.nTest?.toLocaleString()}`],
    ["Dropped (no hand)", m.nDroppedNoHand?.toLocaleString()],
    ["Train accuracy", pct(m.trainAccuracy)],
    ["Augmented-test accuracy", pct(m.robustnessAugTestAccuracy)],
    ["Signs", `${m.classes} (A–Z, 1–9)`],
    ["Architecture", m.architecture],
    ["Features", m.features],
  ].filter(([, v]) => v !== undefined && v !== "undefined").map(
    ([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  const worst = (m.worstClasses || []).map(([l, r]) => `${l}: ${(r * 100).toFixed(1)}%`).join(" · ");
  if (worst) els.kvTable.insertAdjacentHTML("beforeend",
    `<tr><td>Weakest signs (recall)</td><td>${worst}</td></tr>`);
  els.modelNote.textContent =
    `Model ready: ${model.labels.length} signs · ${pct(m.testAccuracy)} held-out test accuracy · ` +
    `runs entirely in your browser.`;
  buildAlphabet();
  return true;
}

/* ---------- feature extraction (mirror of train/extract.py) ---------- */
function featsFromHands(handsLm) {
  const out = new Float32Array(127);
  const sorted = handsLm
    .filter((h) => h && h.length === 21)
    .slice()
    .sort((a, b) => a[0].x - b[0].x)          // by wrist x, left→right
    .slice(0, 2);
  sorted.forEach((h, i) => {
    const w = h[0];
    const pts = h.map((p) => [p.x - w.x, p.y - w.y, p.z - w.z]);
    const m9 = pts[9];
    const scale = Math.sqrt(m9[0] ** 2 + m9[1] ** 2 + m9[2] ** 2) || 1;
    pts.forEach((p, j) => {
      out[i * 63 + j * 3] = p[0] / scale;
      out[i * 63 + j * 3 + 1] = p[1] / scale;
      out[i * 63 + j * 3 + 2] = p[2] / scale;
    });
    if (i === 1) out[126] = 1;
  });
  return out;
}

/* ---------- MLP forward pass ---------- */
function predict(x) {
  let a = x;
  for (const layer of model.layers) {
    const W = layer.weights, b = layer.bias, nIn = W.length, nOut = b.length;
    const y = new Float32Array(nOut);
    for (let j = 0; j < nIn; j++) {
      const aj = a[j]; if (!aj) continue;
      const row = W[j];
      for (let k = 0; k < nOut; k++) y[k] += aj * row[k];
    }
    for (let k = 0; k < nOut; k++) y[k] += b[k];
    if (layer.activation === "relu") {
      for (let k = 0; k < nOut; k++) if (y[k] < 0) y[k] = 0;
      a = y;
    } else { // softmax
      let mx = -Infinity; for (const v of y) mx = Math.max(mx, v);
      let sum = 0; a = y.map((v) => { const e = Math.exp(v - mx); sum += e; return e; });
      for (let k = 0; k < a.length; k++) a[k] /= sum;
    }
  }
  return a;
}

function topK(probs, k = 3) {
  return [...probs.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, k)
    .map(([i, p]) => ({ label: model.labels[i], prob: p }));
}

/* ---------- drawing landmarks ---------- */
function drawHands(canvas, handsLm, w, h) {
  const ctx = canvas.getContext("2d");
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.clearRect(0, 0, w, h);
  const lw = Math.max(2, w / 300);
  for (const hand of handsLm) {
    if (!hand || hand.length !== 21) continue;
    ctx.strokeStyle = "#ffb020"; ctx.lineWidth = lw; ctx.lineCap = "round";
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(hand[a].x * w, hand[a].y * h);
      ctx.lineTo(hand[b].x * w, hand[b].y * h);
      ctx.stroke();
    }
    for (const p of hand) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, lw * 1.7, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff"; ctx.fill();
      ctx.lineWidth = lw * 0.9; ctx.strokeStyle = "#5b3df5"; ctx.stroke();
    }
  }
}

/* ---------- result UI ---------- */
function showPrediction(probs) {
  const [t1, t2, t3] = topK(probs, 3);
  lastPrediction = t1;
  els.predLetter.textContent = t1.label;
  els.predLetter.classList.toggle("low", t1.prob < CONF_OK);
  els.predConf.textContent = Math.round(t1.prob * 100) + "%";
  els.confBarFill.style.width = (t1.prob * 100).toFixed(1) + "%";
  els.confBarFill.style.background = t1.prob >= CONF_OK ? "var(--green)" : "var(--saffron)";
  els.top3.innerHTML = [t1, t2, t3].map((t) =>
    `<li><span>${t.label}</span><b>${Math.round(t.prob * 100)}%</b></li>`).join("");
  els.addLetter.disabled = false;
  return t1;
}

function setStatus(el, msg) { el.textContent = msg; }

/* ---------- sentence builder ---------- */
function renderSentence() {
  if (sentenceText) els.sentence.textContent = sentenceText;
  else els.sentence.innerHTML = '<span class="sentence-empty">Your signed message will appear here…</span>';
  const has = sentenceText.trim().length > 0;
  els.speak.disabled = els.space.disabled = els.back.disabled = els.clearSentence.disabled = !has;
}
function appendLetter(letter) {
  sentenceText += letter;
  renderSentence();
  els.predStatus.textContent = `Locked in “${letter}” → “${sentenceText}”`;
}
els.space.addEventListener("click", () => { sentenceText += " "; renderSentence(); });
els.back.addEventListener("click", () => { sentenceText = sentenceText.slice(0, -1); renderSentence(); });
els.clearSentence.addEventListener("click", () => { sentenceText = ""; renderSentence(); });
els.addLetter.addEventListener("click", () => {
  if (lastPrediction) appendLetter(lastPrediction.label);
});
els.speak.addEventListener("click", () => {
  if (!sentenceText.trim() || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(sentenceText.trim());
  u.lang = "en-IN"; u.rate = 0.95;
  const v = speechSynthesis.getVoices().find((v) => v.lang && v.lang.startsWith("en-IN"))
         || speechSynthesis.getVoices().find((v) => v.lang && v.lang.startsWith("en"));
  if (v) u.voice = v;
  speechSynthesis.speak(u);
});
if ("speechSynthesis" in window) speechSynthesis.getVoices();

/* ---------- MediaPipe results handling ---------- */
function processResults(results) {
  const isLive = mode === "live";
  const canvas = isLive ? els.liveCanvas : els.uploadCanvas;
  const w = isLive ? els.cam.videoWidth : els.uploadImg.naturalWidth;
  const h = isLive ? els.cam.videoHeight : els.uploadImg.naturalHeight;
  const handsLm = results.landmarks || [];

  if (w && h) drawHands(canvas, handsLm, w, h);
  else canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);

  if (!model) return;
  if (!handsLm.length) {
    noHandFrames++;
    streakLabel = null; streakCount = 0;
    if (noHandFrames === 1) {
      els.predLetter.textContent = "—";
      els.predLetter.classList.remove("low");
      els.predConf.textContent = "—";
      els.confBarFill.style.width = "0%";
      setStatus(els.predStatus, isLive
        ? "No hand found — bring your hand closer (fill half the frame), palm to camera, well lit."
        : "No hand found in this photo. Whole alphabet charts are too small for the tracker — tap ONE symbol to zoom into it, or upload a photo of a single hand filling the frame.");
      setStatus(els.liveStatus, "No hand detected");
    }
    if (noHandFrames > 18) lastCommitted = null;   // hand lowered → next sign is new
    return;
  }
  noHandFrames = 0;
  setStatus(els.liveStatus, handsLm.length >= 2 ? "2 hands tracked" : "1 hand tracked");

  const probs = predict(featsFromHands(handsLm));
  const top = showPrediction(probs);

  if (!isLive) {
    setStatus(els.predStatus, top.prob >= CONF_OK
      ? `Image prediction: ${top.label} (${Math.round(top.prob * 100)}%) — press “Add current letter” to include it.`
      : `Low confidence (${Math.round(top.prob * 100)}%) — try a clearer, front-facing palm photo.`);
    return;
  }

  // live temporal voting: same letter, confident, ~12 consecutive frames
  if (top.prob >= CONF_OK) {
    if (top.label === streakLabel) streakCount++;
    else { streakLabel = top.label; streakCount = 1; }
    if (streakCount === 1)
      setStatus(els.predStatus, `Reading “${top.label}”… hold steady`);
    if (streakCount >= 12) {
      const now = performance.now();
      if (top.label !== lastCommitted || now - lastCommitAt > 1600) {
        lastCommitted = top.label; lastCommitAt = now;
        appendLetter(top.label);
        toast(`🔒 ${top.label}  added`);
      } else {
        setStatus(els.predStatus, `“${top.label}” — lower your hand, then sign again to repeat the letter.`);
      }
      streakCount = 0; streakLabel = null;
    }
  } else {
    streakLabel = null; streakCount = 0;
    setStatus(els.predStatus,
      `Unsure (${Math.round(top.prob * 100)}%) — straighten fingers, palm flat to camera, hold steady.`);
  }
}

/* ---------- MediaPipe init ----------
   Uses the Tasks HandLandmarker with the SAME model file used for training
   (hand_landmarker.task, served next to this page). The legacy @mediapipe/hands
   JS model produced measurably different landmarks (3/5 vs 5/5 on test photos),
   which would silently degrade accuracy — don't swap it back. */
async function initHandTracking() {
  try {
    const vision = await import(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
    const fileset = await vision.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    const base = {
      modelAssetPath: "hand_landmarker.task",
      delegate: "CPU",
    };
    const common = {
      baseOptions: base, numHands: 2,
      minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3,
    };
    // IMAGE mode for both live and upload: a fresh palm detection on every
    // frame matches how the training landmarks were extracted. (VIDEO-mode
    // tracking can coast on stale ROIs and drift during fast hand moves.)
    landmarkerImage = await vision.HandLandmarker.createFromOptions(fileset,
      { ...common, runningMode: "IMAGE" });
    return true;
  } catch (e) {
    els.modelNote.classList.add("err");
    els.modelNote.textContent =
      "⚠️ Hand tracker failed to load (" + (e?.message || e) +
      "). Check your internet connection (MediaPipe CDN) and reload.";
    return false;
  }
}

/* ---------- live camera ---------- */
async function startCamera() {
  if (!model || !landmarkerImage) { toast("Model/hand tracker still loading — try again in a moment."); return; }
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("Camera needs a secure context: open this page via http://localhost or HTTPS.", 6000);
    setStatus(els.liveStatus, "Camera unavailable (needs localhost/HTTPS)");
    return;
  }
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 960 }, facingMode: "user" },
      audio: false,
    });
  } catch (e) {
    toast("Camera permission denied or no camera found. Allow camera access and retry — or use Upload Image.", 6000);
    setStatus(els.liveStatus, "Camera blocked");
    return;
  }
  els.cam.srcObject = camStream;
  await els.cam.play().catch(() => {});
  if (els.cam.videoWidth && els.cam.videoHeight)
    els.videoWrap.style.aspectRatio = `${els.cam.videoWidth} / ${els.cam.videoHeight}`;
  camRunning = true;
  els.camPlaceholder.style.display = "none";
  els.startCam.disabled = els.startCam2.disabled = true;
  els.stopCam.disabled = false;
  setStatus(els.liveStatus, "Camera on — show a sign");
  setStatus(els.predStatus, "Camera on. Sign a letter and hold it steady for a second.");
  const loop = () => {
    if (!camRunning) return;
    if (!sendBusy && els.cam.readyState >= 2 && mode === "live" && landmarkerImage) {
      sendBusy = true;
      try { processResults(landmarkerImage.detect(els.cam)); }
      catch (e) { /* transient frame errors are fine */ }
      sendBusy = false;
    }
    rafId = requestAnimationFrame(loop);
  };
  loop();
}

function stopCamera() {
  camRunning = false;
  if (rafId) cancelAnimationFrame(rafId);
  camStream?.getTracks().forEach((t) => t.stop());
  camStream = null;
  els.cam.srcObject = null;
  els.videoWrap.style.aspectRatio = "";
  els.camPlaceholder.style.display = "";
  els.startCam.disabled = els.startCam2.disabled = false;
  els.stopCam.disabled = true;
  setStatus(els.liveStatus, "Camera off");
  streakLabel = null; streakCount = 0;
}
els.startCam.addEventListener("click", startCamera);
els.startCam2.addEventListener("click", startCamera);
els.stopCam.addEventListener("click", stopCamera);
els.mirrorCheck.addEventListener("change", (e) => {
  els.cam.closest(".mirror").classList.toggle("nomirror", !e.target.checked);
});

/* ---------- image upload (with tap-to-zoom crop for chart photos) ---------- */
let uploadFullImg = null;      // HTMLImageElement of the full uploaded photo
let uploadRect = null;         // {x,y,w,h} region (original px) currently shown

function detectUpload() {
  setStatus(els.predStatus, "Analysing image…");
  try { processResults(landmarkerImage.detect(els.uploadImg)); }
  catch (e) { toast("Could not analyse that image — try a clearer photo."); }
}
function handleImageFile(file) {
  if (!file || !file.type.startsWith("image/")) { toast("Please choose an image file."); return; }
  if (!landmarkerImage) { toast("Hand tracker still loading — try again in a moment."); return; }
  const url = URL.createObjectURL(file);
  els.resetCrop.hidden = true;
  const probe = new Image();
  probe.onload = () => {
    uploadFullImg = probe;
    uploadRect = { x: 0, y: 0, w: probe.naturalWidth, h: probe.naturalHeight };
    els.uploadImg.onload = () => {
      els.uploadPlaceholder.style.display = "none";
      els.uploadImg.hidden = false;
      els.clearUpload.disabled = false;
      els.imgWrap.style.aspectRatio =
        `${els.uploadImg.naturalWidth} / ${els.uploadImg.naturalHeight}`;
      detectUpload();
    };
    els.uploadImg.onerror = () => toast("Could not read that image file.");
    els.uploadImg.src = url;
  };
  probe.onerror = () => toast("Could not read that image file.");
  probe.src = url;
}
/* Tap a symbol in the photo (e.g. one cell of an alphabet chart) to crop a
   window around it and detect just that single hand — whole charts contain
   dozens of tiny hands, which the palm detector cannot resolve. */
els.uploadImg.addEventListener("click", (e) => {
  if (!uploadFullImg || !uploadRect || !landmarkerImage) return;
  const r = els.uploadImg.getBoundingClientRect();
  const fx = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  const fy = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
  const W = uploadFullImg.naturalWidth, H = uploadFullImg.naturalHeight;
  const cx = uploadRect.x + fx * uploadRect.w, cy = uploadRect.y + fy * uploadRect.h;
  const side = Math.min(W, H, Math.max(80, Math.round(0.38 * Math.min(W, H))));
  const x = Math.min(Math.max(0, Math.round(cx - side / 2)), W - side);
  const y = Math.min(Math.max(0, Math.round(cy - side / 2)), H - side);
  const crop = document.createElement("canvas");
  crop.width = crop.height = 512;
  crop.getContext("2d").drawImage(uploadFullImg, x, y, side, side, 0, 0, 512, 512);
  uploadRect = { x, y, w: side, h: side };
  els.resetCrop.hidden = false;
  els.uploadImg.src = crop.toDataURL("image/png");   // onload → detectUpload()
  toast("Zoomed into tapped symbol — tap another spot to move, or “Full image” to reset.");
});
els.resetCrop.addEventListener("click", () => {
  if (!uploadFullImg) return;
  uploadRect = { x: 0, y: 0, w: uploadFullImg.naturalWidth, h: uploadFullImg.naturalHeight };
  els.resetCrop.hidden = true;
  els.uploadImg.src = uploadFullImg.src;
});
els.pick.addEventListener("click", () => els.fileInput.click());
els.pick2.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (e) => handleImageFile(e.target.files[0]));
els.clearUpload.addEventListener("click", () => {
  els.uploadImg.hidden = true;
  els.uploadImg.removeAttribute("src");
  uploadFullImg = null; uploadRect = null;
  els.resetCrop.hidden = true;
  els.imgWrap.style.aspectRatio = "";
  els.uploadPlaceholder.style.display = "";
  els.clearUpload.disabled = true;
  els.uploadCanvas.getContext("2d").clearRect(0, 0, els.uploadCanvas.width, els.uploadCanvas.height);
  els.fileInput.value = "";
});
["dragover", "dragleave", "drop"].forEach((ev) =>
  els.imgWrap.addEventListener(ev, (e) => {
    e.preventDefault();
    els.imgWrap.style.outline = ev === "dragover" ? "3px dashed var(--brand)" : "";
    if (ev === "drop") handleImageFile(e.dataTransfer.files[0]);
  }));
window.addEventListener("paste", (e) => {
  if (mode !== "upload") return;
  const f = [...(e.clipboardData?.files || [])][0];
  if (f) handleImageFile(f);
});

/* ---------- tabs ---------- */
function setMode(m) {
  mode = m;
  els.tabLive.classList.toggle("active", m === "live");
  els.tabUpload.classList.toggle("active", m === "upload");
  els.livePane.hidden = m !== "live";
  els.uploadPane.hidden = m !== "upload";
  if (m === "upload" && camRunning) stopCamera();
  streakLabel = null; streakCount = 0;
}
els.tabLive.addEventListener("click", () => setMode("live"));
els.tabUpload.addEventListener("click", () => setMode("upload"));

/* ---------- alphabet grid ---------- */
let targetTile = null;
function buildAlphabet() {
  els.alphaGrid.innerHTML = "";
  model.labels.forEach((lab) => {
    const b = document.createElement("button");
    b.className = "alpha-tile";
    b.innerHTML = `<b>${lab}</b><span>${/[A-Z]/.test(lab) ? "letter" : "number"}</span>`;
    b.addEventListener("click", () => {
      targetTile?.classList.remove("sel");
      targetTile = b; b.classList.add("sel");
      els.predStatus.textContent = `Target sign: ${lab} — now sign “${lab}” in Live mode or upload its photo.`;
      document.getElementById("detector").scrollIntoView({ behavior: "smooth" });
    });
    els.alphaGrid.appendChild(b);
  });
}

/* ---------- boot ---------- */
(async () => {
  renderSentence();
  const ok = await loadModel();
  if (ok) initHandTracking();
  if (!window.isSecureContext && location.hostname !== "localhost") {
    els.modelNote.classList.add("err");
    els.modelNote.textContent += " ⚠️ Camera requires HTTPS or http://localhost.";
  }
})();
