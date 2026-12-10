import {
  FilesetResolver,
  FaceLandmarker,
  ObjectDetector
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// === DOM Elements ===
const video = document.getElementById("webcam");
const canvas = document.getElementById("arCanvas");
const ctx = canvas.getContext("2d");

const viewportCard = document.getElementById("viewportCard");
const overlayState = document.getElementById("overlayState");
const loadingSpinner = document.getElementById("loadingSpinner");
const overlayText = document.getElementById("overlayText");

const cameraBtn = document.getElementById("cameraBtn");
const muteBtn = document.getElementById("muteBtn");

const statusPill = document.getElementById("statusPill");
const statusLabel = document.getElementById("statusLabel");
const eyeMetric = document.getElementById("eyeMetric");
const poseMetric = document.getElementById("poseMetric");

const alertBanner = document.getElementById("alertBanner");
const alertTitle = document.getElementById("alertTitle");
const alertDesc = document.getElementById("alertDesc");

const timerDisplay = document.getElementById("timerDisplay");
const timerStateBadge = document.getElementById("timerStateBadge");
const startTimerBtn = document.getElementById("startTimerBtn");
const pauseTimerBtn = document.getElementById("pauseTimerBtn");
const resetTimerBtn = document.getElementById("resetTimerBtn");
const presetBtns = document.querySelectorAll(".preset-btn");
const customMinutesInput = document.getElementById("customMinutes");
const setCustomBtn = document.getElementById("setCustomBtn");

const statFocusTime = document.getElementById("statFocusTime");
const statDistractions = document.getElementById("statDistractions");
const statScore = document.getElementById("statScore");

// === App State ===
let faceLandmarker = null;
let objectDetector = null;
let isCameraRunning = false;
let lastVideoTime = -1;
let lastObjectDetectTime = 0;
let cachedPhoneDetections = [];

// Thresholds (dalam milidetik)
const SLEEP_THRESHOLD_MS = 3000;      // Mata merem > 3 detik
const UNFOCUSED_THRESHOLD_MS = 4000;  // Nengok / hilang > 4 detik
const BLINK_SCORE_LIMIT = 0.55;

let eyeClosedStart = null;
let unfocusedStart = null;
let activeViolation = null; // null | "SLEEP" | "UNFOCUSED" | "PHONE"

// Timer & Stats State
let targetSeconds = 25 * 60;
let remainingSeconds = targetSeconds;
let isSessionActive = false;
let isManualPaused = false;
let totalFocusedSeconds = 0;
let totalSessionSeconds = 0;
let distractionCount = 0;
let timerInterval = null;

// Audio Alarm State
let audioCtx = null;
let isMuted = false;
let lastBeepTime = 0;

// === Web Audio API Alarm ===
function playAlarmBeep() {
  if (isMuted) return;
  const now = performance.now();
  if (now - lastBeepTime < 1200) return; // Interval bip 1.2 detik
  lastBeepTime = now;

  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === "suspended") audioCtx.resume();

  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "triangle";
  osc.frequency.setValueAtTime(780, audioCtx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(520, audioCtx.currentTime + 0.25);

  gain.gain.setValueAtTime(0.18, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.28);

  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.28);
}

// === Inisialisasi Model AI MediaPipe ===
async function initModels() {
  overlayState.classList.remove("hidden");
  loadingSpinner.classList.remove("hidden");
  overlayText.innerHTML = "Memuat model AI <strong>FaceLandmarker</strong> & <strong>ObjectDetector</strong>...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU"
    },
    outputFaceBlendshapes: true,
    runningMode: "VIDEO",
    numFaces: 1
  });

  objectDetector = await ObjectDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
      delegate: "GPU"
    },
    scoreThreshold: 0.45,
    runningMode: "VIDEO"
  });
}

// === Kontrol Kamera ===
async function startCamera() {
  cameraBtn.disabled = true;
  try {
    if (!faceLandmarker || !objectDetector) {
      await initModels();
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: "user" },
      audio: false
    });

    video.srcObject = stream;
    video.addEventListener("loadeddata", () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      isCameraRunning = true;
      overlayState.classList.add("hidden");
      cameraBtn.textContent = "Kamera Aktif ✓";
      startTimerBtn.disabled = false;
      requestAnimationFrame(detectLoop);
    });
  } catch (err) {
    console.error(err);
    loadingSpinner.classList.add("hidden");
    overlayText.innerHTML = `Gagal mengakses kamera/AI.<br><small>${err.message}</small>`;
    cameraBtn.disabled = false;
  }
}

// === Helper: Cek Orientasi Wajah Sederhana ===
function isLookingAway(landmarks) {
  // Titik kunci: hidung (1), pipi kiri (234), pipi kanan (454), dahi (10), dagu (152)
  const nose = landmarks[1];
  const leftEdge = landmarks[234];
  const rightEdge = landmarks[454];
  const forehead = landmarks[10];
  const chin = landmarks[152];

  const faceWidth = Math.abs(rightEdge.x - leftEdge.x);
  const faceHeight = Math.abs(chin.y - forehead.y);
  if (faceWidth < 0.05 || faceHeight < 0.05) return true;

  // Rasio horizontal hidung terhadap lebar wajah (normal ~0.5)
  const yawRatio = (nose.x - leftEdge.x) / faceWidth;
  // Rasio vertikal hidung terhadap tinggi wajah (menunduk tajam > 0.72)
  const pitchRatio = (nose.y - forehead.y) / faceHeight;

  return yawRatio < 0.28 || yawRatio > 0.72 || pitchRatio > 0.74 || pitchRatio < 0.30;
}

// === Helper: Gambar AR Reticle di Wajah ===
function drawFaceReticle(landmarks, color) {
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const pt of landmarks) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }

  // Flip X agar selaras dengan video yang di-mirror
  const x = (1 - maxX) * canvas.width;
  const y = minY * canvas.height;
  const w = (maxX - minX) * canvas.width;
  const h = (maxY - minY) * canvas.height;
  const pad = 16;

  const rx = x - pad;
  const ry = y - pad;
  const rw = w + pad * 2;
  const rh = h + pad * 2;
  const corner = 24;

  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.beginPath();

  // Kiri Atas
  ctx.moveTo(rx, ry + corner);
  ctx.lineTo(rx, ry);
  ctx.lineTo(rx + corner, ry);

  // Kanan Atas
  ctx.moveTo(rx + rw - corner, ry);
  ctx.lineTo(rx + rw, ry);
  ctx.lineTo(rx + rw, ry + corner);

  // Kanan Bawah
  ctx.moveTo(rx + rw, ry + rh - corner);
  ctx.lineTo(rx + rw, ry + rh);
  ctx.lineTo(rx + rw - corner, ry + rh);

  // Kiri Bawah
  ctx.moveTo(rx + corner, ry + rh);
  ctx.lineTo(rx, ry + rh);
  ctx.lineTo(rx, ry + rh - corner);

  ctx.stroke();
}

// === Helper: Gambar Bounding Box HP ===
function drawPhoneBoxes(detections) {
  for (const det of detections) {
    const box = det.boundingBox;
    // Flip X agar cocok dengan video mirror
    const mirroredX = canvas.width - (box.originX + box.width);

    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 3;
    ctx.strokeRect(mirroredX, box.originY, box.width, box.height);

    ctx.fillStyle = "rgba(239, 68, 68, 0.85)";
    const label = `CELL PHONE ${Math.round(det.categories[0].score * 100)}%`;
    ctx.font = "600 14px Poppins, sans-serif";
    const textW = ctx.measureText(label).width;
    ctx.fillRect(mirroredX, box.originY - 26, textW + 14, 24);

    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, mirroredX + 7, box.originY - 9);
  }
}

// === Update UI Status & Pelanggaran ===
function updateViolationUI(newViolation, hudColor) {
  if (newViolation && activeViolation !== newViolation && isSessionActive && !isManualPaused) {
    distractionCount++;
    statDistractions.textContent = distractionCount;
  }
  activeViolation = newViolation;

  statusPill.className = "status-pill";
  if (newViolation === "PHONE") {
    statusPill.classList.add("danger");
    statusLabel.textContent = "MAIN HP TERDETEKSI";
    alertTitle.textContent = "MAIN HP TERDETEKSI!";
    alertDesc.textContent = "Letakkan ponselmu dulu. Timer dihentikan sementara.";
    alertBanner.classList.remove("hidden");
    viewportCard.classList.add("danger-flash");
    if (isSessionActive && !isManualPaused) playAlarmBeep();
  } else if (newViolation === "SLEEP") {
    statusPill.classList.add("danger");
    statusLabel.textContent = "KETIDURAN";
    alertTitle.textContent = "HEI, BANGUN!";
    alertDesc.textContent = "Matamu tertutup lebih dari 3 detik. Cuci muka sebentar yuk!";
    alertBanner.classList.remove("hidden");
    viewportCard.classList.add("danger-flash");
    if (isSessionActive && !isManualPaused) playAlarmBeep();
  } else if (newViolation === "UNFOCUSED") {
    statusPill.classList.add("danger");
    statusLabel.textContent = "TIDAK FOKUS";
    alertTitle.textContent = "KAMU TIDAK FOKUS!";
    alertDesc.textContent = "Wajah tidak menghadap layar lebih dari 4 detik.";
    alertBanner.classList.remove("hidden");
    viewportCard.classList.add("danger-flash");
    if (isSessionActive && !isManualPaused) playAlarmBeep();
  } else if (hudColor === "#facc15") {
    statusPill.classList.add("warning");
    statusLabel.textContent = "PERINGATAN";
    alertBanner.classList.add("hidden");
    viewportCard.classList.remove("danger-flash");
  } else {
    statusPill.classList.add("focus");
    statusLabel.textContent = "FOKUS TERKUNCI";
    alertBanner.classList.add("hidden");
    viewportCard.classList.remove("danger-flash");
  }
}

// === Main Loop Deteksi Real-Time ===
function detectLoop() {
  if (!isCameraRunning) return;

  const now = performance.now();
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 1. Deteksi Wajah & Mata (setiap frame)
    const faceResult = faceLandmarker.detectForVideo(video, now);

    // 2. Deteksi Objek HP (dibatasi tiap ~350ms agar ringan)
    if (now - lastObjectDetectTime > 350) {
      lastObjectDetectTime = now;
      const objResult = objectDetector.detectForVideo(video, now);
      cachedPhoneDetections = objResult.detections.filter((d) =>
        d.categories.some((c) => c.categoryName === "cell phone")
      );
    }

    let violation = null;
    let hudColor = "#22d3ee"; // Cyan default (fokus)
    const hasPhone = cachedPhoneDetections.length > 0;

    if (hasPhone) {
      drawPhoneBoxes(cachedPhoneDetections);
    }

    if (faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
      const landmarks = faceResult.faceLandmarks[0];
      const blendshapes = faceResult.faceBlendshapes?.[0]?.categories || [];

      const blinkLeft = blendshapes.find((c) => c.categoryName === "eyeBlinkLeft")?.score || 0;
      const blinkRight = blendshapes.find((c) => c.categoryName === "eyeBlinkRight")?.score || 0;
      const avgBlink = (blinkLeft + blinkRight) / 2;

      const eyesClosed = avgBlink > BLINK_SCORE_LIMIT;
      const lookingAway = isLookingAway(landmarks);

      eyeMetric.textContent = eyesClosed ? "Mata: Tertutup" : "Mata: Terbuka";
      poseMetric.textContent = lookingAway ? "Fokus: Menoleh" : "Fokus: Ke Layar";

      // Cek Ketiduran
      if (eyesClosed) {
        if (!eyeClosedStart) eyeClosedStart = now;
        const closedDuration = now - eyeClosedStart;
        if (closedDuration >= SLEEP_THRESHOLD_MS) {
          violation = "SLEEP";
          hudColor = "#ef4444";
        } else if (closedDuration >= 1200) {
          hudColor = "#facc15";
        }
      } else {
        eyeClosedStart = null;
      }

      // Cek Arah Pandangan
      if (lookingAway) {
        if (!unfocusedStart) unfocusedStart = now;
        const awayDuration = now - unfocusedStart;
        if (awayDuration >= UNFOCUSED_THRESHOLD_MS && !violation) {
          violation = "UNFOCUSED";
          hudColor = "#ef4444";
        } else if (awayDuration >= 1500 && hudColor !== "#ef4444") {
          hudColor = "#facc15";
        }
      } else {
        unfocusedStart = null;
      }

      if (hasPhone) {
        violation = "PHONE";
        hudColor = "#ef4444";
      }

      drawFaceReticle(landmarks, hudColor);
    } else {
      // Wajah tidak terlihat di kamera
      eyeClosedStart = null;
      eyeMetric.textContent = "Mata: --";
      poseMetric.textContent = "Fokus: Wajah Hilang";

      if (!unfocusedStart) unfocusedStart = now;
      const missingDuration = now - unfocusedStart;
      if (hasPhone) {
        violation = "PHONE";
        hudColor = "#ef4444";
      } else if (missingDuration >= UNFOCUSED_THRESHOLD_MS) {
        violation = "UNFOCUSED";
        hudColor = "#ef4444";
      } else if (missingDuration >= 1200) {
        hudColor = "#facc15";
      }
    }

    updateViolationUI(violation, hudColor);
  }

  requestAnimationFrame(detectLoop);
}

// === Timer & Statistik ===
function formatTime(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function updateStatsUI() {
  statFocusTime.textContent = formatTime(totalFocusedSeconds);
  const score =
    totalSessionSeconds === 0
      ? 100
      : Math.max(0, Math.round((totalFocusedSeconds / totalSessionSeconds) * 100));
  statScore.textContent = `${score}%`;
}

function startTimer() {
  if (isSessionActive && !isManualPaused) return;
  isSessionActive = true;
  isManualPaused = false;
  startTimerBtn.disabled = true;
  pauseTimerBtn.disabled = false;

  if (!timerInterval) {
    timerInterval = setInterval(() => {
      if (!isSessionActive || isManualPaused) return;

      totalSessionSeconds++;

      if (activeViolation) {
        timerStateBadge.textContent = "AUTO-PAUSE";
        timerStateBadge.style.color = "#ef4444";
      } else {
        timerStateBadge.textContent = "BERJALAN";
        timerStateBadge.style.color = "#22d3ee";
        totalFocusedSeconds++;
        remainingSeconds--;
        timerDisplay.textContent = formatTime(remainingSeconds);

        if (remainingSeconds <= 0) {
          clearInterval(timerInterval);
          timerInterval = null;
          isSessionActive = false;
          timerStateBadge.textContent = "SELESAI 🎉";
          startTimerBtn.disabled = false;
          pauseTimerBtn.disabled = true;
          alert("Sesi belajar selesai! Kerja bagus!");
        }
      }
      updateStatsUI();
    }, 1000);
  }
}

function pauseTimer() {
  isManualPaused = true;
  timerStateBadge.textContent = "DIJEDA";
  timerStateBadge.style.color = "#facc15";
  startTimerBtn.disabled = false;
  pauseTimerBtn.disabled = true;
}

function resetTimer() {
  clearInterval(timerInterval);
  timerInterval = null;
  isSessionActive = false;
  isManualPaused = false;
  remainingSeconds = targetSeconds;
  totalFocusedSeconds = 0;
  totalSessionSeconds = 0;
  distractionCount = 0;

  timerDisplay.textContent = formatTime(remainingSeconds);
  timerStateBadge.textContent = "SIAP";
  timerStateBadge.style.color = "#22d3ee";
  statDistractions.textContent = "0";
  updateStatsUI();

  startTimerBtn.disabled = !isCameraRunning;
  pauseTimerBtn.disabled = true;
}

// === Event Listeners ===
cameraBtn.addEventListener("click", startCamera);

muteBtn.addEventListener("click", () => {
  isMuted = !isMuted;
  muteBtn.textContent = isMuted ? "🔇 Alarm Mati" : "🔊 Alarm Aktif";
});

startTimerBtn.addEventListener("click", startTimer);
pauseTimerBtn.addEventListener("click", pauseTimer);
resetTimerBtn.addEventListener("click", resetTimer);

presetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    presetBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    targetSeconds = parseInt(btn.dataset.minutes, 10) * 60;
    resetTimer();
  });
});

setCustomBtn.addEventListener("click", () => {
  const val = parseInt(customMinutesInput.value, 10);
  if (val >= 1 && val <= 180) {
    presetBtns.forEach((b) => b.classList.remove("active"));
    targetSeconds = val * 60;
    resetTimer();
  }
});