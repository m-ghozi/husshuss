const visionBase = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304";
const pythonBase = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
const model = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

const camera = document.querySelector("#camera");
const closeMode = document.querySelector("#close-mode");
const stage = document.querySelector(".stage");
const framingTip = document.querySelector("#framing-tip");
const video = document.querySelector("video");
const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const status = document.querySelector("#status");
const feedback = document.querySelector("#feedback");
const fullCount = document.querySelector("#dabs");
const halfCount = document.querySelector("#halves");
const bestSpeed = document.querySelector("#best");
const meter = document.querySelector("#speed");
const speedValue = document.querySelector("#speed-value");

const wrist = { Left: 15, Right: 16 };
const colors = ["#ffc94a", "#a1ffbc", "#ff827f", "#dcadff", "#80d8ff"];
let stream, frame, runtime, audio, sounds, session, cameraRequest;
let pops = [];

function updateMode() {
  stage.classList.toggle("far-mode", !closeMode.checked);
  framingTip.textContent = closeMode.checked
    ? "Untuk dab, sapukan satu tangan ke depan wajah. Untuk half dab, sapukan kedua tangan ke arah yang sama."
    : "Pastikan kepala, bahu, dan kedua lengan terlihat.";
  meter.low = closeMode.checked ? 2 : 3;
}

closeMode.checked = matchMedia("(pointer: coarse), (max-width: 38rem)").matches;
closeMode.addEventListener("change", updateMode);
updateMode();

video.addEventListener("resize", () => {
  const { videoWidth, videoHeight } = video;
  if (videoWidth && videoHeight) {
    stage.style.setProperty("--camera-ratio", videoWidth / videoHeight);
    canvas.width = videoWidth;
    canvas.height = videoHeight;
  }
});

function inFrame(point) {
  return point && point.x >= 0 && point.x < 1 && point.y >= 0 && point.y < 1;
}

async function loadDetector() {
  const [{ loadPyodide }, source] = await Promise.all([
    import(pythonBase + "pyodide.mjs"),
    fetch("./dabs.py").then(response => {
      if (!response.ok) throw new Error("Aturan deteksi gagal dimuat.");
      return response.text();
    }),
  ]);
  const python = await loadPyodide({ indexURL: pythonBase });
  await python.loadPackage("numpy");
  python.FS.writeFile("/home/pyodide/dabs.py", source);
  python.runPython(`
import json
from dabs import DabDetector

def make_detector(close):
    detector = DabDetector(2.0, 1.5, close=True) if close else DabDetector()

    def update(landmarks, width, height, now):
        items = json.loads(landmarks)
        points = [(p["x"] * width, p["y"] * height) for p in items]
        visibility = [
            p["visibility"] if not close or (0 <= p["x"] < 1 and 0 <= p["y"] < 1) else 0.0
            for p in items
        ]
        event = detector.update(points or None, visibility or None, now)
        return json.dumps({
            "speed": detector.speed,
            "pose": detector.pose_side,
            "event": vars(event) if event else None,
        })

    return update
`);
  return python.globals.get("make_detector");
}

async function createLandmarker() {
  const { FilesetResolver, PoseLandmarker } = await import(visionBase + "/vision_bundle.mjs");
  const wasm = await FilesetResolver.forVisionTasks(visionBase + "/wasm");
  return PoseLandmarker.createFromOptions(wasm, {
    baseOptions: { modelAssetPath: model },
    runningMode: "VIDEO",
  });
}

function prepareSound() {
  const Audio = window.AudioContext || window.webkitAudioContext;
  if (!Audio) return;
  audio ??= new Audio();
  audio.resume().catch(console.warn);
  sounds ??= Array.from({ length: 6 }, (_, index) =>
    fetch(`./sounds/huss${index + 1}.wav`)
      .then(response => response.arrayBuffer())
      .then(buffer => audio.decodeAudioData(buffer))
      .catch(() => null));
}

async function playSound(index) {
  const playingSession = session;
  const buffer = await sounds?.[index % 6];
  if (!buffer || session !== playingSession) return;
  const player = audio.createBufferSource();
  player.buffer = buffer;
  player.connect(audio.destination);
  player.start();
}

function drawHands(points, pose) {
  for (const [side, index] of Object.entries(wrist)) {
    const point = points[index];
    if (!inFrame(point) || point.visibility < 0.5) continue;
    const x = (1 - point.x) * canvas.width;
    const y = point.y * canvas.height;
    const size = canvas.width * .023;
    ctx.strokeStyle = side === pose ? colors[0] : side === "Left" ? colors[1] : colors[3];
    ctx.lineWidth = Math.max(2, canvas.width / 300);
    ctx.beginPath();
    for (const [dx, dy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      ctx.moveTo(x + dx * size, y + dy * size / 2);
      ctx.lineTo(x + dx * size, y + dy * size);
      ctx.lineTo(x + dx * size / 2, y + dy * size);
    }
    ctx.stroke();
  }
}

function drawPops(now) {
  pops = pops.filter(pop => now - pop.time < 1000);
  for (const pop of pops) {
    const age = (now - pop.time) / 1000;
    ctx.save();
    ctx.globalAlpha = 1 - age;
    ctx.translate(pop.x * canvas.width, (pop.y - .12 * age) * canvas.height);
    ctx.rotate(pop.angle);
    ctx.font = `900 ${canvas.width * pop.size}px system-ui`;
    ctx.textAlign = "center";
    ctx.strokeStyle = "#101512";
    ctx.lineWidth = 5;
    ctx.fillStyle = pop.color;
    ctx.strokeText("HUSS", 0, 0);
    ctx.fillText("HUSS", 0, 0);
    ctx.restore();
  }
}

function setSpeed(speed) {
  meter.value = speed;
  speedValue.value = speed.toFixed(1);
}

function track(now) {
  try {
    if (video.readyState >= 2 && video.currentTime !== session.lastFrame) {
      session.lastFrame = video.currentTime;
      const { videoWidth: width, videoHeight: height } = video;
      const points = session.landmarker.detectForVideo(video, now).landmarks[0] ?? [];
      const { speed, pose, event } = JSON.parse(session.update(JSON.stringify(points), width, height, now / 1000));
      setSpeed(speed);
      const tracked = (session.close ? [11, 12] : [11, 12, 13, 14, 15, 16])
        .every(index => inFrame(points[index]) && points[index].visibility >= .5);
      const message = pose ? "Pose dab" : tracked ? "Siap" : "Arahkan kamera ke wajah dan bahu";
      if (status.textContent !== message) status.textContent = message;
      if (event?.kind === "slow") session.slowUntil = now + 1200;
      if (event && event.kind !== "slow") {
        const count = session.full + session.half;
        void playSound(count).catch(console.warn);
        if (event.kind === "dab") fullCount.textContent = ++session.full;
        else halfCount.textContent = ++session.half;
        session.best = Math.max(session.best, event.speed);
        bestSpeed.textContent = session.best.toFixed(1);
        const hand = points[wrist[event.side]];
        const visible = inFrame(hand) && hand.visibility >= .5;
        pops.push({
          x: visible ? Math.max(.16, Math.min(.84, 1 - hand.x)) : .5,
          y: visible ? Math.max(.23, Math.min(.9, hand.y)) : .5,
          angle: (Math.random() - .5) * .4,
          size: .07 + Math.random() * .035,
          color: colors[count % colors.length],
          time: now,
        });
      }
      feedback.hidden = now >= session.slowUntil;
      ctx.clearRect(0, 0, width, height);
      drawHands(points, pose);
      drawPops(now);
    }
    frame = requestAnimationFrame(track);
  } catch (error) {
    console.error(error);
    stop("Deteksi terhenti. Coba nyalakan kamera lagi.");
  }
}

function stop(message = "Kamera mati") {
  cameraRequest = undefined;
  cancelAnimationFrame(frame);
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.srcObject = null;
  session?.update.destroy();
  session?.landmarker.close();
  session = undefined;
  pops = [];
  feedback.hidden = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  setSpeed(0);
  status.textContent = message;
  camera.textContent = "Nyalakan kamera";
  closeMode.disabled = false;
}

camera.addEventListener("click", async () => {
  if (cameraRequest) {
    stop();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    status.textContent = "Buka situs lewat HTTPS atau localhost untuk memakai kamera.";
    return;
  }
  const request = {};
  cameraRequest = request;
  camera.textContent = "Batalkan";
  closeMode.disabled = true;
  status.textContent = "Menunggu izin kamera…";
  try {
    prepareSound();
    const close = closeMode.checked;
    const grantedStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: close
        ? { facingMode: "user", aspectRatio: { ideal: 4 / 3 }, width: { ideal: 640 } }
        : { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 } },
    });
    if (cameraRequest !== request) {
      grantedStream.getTracks().forEach(track => track.stop());
      return;
    }
    stream = grantedStream;
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      if (cameraRequest === request) stop("Kamera terputus.");
    });
    camera.textContent = "Matikan kamera";
    video.srcObject = stream;
    await video.play();
    if (cameraRequest !== request) return;
    status.textContent = "Memuat model deteksi…";
    runtime ??= loadDetector().catch(error => {
      runtime = undefined;
      throw error;
    });
    const makeDetector = await runtime;
    if (cameraRequest !== request) return;
    const landmarker = await createLandmarker();
    try {
      if (cameraRequest !== request) return;
      session = { update: makeDetector(close), landmarker, close, lastFrame: -1, slowUntil: 0, full: 0, half: 0, best: 0 };
    } finally {
      if (session?.landmarker !== landmarker) landmarker.close();
    }
    fullCount.textContent = halfCount.textContent = "0";
    bestSpeed.textContent = "0.0";
    frame = requestAnimationFrame(track);
  } catch (error) {
    if (cameraRequest !== request) return;
    console.error(error);
    const message = {
      NotAllowedError: "Izin kamera ditolak. Izinkan kamera di pengaturan browser.",
      NotFoundError: "Kamera tidak ditemukan.",
      NotReadableError: "Kamera tidak bisa dibuka. Tutup aplikasi lain yang sedang memakai kamera.",
    }[error.name];
    stop(message ?? "Kamera atau model gagal dimuat. Periksa koneksi dan coba lagi.");
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden && cameraRequest) stop("Kamera dimatikan saat tab ditinggalkan.");
});

window.addEventListener("pagehide", () => {
  if (cameraRequest) stop();
});
