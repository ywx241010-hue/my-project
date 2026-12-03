// =====================================================================
//  提灯照影 · 原型 v1（面 + 手 两条通道）
//  脸：转头/移头 → 光圈左右，抬头低头 → 光圈上下，靠近/后仰 → 光圈大小
//  手：做出和"被光照到的目标"相同的手势 → 接住；同一手势可以连续接
//  规则：3 条命；目标飘过地面线扣 1 条；光照到炸弹时出手势 = 误击扣 1 条
// =====================================================================

const MP_VERSION = "0.10.21";
const MP_URLS = [
  `https://registry.npmmirror.com/@mediapipe/tasks-vision/${MP_VERSION}/files`,
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`,
];
const FACE_MODEL_URLS = [
  "face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];
const GESTURE_MODEL_URLS = [
  "gesture_recognizer.task",
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
];

// 手势类别 → 目标类型（其余类别一律不认）
const GESTURE_MAP = { Closed_Fist: "rock", Victory: "scissors", Open_Palm: "paper" };
const EMOJI = { rock: "✊", scissors: "✌️", paper: "🖐" };
const NAMES = { rock: "石头", scissors: "剪刀", paper: "布" };
const LIST = ["rock", "scissors", "paper"];
const RAW_EMOJI = { Closed_Fist: "✊", Victory: "✌️", Open_Palm: "🖐", Thumb_Up: "👍", Pointing_Up: "☝️", ILoveYou: "🤟" };

let video = null;
let faceModel = null;
let gestureModel = null;
let faceReady = false;
let gestureReady = false;
let started = false;
let modelMsg = "等待开始";

// ——— 面部：原始值 / 校准基准 / 平滑控制量 ———
let raw = { noseX: 0.5, noseY: 0.5, faceW: 0.2 };
let base = { noseX: 0.5, noseY: 0.5, faceW: 0.2, ready: false, t: 0 };
let ctrl = { x: 0, y: 0, zoom: 1 };
let faceSeen = false;
let lastDetectT = 0;
let lastVideoT = -1;
let detectMs = 0;

// ——— 手：手势历史（5 帧投票，至少 3 票才算数）———
let hand = { g: "none", sample: "none", raw: "", score: 0, hist: [] };
let lastHandT = 0;
let lastHandVideoT = -1;
let handMs = 0;

// ——— 光 ———
let light = { x: 0, y: 0, r: 0 };

// ——— 道具与游戏状态 ———
let items = [];
let particles = [];
let pops = [];
let nextSpawnT = 0;
let lastCatchT = 0;
let game = { started: false, over: false, score: 0, combo: 0, maxCombo: 0, caught: 0, lives: 3, startT: 0, flashT: 0, bombFlashT: 0 };
let pausedByFace = false;
let faceLostSince = 0;

let dust = [];
let showPreview = false;
let showDebug = true;
let audioCtx = null;

const SENS = { x: 0.060, y: 0.050, zoomMin: 0.72, zoomMax: 1.45 };
const GROUND = 56;          // 地面线距离底部的高度
const CATCH_GAP = 140;      // 连击中每两次接住的间隔（毫秒）

function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);
  light.x = width / 2;
  light.y = height * 0.44;
  light.r = baseLightR();
  for (let i = 0; i < 70; i++) {
    dust.push({ x: random(width), y: random(height), s: random(1, 2.4), v: random(3, 12) });
  }
  const btn = document.getElementById("startBtn");
  if (btn) btn.addEventListener("click", startExperience);
}

function baseLightR() { return min(width, height) * 0.26; }
function groundY() { return height - GROUND; }

function startExperience() {
  if (started) return;
  started = true;
  const intro = document.getElementById("intro");
  if (intro) intro.style.display = "none";
  try { initAudio(); } catch (e) {}
  try {
    video = createCapture(VIDEO);
    video.size(640, 480);
    video.hide();
  } catch (e) {
    modelMsg = "摄像头打开失败，请确认已允许授权";
    return;
  }
  loadModels();
}

function initAudio() {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
  } catch (e) {}
}

function sfx(freq, dur, type, vol) {
  if (!audioCtx) return;
  try {
    const t = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.type = type;
    o.frequency.value = freq;
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    o.connect(g);
    g.connect(audioCtx.destination);
    o.start(t);
    o.stop(t + dur + 0.02);
  } catch (e) {}
}

// ——— 模型加载：面部 + 手势，共用同一个 vision 包 ———
async function loadModels() {
  let vision = null, fileset = null;
  for (const baseUrl of MP_URLS) {
    try {
      vision = await import(`${baseUrl}/vision_bundle.mjs`);
      fileset = await vision.FilesetResolver.forVisionTasks(`${baseUrl}/wasm`);
      break;
    } catch (e) { vision = null; fileset = null; }
  }
  if (!vision || !fileset) { modelMsg = "识别库加载失败：请检查网络"; return; }

  modelMsg = "正在加载面部模型…";
  for (const m of FACE_MODEL_URLS) {
    if (faceModel) break;
    for (const d of ["GPU", "CPU"]) {
      try {
        faceModel = await vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: m, delegate: d },
          runningMode: "VIDEO",
          numFaces: 1,
        });
        faceReady = true;
        break;
      } catch (e) {}
    }
  }
  modelMsg = (faceReady ? "面部就绪 · " : "面部失败 · ") + "正在加载手势模型…";

  for (const m of GESTURE_MODEL_URLS) {
    if (gestureModel) break;
    for (const d of ["GPU", "CPU"]) {
      try {
        gestureModel = await vision.GestureRecognizer.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: m, delegate: d },
          runningMode: "VIDEO",
          numHands: 1,
        });
        gestureReady = true;
        break;
      } catch (e) {}
    }
  }
  modelMsg = (faceReady ? "面部 ✔ " : "面部 ✘ ") + (gestureReady ? "手势 ✔" : "手势 ✘");
}

function draw() {
  background(6, 9, 16);
  if (!started) return;
  detectFace();
  detectGesture();
  updateControls();
  updateGame();
  drawScene();
  drawDarkness();
  drawLitMarks();
  drawParticles();
  drawHUD();
  if (showPreview) drawPreview();
  if (game.over) drawGameOver();
}

// ———————————————————————— 面部 ————————————————————————
function detectFace() {
  if (!faceReady || !video || !video.elt || video.elt.readyState < 2) return;
  if (video.elt.currentTime === lastVideoT) return;
  const now = millis();
  if (now - lastDetectT < 45) return;
  lastDetectT = now;
  lastVideoT = video.elt.currentTime;
  const t0 = performance.now();
  try {
    const res = faceModel.detectForVideo(video.elt, performance.now());
    detectMs = performance.now() - t0;
    if (res.faceLandmarks && res.faceLandmarks.length > 0) {
      faceSeen = true;
      faceLostSince = now;
      readFace(res.faceLandmarks[0]);
    } else {
      faceSeen = false;
      base.t = 0;
    }
  } catch (e) {
    faceSeen = false;
    detectMs = 0;
    console.error("Face error:", e);
  }
}

function readFace(pts) {
  const nose = pts[1], cheekL = pts[234], cheekR = pts[454];
  raw.noseX = nose.x;
  raw.noseY = nose.y;
  raw.faceW = abs(cheekR.x - cheekL.x);
  if (!base.ready) {
    if (base.t === 0) base.t = millis();
    if (millis() - base.t > 1200) {
      base.noseX = raw.noseX;
      base.noseY = raw.noseY;
      base.faceW = raw.faceW;
      base.ready = true;
    }
  }
}

function updateControls() {
  if (faceSeen && base.ready) {
    // 摄像头是"面对面"，你往左转头，鼻尖在画面里往右 → 取负号，光才跟着你的方向走
    const tx = constrain(-(raw.noseX - base.noseX) / SENS.x, -1, 1);
    const ty = constrain((raw.noseY - base.noseY) / SENS.y, -1, 1);
    const tz = constrain(base.faceW / max(raw.faceW, 0.02), SENS.zoomMin, SENS.zoomMax);
    ctrl.x = lerp(ctrl.x, tx, 0.18);
    ctrl.y = lerp(ctrl.y, ty, 0.18);
    ctrl.zoom = lerp(ctrl.zoom, tz, 0.10);
    // 校准完成 = 开局
    if (!game.started) {
      game.started = true;
      game.startT = millis();
      nextSpawnT = millis() + 1200;
    }
  }
  light.x = constrain(width / 2 + ctrl.x * width * 0.40, 0, width);
  light.y = height * 0.44 + ctrl.y * height * 0.22;
  light.r = lerp(light.r, baseLightR() * ctrl.zoom, 0.12);
  light.x = constrain(light.x, light.r * 0.35, width - light.r * 0.35);
  light.y = constrain(light.y, light.r * 0.35, height - light.r * 0.35);
}

// ———————————————————————— 手势 ————————————————————————
function detectGesture() {
  if (!gestureReady || !video || !video.elt || video.elt.readyState < 2) return;
  if (video.elt.currentTime === lastHandVideoT) return;
  const now = millis();
  if (now - lastHandT < 50) return;
  lastHandT = now;
  lastHandVideoT = video.elt.currentTime;
  const t0 = performance.now();
  try {
    const res = gestureModel.recognizeForVideo(video.elt, performance.now());
    handMs = performance.now() - t0;
    let sample = "none", score = 0, rawName = "";
    if (res.gestures && res.gestures.length > 0 && res.gestures[0].length > 0) {
      const g0 = res.gestures[0][0];
      rawName = g0.categoryName;
      score = g0.score;
      sample = score >= 0.55 ? (GESTURE_MAP[rawName] || "none") : "none";
    }
    hand.raw = rawName;
    hand.score = score;
    hand.sample = sample;
    hand.hist.push(sample);
    if (hand.hist.length > 5) hand.hist.shift();
    // 5 帧投票，至少 3 票才认
    const counts = {};
    let best = "none", bestN = 0;
    for (const k of hand.hist) if (k !== "none") counts[k] = (counts[k] || 0) + 1;
    for (const k in counts) if (counts[k] > bestN) { best = k; bestN = counts[k]; }
    hand.g = bestN >= 3 ? best : "none";
  } catch (e) {
    hand.g = "none";
    console.error("Gesture error:", e);
  }
}

// ———————————————————————— 游戏 ————————————————————————
function isLit(it, factor) {
  return dist(it.x, it.y, light.x, light.y) < light.r * (factor === undefined ? 0.90 : factor);
}

function updateGame() {
  const now = millis();
  if (!game.started) return;
  pausedByFace = faceReady && !faceSeen && (now - faceLostSince > 1200) && !game.over;

  for (const p of particles) {
    p.x += p.vx; p.y += p.vy; p.vy += p.grav; p.vx *= 0.96; p.vy *= 0.96; p.life -= 0.035;
  }
  particles = particles.filter((p) => p.life > 0);
  for (const p of pops) { p.y -= 0.9; p.life -= 0.03; }
  pops = pops.filter((p) => p.life > 0);

  if (game.over || pausedByFace) return;

  // 生成：时间越久越快，炸弹比例越高
  if (now >= nextSpawnT) {
    const t = (now - game.startT) / 1000;
    const gap = constrain(1700 - t * 16, 850, 2000);
    nextSpawnT = now + gap;
    const bombChance = constrain(0.12 + t * 0.003, 0.12, 0.32);
    spawnItem(random() < bombChance ? "bomb" : random(LIST), t);
  }

  // 下落
  for (const it of items) it.y += it.vy / 60;

  // 接住 / 误击
  tryCatch(now);

  // 落地判定
  for (const it of items) {
    if (it.dead) continue;
    if (it.y + 36 > groundY()) {
      it.dead = true;
      if (it.type === "bomb") {
        game.lives--;
        game.bombFlashT = now;
        sfx(180, 0.25, "square", 0.16);
        addParticles(it.x, it.y, { r: 255, g: 150, b: 80 });
      } else {
        game.lives--;
        game.combo = 0;
        game.flashT = now;
        sfx(240, 0.18, "triangle", 0.14);
        popText(it.x, it.y - 20, "漏掉", { r: 255, g: 130, b: 130 });
      }
      if (game.lives <= 0) {
        game.lives = 0;
        game.over = true;
        sfx(120, 0.5, "sawtooth", 0.2);
      }
    }
  }
  items = items.filter((it) => !it.dead && it.y < height + 110);
}

function spawnItem(type, tSec) {
  const speed = (height * 0.052) * (1 + constrain(tSec / 90, 0, 0.85));
  items.push({
    type,
    x: random(90, width - 90),
    y: -50,
    vy: speed,
    dead: false,
    born: millis(),
    wobble: random(TWO_PI),
  });
}

function tryCatch(now) {
  if (hand.g === "none") return;
  if (now - lastCatchT < CATCH_GAP) return;

  // 光里有炸弹 → 出手势算误击（炸弹的判定范围比目标小，避免光边缘擦到就炸）
  const nearBomb = items.find((it) => !it.dead && it.type === "bomb" && isLit(it, 0.6));
  if (nearBomb) {
    nearBomb.dead = true;
    game.lives--;
    game.combo = 0;
    game.bombFlashT = now;
    lastCatchT = now;
    addParticles(nearBomb.x, nearBomb.y, { r: 255, g: 120, b: 60 });
    popText(nearBomb.x, nearBomb.y - 16, "误击炸弹", { r: 255, g: 170, b: 90 });
    sfx(200, 0.3, "square", 0.18);
    if (game.lives <= 0) { game.lives = 0; game.over = true; sfx(120, 0.5, "sawtooth", 0.2); }
    return;
  }

  // 接住：光里、类型相同、最靠近地面（最危险）的那个
  let target = null;
  for (const it of items) {
    if (it.dead || it.type === "bomb") continue;
    if (it.type !== hand.g) continue;
    if (!isLit(it)) continue;
    if (!target || it.y > target.y) target = it;
  }
  if (!target) return;

  target.dead = true;
  lastCatchT = now;
  game.combo++;
  game.maxCombo = max(game.maxCombo, game.combo);
  game.caught++;
  const gain = 10 + min(game.combo - 1, 12) * 2;
  game.score += gain;
  addParticles(target.x, target.y, { r: 150, g: 235, b: 255 });
  popText(target.x, target.y - 18, "+" + gain + (game.combo > 1 ? "  x" + game.combo : ""), { r: 150, g: 245, b: 200 });
  sfx(760 + min(game.combo - 1, 10) * 45, 0.11, "sine", 0.14);
  items = items.filter((it) => !it.dead);
}

function addParticles(x, y, col) {
  for (let i = 0; i < 16; i++) {
    const a = random(TWO_PI);
    const sp = random(1.8, 5.5);
    particles.push({
      x, y,
      px: x,
      vx: cos(a) * sp,
      vy: sin(a) * sp - 1.2,
      grav: random(0.05, 0.11),
      life: 1,
      size: random(2, 5),
      col,
    });
  }
}

// 用普通对象存颜色（p5.Color 的 .r/.g/.b 不保证可读）
function popText(x, y, txt, col) {
  pops.push({ x, y, txt, col, life: 1 });
}

function resetGame() {
  items = [];
  particles = [];
  pops = [];
  game.over = false;
  game.score = 0;
  game.combo = 0;
  game.maxCombo = 0;
  game.caught = 0;
  game.lives = 3;
  game.startT = millis();
  game.flashT = 0;
  game.bombFlashT = 0;
  nextSpawnT = millis() + 1200;
  lastCatchT = 0;
  hand.hist = [];
  hand.g = "none";
}

// ———————————————————————— 绘制 ————————————————————————
function drawScene() {
  noStroke();
  for (const d of dust) {
    fill(120, 165, 215, 34);
    circle(d.x, d.y, d.s);
    if (!game.over && !pausedByFace) {
      d.y += d.v / 60;
      if (d.y > height) { d.y = -6; d.x = random(width); }
    }
  }
  // 地面 = 命线
  stroke(70, 100, 140, 80);
  strokeWeight(2);
  line(0, groundY(), width, groundY());
  noStroke();

  for (const it of items) drawItem(it);
}

function drawItem(it) {
  push();
  translate(it.x, it.y);
  const lit = isLit(it);
  if (it.type === "bomb") {
    // 炸弹：一张暗色卡 + 引信光点
    noStroke();
    fill(lit ? color(60, 26, 26, 245) : color(40, 20, 24, 245));
    rect(-34, -34, 68, 68, 12);
    stroke(255, 110, 90, lit ? 235 : 130);
    strokeWeight(2);
    noFill();
    rect(-34, -34, 68, 68, 12);
    noStroke();
    textAlign(CENTER, CENTER);
    fill(255);
    textSize(28);
    text("💣", 0, -6);
    fill(255, 170, 140, 200);
    textSize(11);
    text("别照到它", 0, 22);
  } else {
    noStroke();
    fill(26, 36, 54, 245);
    rect(-38, -38, 76, 76, 14);
    stroke(100, 175, 235, lit ? 240 : 120);
    strokeWeight(2);
    noFill();
    rect(-38, -38, 76, 76, 14);
    noStroke();
    textAlign(CENTER, CENTER);
    fill(255);
    textSize(32);
    text(EMOJI[it.type], 0, -8);
    fill(150, 175, 205);
    textSize(12);
    text(NAMES[it.type], 0, 24);
  }
  pop();
}

function drawDarkness() {
  const ctx = drawingContext;
  const maxR = Math.hypot(width, height) * 1.05;
  const r = max(light.r, 40);
  const g = ctx.createRadialGradient(light.x, light.y, max(r * 0.08, 4), light.x, light.y, maxR);
  const innerStop = constrain((r * 0.72) / maxR, 0.02, 0.85);
  const edgeStop = constrain(r / maxR, innerStop + 0.02, 0.985);
  g.addColorStop(0, "rgba(3, 6, 12, 0)");
  g.addColorStop(innerStop, "rgba(3, 6, 12, 0.06)");
  g.addColorStop(edgeStop, "rgba(3, 6, 12, 0.93)");
  g.addColorStop(1, "rgba(2, 4, 8, 0.97)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, width, height);

  ctx.globalCompositeOperation = "lighter";
  const warm = ctx.createRadialGradient(light.x, light.y, 0, light.x, light.y, r * 1.05);
  warm.addColorStop(0, "rgba(255, 232, 188, 0.15)");
  warm.addColorStop(0.72, "rgba(255, 225, 180, 0.07)");
  warm.addColorStop(1, "rgba(255, 220, 170, 0)");
  ctx.fillStyle = warm;
  ctx.fillRect(0, 0, width, height);
  ctx.globalCompositeOperation = "source-over";

  noFill();
  stroke(255, 226, 170, faceSeen ? 34 : 16);
  strokeWeight(2);
  circle(light.x, light.y, r * 2);
  noStroke();
}

// 光里的目标加一圈识别环；光外只留灰影子
function drawLitMarks() {
  noFill();
  for (const it of items) {
    if (isLit(it)) {
      stroke(it.type === "bomb" ? color(255, 120, 100, 120) : color(140, 235, 255, 110));
      strokeWeight(1.5);
      circle(it.x, it.y, 96 + 6 * sin(millis() / 180 + it.wobble));
    } else {
      noStroke();
      fill(130, 165, 210, 24);
      circle(it.x, it.y, 30);
    }
  }
  noStroke();
}

function drawParticles() {
  noStroke();
  for (const p of particles) {
    stroke(p.col.r, p.col.g, p.col.b, p.life * 170);
    strokeWeight(max(p.size * p.life * 0.5, 1));
    line(p.px, p.py, p.x, p.y);
    noStroke();
    fill(p.col.r, p.col.g, p.col.b, p.life * 220);
    circle(p.x, p.y, p.size * p.life * 2);
  }
  for (const p of pops) {
    fill(p.col.r, p.col.g, p.col.b, p.life * 230);
    textAlign(CENTER, CENTER);
    textSize(16);
    text(p.txt, p.x, p.y);
  }
}

function drawHUD() {
  push();
  // 左上：分数 / 连击 / 接住数
  noStroke();
  fill(10, 16, 26, 195);
  rect(18, 18, 210, 92, 12);
  textAlign(LEFT, TOP);
  fill(255);
  textSize(15);
  text("得分 " + game.score, 34, 30);
  fill(255, 200, 80);
  textSize(13);
  text("连击 x" + game.combo + " · 最高 x" + game.maxCombo, 34, 56);
  fill(140, 200, 255);
  textSize(12);
  text("接住 " + game.caught + " 个", 34, 78);

  // 右上：剩下的命（心）
  textAlign(RIGHT, TOP);
  textSize(20);
  for (let i = 0; i < 3; i++) {
    fill(i < game.lives ? color(255, 110, 120) : color(70, 80, 95));
    text("♥", width - 26 - i * 26, 20);
  }
  fill(120, 145, 178);
  textSize(11);
  text(modelMsg, width - 26, 50);
  if (hand.g !== "none") {
    fill(140, 255, 160, 180);
    text("手已识别", width - 26, 68);
  }

  // 左下：当前手势
  if (!game.over) {
    noStroke();
    fill(10, 16, 26, 190);
    rect(18, height - 118, 200, 68, 12);
    textAlign(LEFT, TOP);
    fill(255);
    textSize(26);
    text(hand.g === "none" ? (RAW_EMOJI[hand.raw] || "✋") : EMOJI[hand.g], 32, height - 112);
    textSize(13);
    fill(hand.g === "none" ? color(150, 170, 195) : color(140, 255, 160));
    text(hand.g === "none" ? (hand.raw ? hand.raw + " · 不是目标手势" : "未检测到手") : NAMES[hand.g] + " " + Math.round(hand.score * 100) + "%", 80, height - 104);
    // 置信度条
    noStroke();
    fill(50, 66, 88);
    rect(80, height - 82, 118, 5, 3);
    fill(140, 255, 160);
    rect(80, height - 82, 118 * constrain(hand.score, 0, 1), 5, 3);
    fill(120, 145, 178);
    textSize(10);
    text("检测 " + handMs.toFixed(0) + "ms · 5 帧投票", 80, height - 72);
  }

  // 光里的目标数（提示"这一片最多能同时认几个"）
  const litCount = items.filter((it) => it.type !== "bomb" && isLit(it)).length;
  if (!game.over && game.started) {
    fill(150, 175, 205);
    textAlign(CENTER, TOP);
    textSize(12);
    text("光里认得出 " + litCount + " 个目标", width / 2, 20);
  }

  // 开局提示
  if (game.started && millis() - game.startT < 5000) {
    fill(255, 220, 150, 220);
    textAlign(CENTER, CENTER);
    textSize(15);
    text("照到目标 → 做同样的手势接住它 · 别让光罩住炸弹", width / 2, height / 2 - 60);
  }

  // 校准 / 无脸
  if (faceSeen && !base.ready) {
    const p = constrain((millis() - base.t) / 1200, 0, 1);
    noStroke();
    fill(10, 16, 26, 200);
    rect(width / 2 - 130, 40, 260, 46, 12);
    fill(255, 200, 80);
    textAlign(CENTER, CENTER);
    textSize(13);
    text("校准中：坐正，看向屏幕中央", width / 2, 56);
    noStroke();
    fill(60, 80, 105);
    rect(width / 2 - 104, 68, 208, 6, 3);
    fill(63, 168, 232);
    rect(width / 2 - 104, 68, 208 * p, 6, 3);
  } else if (!faceSeen && game.started && !game.over) {
    fill(255, 200, 80);
    textAlign(CENTER, TOP);
    textSize(13);
    text(pausedByFace ? "脸丢了 · 已暂停（回到画面自动继续）" : "未检测到人脸 · 请把脸对准摄像头", width / 2, 40);
  }

  // 底部说明
  if (showDebug) {
    fill(130, 155, 185);
    textAlign(LEFT, BOTTOM);
    textSize(11);
    text("鼻 " + raw.noseX.toFixed(3) + " / " + raw.noseY.toFixed(3) + " · 脸宽 " + raw.faceW.toFixed(3) + " · 光 r " + light.r.toFixed(0) + " · 面 " + detectMs.toFixed(0) + "ms", 318, height - 20);
  }
  textAlign(CENTER, BOTTOM);
  fill(120, 145, 178);
  textSize(11);
  text("R 重来 · V 摄像头 · F 数值", width / 2, height - 6);
  pop();

  // 红屏闪：漏掉目标 / 被炸弹炸
  const now = millis();
  if (game.flashT > 0 && now - game.flashT < 220) {
    noStroke();
    fill(255, 60, 60, 120 * (1 - (now - game.flashT) / 220));
    rect(0, 0, width, height);
  }
  if (game.bombFlashT > 0 && now - game.bombFlashT < 260) {
    noStroke();
    fill(255, 140, 60, 150 * (1 - (now - game.bombFlashT) / 260));
    rect(0, 0, width, height);
  }
}

function drawGameOver() {
  push();
  fill(6, 9, 16, 225);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  fill(255, 120, 120);
  textSize(40);
  text("灯灭了", width / 2, height / 2 - 120);
  fill(235, 244, 255);
  textSize(20);
  text("得分 " + game.score + " · 接住 " + game.caught + " 个", width / 2, height / 2 - 62);
  fill(255, 200, 80);
  textSize(22);
  text("最高连击 x" + game.maxCombo, width / 2, height / 2 - 24);
  // 按钮
  noStroke();
  fill(63, 168, 232);
  rect(width / 2 - 110, height / 2 + 24, 220, 54, 27);
  fill(8, 17, 28);
  textSize(18);
  text("重新开始", width / 2, height / 2 + 51);
  fill(150, 175, 205);
  textSize(13);
  text("按 R 或点这里", width / 2, height / 2 + 96);
  pop();
}

function drawPreview() {
  if (!video || !video.elt || video.elt.readyState < 2) return;
  const w = 200, h = 150, x = width - w - 18, y = height - h - 18;
  push();
  fill(0, 0, 0, 170);
  rect(x - 3, y - 3, w + 6, h + 6, 6);
  push();
  translate(x + w, y);
  scale(-1, 1);
  image(video, 0, 0, w, h);
  pop();
  if (faceSeen) {
    const mx = x + (1 - raw.noseX) * w;
    const my = y + raw.noseY * h;
    stroke(255, 80, 80);
    strokeWeight(2);
    noFill();
    circle(mx, my, 12);
  }
  noStroke();
  filledText("V 关闭", x + 4, y + h - 14, 10);
  pop();
}

function filledText(t, x, y, size) {
  fill(255);
  noStroke();
  textAlign(LEFT, TOP);
  textSize(size);
  text(t, x, y);
}

function mousePressed() {
  if (game.over) resetGame();
}

function keyPressed() {
  if (key === "v" || key === "V") showPreview = !showPreview;
  if (key === "f" || key === "F") showDebug = !showDebug;
  if (key === "r" || key === "R") {
    if (game.over) resetGame();
    else { base.ready = false; base.t = 0; }
  }
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
  light.r = baseLightR();
}
