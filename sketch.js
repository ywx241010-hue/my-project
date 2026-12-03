// =====================================================================
//  《石头剪刀布 · 手势对决》— 手势交互游戏
//  PART A（下面）是手部识别引擎（MediaPipe Gesture Recognizer），不要修改。
//  PART A (below) is the hand engine (MediaPipe Gesture Recognizer): don't change it.
//  PART B（底部）是游戏逻辑。
//  PART B (at the bottom) is the game logic.
// =====================================================================


// ---------------------------------------------------------------------
//  PART A — 手部识别引擎（按老师反馈升级为 Gesture Recognizer，不要修改）
//  PART A — hand engine (upgraded to Gesture Recognizer per teacher feedback; don't change it)
//
//  它打开摄像头的"眼睛"（Google 的 MediaPipe 手势识别模型），
//  每一帧把看到的信息写进四个并排的列表（同一只手的索引相同）：
//    hands        — 每只手的 21 个点 {x, y, z}（画布像素坐标，已经镜像）
//    handGestures — 每只手的手势：rock(握拳) / scissors(V 手势) / paper(张开手掌) / none
//    handSides    — 每只手是哪一只手："Left" 左手 / "Right" 右手
//    handScores   — 每只手手势的置信度 0..1
//    handRawGestures — 每只手手势的原始类别名（如 Thumb_Up，用于提示玩家）
//  两只手最多都能识别到（numHands = 2）/ up to two hands (numHands = 2)
// ---------------------------------------------------------------------
const MP_VERSION = "0.10.21";
// MediaPipe 的两个下载来源：先用国内镜像 npmmirror，失败再用 jsDelivr
const MP_URLS = [
  `https://registry.npmmirror.com/@mediapipe/tasks-vision/${MP_VERSION}/files`,
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`,
];
// 手势识别模型：先找项目文件夹里的 gesture_recognizer.task，没有再从 Google 下载
const MODEL_URLS = [
  "gesture_recognizer.task",
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
];

// Gesture Recognizer 内置手势类别 → 石头剪刀布（其余类别一律算"未识别"）
const GESTURE_MAP = {
  Closed_Fist: "rock",   // 握拳 → 石头
  Victory: "scissors",   // V 手势 → 剪刀
  Open_Palm: "paper",    // 张开手掌 → 布
};

// 常用的手部关键点编号（每只手一共 21 个点）。
// Hand landmark numbers (21 per hand).
// 画面是镜像的：你的左手显示在画面左边。
// The picture is mirrored: your left hand is on the left of the screen.
const HAND = {
  WRIST: 0,
  THUMB_CMC: 1, THUMB_MCP: 2, THUMB_IP: 3, THUMB_TIP: 4,
  INDEX_MCP: 5, INDEX_PIP: 6, INDEX_DIP: 7, INDEX_TIP: 8,
  MIDDLE_MCP: 9, MIDDLE_PIP: 10, MIDDLE_DIP: 11, MIDDLE_TIP: 12,
  RING_MCP: 13, RING_PIP: 14, RING_DIP: 15, RING_TIP: 16,
  PINKY_MCP: 17, PINKY_PIP: 18, PINKY_DIP: 19, PINKY_TIP: 20,
};

let video;                  // 摄像头画面 / the webcam
let gestureRecognizer = null; // MediaPipe 手势识别模型 / the gesture recognizer model
let hands = [];             // 每一帧：看到的所有手（最多 2 只）。每只手 = 21 个点 {x, y, z}
                            // every frame: the hands the camera sees (max 2); each = 21 points {x, y, z}
                            // x、y 是画布像素坐标（已经镜像）/ x, y are canvas pixels (already mirrored)
let handGestures = [];      // 对应每只手的手势（rock / scissors / paper / none）
let handSides = [];         // 对应每只手："Left" 左手 / "Right" 右手
let handScores = [];        // 对应每只手的手势置信度 0..1
let handRawGestures = [];   // 对应每只手手势的原始类别名（如 Thumb_Up）
let lastVideoTime = -1;      // 手势识别专用的视频帧时间（PART A 使用，不要动）
let lastFaceVideoTime = -1;  // 人脸追踪专用的视频帧时间（与 lastVideoTime 独立，避免被手势抢占）
let started = false;
let showCamera = false;
let showSkeleton = false;
let showHandTracking = false; // C 键：手势识别线（骨架连线 + 手腕上的手势标签）
let handsUpdated = false;     // 这一帧摄像头是否给出了新的识别结果（防止同一结果重复计票）

async function loadGestureRecognizer() {
  setStatus("正在加载手势识别模型… / Loading the hand model…");
  for (const base of MP_URLS) {
    let vision, fileset;
    try {
      vision = await import(`${base}/vision_bundle.mjs`);
      fileset = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`);
    } catch (e) {
      continue;
    }
    for (const model of MODEL_URLS) {
      for (const delegate of ["GPU", "CPU"]) {
        try {
          gestureRecognizer = await vision.GestureRecognizer.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: model, delegate },
            runningMode: "VIDEO",
            numHands: 2,
          });
          return;
        } catch (e) {
          // 失败就试下一个 / try the next one
        }
      }
    }
  }
  setStatus("⚠️ 手势模型加载失败：请把 gesture_recognizer.task 放进项目文件夹 / Gesture model failed to load: put gesture_recognizer.task in the project folder");
}

// 每一帧调用一次 / call once per frame
let cameraOk = null;
function updateHands() {
  if (!gestureRecognizer || !video) return;
  const ok = video.elt.readyState >= 2;
  if (ok !== cameraOk) {
    cameraOk = ok;
    setStatus(ok ? "手势识别已就绪 ✋ / Hand tracking is ready"
                 : "正在等待摄像头… / Waiting for the camera…");
  }
  if (!ok) return;
  if (video.elt.currentTime === lastVideoTime) return;
  lastVideoTime = video.elt.currentTime;
  handsUpdated = true;   // 只有拿到新识别结果才标记；投票和双手确认都以这个为准

  const result = gestureRecognizer.recognizeForVideo(video.elt, performance.now());
  hands = result.landmarks.map((pts) =>
    pts.map((p) => ({ x: (1 - p.x) * width, y: p.y * height, z: p.z }))
  );
  handGestures = result.gestures.map((g) =>
    g.length ? (GESTURE_MAP[g[0].categoryName] || "none") : "none"
  );
  // 兼容不同版本 MediaPipe 的字段名（老师的示例写法）
  const sides = result.handedness || result.handednesses || [];
  handSides = sides.map((h) => (h.length ? h[0].categoryName : "Unknown"));
  handScores = result.gestures.map((g) => (g.length ? g[0].score : 0));
  handRawGestures = result.gestures.map((g) => (g.length ? g[0].categoryName : ""));
}

// 这个点看得清楚吗？/ is this point clearly visible?
function isVisible(p) {
  return p && p.x > -50 && p.x < width + 50 && p.y > -50 && p.y < height + 50;
}

// 画出细细的手部骨架（学习和调试用，按 K 显示/隐藏）
// thin hand skeleton for learning and debugging (key K)
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],           // 拇指 / thumb
  [0, 5], [5, 6], [6, 7], [7, 8],           // 食指 / index
  [5, 9], [9, 10], [10, 11], [11, 12],      // 中指 / middle
  [9, 13], [13, 14], [14, 15], [15, 16],    // 无名指 / ring
  [13, 17], [17, 18], [18, 19], [19, 20],   // 小指 / pinky
  [0, 17],                                  // 手掌 / palm
];
function drawSkeleton() {
  push();
  for (const hand of hands) {
    stroke(255, 255, 0, 200);
    strokeWeight(2);
    for (const [a, b] of HAND_CONNECTIONS) {
      if (isVisible(hand[a]) && isVisible(hand[b])) line(hand[a].x, hand[a].y, hand[b].x, hand[b].y);
    }
    noStroke();
    fill(255, 80, 80);
    for (const i of Object.values(HAND)) if (isVisible(hand[i])) circle(hand[i].x, hand[i].y, 8);
  }
  pop();
}

function drawCamera() {
  push();
  translate(width, 0);
  scale(-1, 1);
  tint(255, 90);
  image(video, 0, 0, width, height);
  pop();
}

function setStatus(msg) {
  select("#status").html(msg);
}


// ---------------------------------------------------------------------
//  PART B — 游戏逻辑（从这里开始，由 Qwen 逐步写入）
//  PART B — game logic (starts here; Qwen writes it step by step)
//
//  三个游戏都会写在这个 sketch.js 里（同一个项目，同一个文件）：
//  封面选择 → 进入对应游戏 → 可以返回封面，游戏之间互不干扰。
// ---------------------------------------------------------------------

// ============ 公共基础 1：手势定义 ============
const GESTURES = ["rock", "scissors", "paper"];
const GESTURE_NAMES = { rock: "石头", scissors: "剪刀", paper: "布" };
const GESTURE_EMOJI = { rock: "✊", scissors: "✌️", paper: "🖐" };
const GESTURE_KEYS = { "1": "rock", "2": "scissors", "3": "paper" };

// 手势分类由 PART A 的 Gesture Recognizer 模型直接提供（handGestures 列表）：
// 握拳 → 石头，V 手势 → 剪刀，张开手掌 → 布，其余 → 未识别。
// 游戏逻辑只需要读取 handGestures / handSides，不需要自己算手势。

// ============ 公共基础 1.5：识别状态提示 ============
// 让玩家一眼分清三种情况：没检测到手 / 手势不清楚 / 识别成了别的动作。
const RAW_EMOJI = {
  Thumb_Up: "👍", Thumb_Down: "👎", ILoveYou: "🤟", Pointing_Up: "☝️",
  Open_Palm: "🖐", Closed_Fist: "✊", Victory: "✌️",
};

// 返回第 i 只手的识别状态文字（i 是 hands 的索引；没有手 / 置信度低 / 其他手势 / 正常）
function handStatusText(i) {
  if (i < 0 || i >= hands.length) return "未检测到手 · 请把手放进画面";
  const raw = handRawGestures[i] || "";
  const score = handScores[i] || 0;
  const g = handGestures[i];
  if (score < 0.5) return "手势不清楚 · 请做标准";
  if (g !== "none") return "识别为" + GESTURE_NAMES[g] + " " + Math.round(score * 100) + "%";
  return (RAW_EMOJI[raw] || "✋") + " " + raw + " · 请做石头/剪刀/布";
}

// 对应状态的颜色：正常绿 / 不清楚黄 / 其他动作橙 / 未检测到灰
function handStatusColor(i) {
  if (i < 0 || i >= hands.length) return color(150, 170, 190);
  const score = handScores[i] || 0;
  if (score < 0.5) return color(255, 200, 80);
  if (handGestures[i] !== "none") return color(140, 255, 160);
  return color(255, 160, 100);
}

// 在每只手的手腕旁显示"手势名 + 把握程度"小标签（借鉴老师的示例，跟着手走）
// 玩家低头看手，就能实时看到模型认成了什么、多有把握
function drawHandLabels() {
  push();
  textSize(15);
  textAlign(CENTER, TOP);
  for (let i = 0; i < hands.length; i++) {
    const w = hands[i] && hands[i][0];   // 手腕点（第 0 号关键点）
    if (!w || !isVisible(w)) continue;
    const y = min(w.y + 14, height - 90);
    const raw = handRawGestures[i] || "";
    const score = handScores[i] || 0;
    const g = handGestures[i];
    const name = g !== "none" ? GESTURE_NAMES[g] : ((RAW_EMOJI[raw] || "✋") + " " + raw);
    const label = name + " " + Math.round(score * 100) + "%";
    noStroke();
    fill(0, 130);
    rect(w.x - textWidth(label) / 2 - 8, y, textWidth(label) + 16, 26, 6);
    fill(handStatusColor(i));
    text(label, w.x, y + 4);
  }
  pop();
}

// ============ 公共基础 1.6：游戏视觉反馈 ============
// 成功粒子：短促、像"炸开的水滴"一样四散（带拖尾、受重力下落、高光），快速消散
let burstParticles = [];
const WATER_COL = { r: 130, g: 220, b: 255 };   // 水花蓝
const FIRE_COL = { r: 255, g: 150, b: 70 };       // 爆炸橙
function spawnBurst(x, y, col) {
  const c = col || { r: 140, g: 255, b: 160 };    // 默认绿色（游戏一/二沿用）
  for (let i = 0; i < 26; i++) {
    const a = random(TWO_PI);
    const sp = random(2, 7);
    burstParticles.push({
      x, y, px: x, py: y,                        // 上一帧位置（用于拖尾）
      vx: cos(a) * sp, vy: sin(a) * sp - 1.5,     // 从中心喷出，略微向上
      life: 1, size: random(2.5, 6), grav: random(0.06, 0.12), col: c,
    });
  }
}
function updateBursts() {
  for (const p of burstParticles) {
    p.px = p.x; p.py = p.y;
    p.x += p.vx;
    p.y += p.vy;
    p.vx *= 0.94;
    p.vy *= 0.94;
    p.vy += p.grav;          // 水滴受重力，飞散后向下坠，更像水花
    p.life -= 0.045;
  }
  burstParticles = burstParticles.filter((p) => p.life > 0);
}
function drawBursts() {
  noStroke();
  for (const p of burstParticles) {
    // 拖尾：从上一位置到当前位置的渐变短线（水滴喷射的轨迹）
    stroke(p.col.r, p.col.g, p.col.b, p.life * 120);
    strokeWeight(max(p.size * p.life * 0.5, 1));
    line(p.px, p.py, p.x, p.y);
    noStroke();
    // 主水滴：亮色圆 + 白色高光
    fill(p.col.r, p.col.g, p.col.b, p.life * 230);
    circle(p.x, p.y, p.size * p.life * 2);
    fill(255, 255, 255, p.life * 170);
    circle(p.x - p.size * 0.18, p.y - p.size * 0.18, p.size * p.life * 0.8);
  }
}

// 底部识别状态条：半透明底 + 彩色文字（识别正常 / 未检测到手 / 手势不清楚 / 其他动作）
// cx 不传时居中；双手阶段传左右手各自的 x，两条分开显示
function drawStatusBar(txt, col, cx) {
  if (cx === undefined) cx = width / 2;
  push();
  textAlign(CENTER, CENTER);
  textSize(17);
  const w = textWidth(txt) + 40;
  noStroke();
  fill(10, 16, 26, 170);
  rect(cx - w / 2, height - 76, w, 40, 20);
  fill(col);
  text(txt, cx, height - 56);
  pop();
}

// 目标手势底座：深色圆盘 + 高亮圆环 + 手势 emoji 和名字（side 传 "左手"/"右手"/null）
function drawGestureRing(x, y, r, g, side) {
  push();
  textAlign(CENTER, CENTER);
  noStroke();
  fill(30, 40, 56, 235);
  circle(x, y, r * 2);
  stroke(63, 168, 232);
  strokeWeight(4);
  noFill();
  circle(x, y, r * 2);
  noStroke();
  fill(255);
  textSize(r * 1.0);
  text(GESTURE_EMOJI[g], x, y - r * 0.06);
  fill(150, 175, 205);
  textSize(r * 0.2);
  text(GESTURE_NAMES[g], x, y + r * 0.6);
  if (side) {
    fill(63, 168, 232);
    rect(x - 50, y - r - 26, 100, 28, 14);
    fill(16, 22, 32);
    textSize(15);
    text(side, x, y - r - 12);
  }
  pop();
}

// 画布内"重新挑战"按钮（游戏结束页可点击；也可按 R）
let btnRetry = { x: 0, y: 0, w: 240, h: 58 };

// ============ 公共基础 1.8：屏幕边缘氛围光（任务反馈） ============
// 绿色：做对了 · 橙色：未识别到（没检测到手 / 手势不标准）· 红色：识别到了但做错
const GLOW_GREEN = { r: 80, g: 255, b: 140, a: 0.6 };
const GLOW_ORANGE = { r: 255, g: 170, b: 80, a: 0.45 };
const GLOW_RED = { r: 255, g: 90, b: 90, a: 0.52 };

// 当前应该显示什么颜色的氛围光（null = 不发光）
function currentGlow() {
  if (gameState !== "playing") return null;
  if (currentGame === 1) {
    const lv = G1_LEVELS[g1Level];
    if (lv.hands === 1) {
      if (playerGesture === "none") return GLOW_ORANGE;        // 没检测到手 / 手势不标准
      if (playerGesture === g1Target.left) return GLOW_GREEN;  // 做对
      return GLOW_RED;                                         // 识别到了但做错
    }
    // 双手：屏幕左侧目标由左手完成、右侧由右手完成
    const idxL = handSides.indexOf("Left");
    const idxR = handSides.indexOf("Right");
    const a = idxL >= 0 ? handGestures[idxL] : "none";
    const b = idxR >= 0 ? handGestures[idxR] : "none";
    if (a === "none" || b === "none") return GLOW_ORANGE;     // 有手没检测全
    if (a === g1Target.left && b === g1Target.right) return GLOW_GREEN;
    return GLOW_RED;
  }
  if (currentGame === 2) {
    // 游戏二"反着来"：目标是不能和屏幕相同的手势
    if (playerGesture === "none") return GLOW_ORANGE;
    if (playerGesture === roundTarget) return GLOW_RED;          // 会触发炸弹
    return GLOW_GREEN;                                           // 合法回应
  }
  if (currentGame === 3) {
    // 游戏三"提灯照影"：全屏本来就被黑暗压住了，再加边缘光会看不清光圈范围，
    // 所以这里不发光，反馈交给游戏内的接住特效、扣命红闪和状态文字
    return null;
  }
  return null;
}

// 画屏幕边缘氛围光：中心透明，越靠边缘越亮（像灯光从四周照进来）
function drawGlow() {
  const g = currentGlow();
  if (!g) return;
  const ctx = drawingContext;
  const cx = width / 2, cy = height / 2;
  const rIn = min(width, height) * 0.4;
  const rOut = Math.sqrt(cx * cx + cy * cy) + 60;
  const grad = ctx.createRadialGradient(cx, cy, rIn, cx, cy, rOut);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(0.62, "rgba(0,0,0,0)");
  grad.addColorStop(0.85, "rgba(" + g.r + "," + g.g + "," + g.b + "," + (g.a * 0.45) + ")");
  grad.addColorStop(1, "rgba(" + g.r + "," + g.g + "," + g.b + "," + g.a + ")");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
}

// ============ 公共基础 2：5 帧投票 + 变化沿触发 ============
// 每帧把手势写进最近 5 帧的窗口，窗口内出现最多的手势才算数（至少 3 票）。
// 这样轻微抖动不会打断确认，换手势后最多 3 帧就能跟上。
let frameGesture = "none";         // 当前稳定识别出的手势
let lastGesture = "none";          // 上一次"已确认并已发出"的手势
let gestureHistory = [];           // 最近 5 帧的手势窗口
let lastGestureEvent = { g: "none", t: 0 }; // 最近一次手势变化事件
let lastConsumedT = 0;             // 游戏已经处理过的事件时间
// 游戏一读取的"当前玩家手势"：手部投票确认（hand）或键盘模拟（key）
let playerGesture = "none";
let playerGestureSource = "hand";
let playerGestureT = 0;

function updateGesture() {
  // 只在摄像头给出新识别结果时计票：同一帧结果不会在画面更新前反复投票
  if (!handsUpdated) return;
  // 置信度低于 0.5 的手势不算数，避免把低把握的误判当真（老师的示例用 0.6，这里放宽到 0.5）
  const g = hands.length && (handScores[0] || 0) >= 0.5 ? handGestures[0] : "none";
  gestureHistory.push(g);
  if (gestureHistory.length > 5) gestureHistory.shift();
  const counts = {};
  for (const x of gestureHistory) if (x !== "none") counts[x] = (counts[x] || 0) + 1;
  let best = "none", bestN = 0;
  for (const k in counts) if (counts[k] > bestN) { best = k; bestN = counts[k]; }
  frameGesture = bestN >= 3 ? best : "none";
  // 没有稳定手势（手离开画面或手势不清楚）：清空手部来源的玩家手势，
  // 并把 lastGesture 一起重置，这样松手后重新做同一个手势也能再次触发"变化事件"
  if (frameGesture === "none") {
    lastGesture = "none";
    if (playerGestureSource === "hand") playerGesture = "none";
    if (currentGame === 1) g1NeedRelease = false;   // 松手后允许重新开始匹配
  } else if (frameGesture !== lastGesture) {
    lastGesture = frameGesture;
    onGestureChanged(frameGesture);
    playerGesture = frameGesture;
    playerGestureSource = "hand";
    playerGestureT = millis();
  }
}

function onGestureChanged(g) {
  if (g !== "none") {
    lastGestureEvent = { g, t: millis() };
    // 游戏一：做出新动作（换手势或键盘按下）后，允许重新开始匹配
    if (currentGame === 1) g1NeedRelease = false;
  }
}

// ============ 公共基础 3：游戏外壳 ============
let gameState = "menu";    // menu（选择游戏）/ playing / gameover
let currentGame = 0;       // 0 = 选择界面, 1 = 游戏一·照做, 2 = 游戏二·反着来

function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);
  select("#start").mouseClicked(startExperience);
  select("#btn1").mouseClicked(startGame1);
  select("#btn2").mouseClicked(startGame2);
  select("#btn3").mouseClicked(startGame3);
  // 弹窗：玩法指南 / 设置（封面和菜单两处按钮共用同一套开关）
  select("#guideOpen").mouseClicked(openGuide);
  select("#guideOpen2").mouseClicked(openGuide);
  select("#guideClose").mouseClicked(closeGuide);
  select("#settingsOpen").mouseClicked(openSettings);
  select("#settingsOpen2").mouseClicked(openSettings);
  select("#settingsClose").mouseClicked(closeSettings);
  // 音量滑块（原生 input 事件，拖动时实时生效并立即更新百分比标签）
  const vol = document.getElementById("volSlider");
  if (vol) vol.addEventListener("input", () => {
    masterVolume = vol.value / 100;
    const vv = document.getElementById("volValue");
    if (vv) vv.textContent = Math.round(masterVolume * 100) + "%";
  });
  // 直接双击打开时（file: 协议），浏览器会禁用摄像头，给出明确提示
  if (window.location.protocol === "file:") {
    const warn = select("#filewarn");
    if (warn) warn.style("display", "block");
  }
  // 读取本地最佳纪录并显示在封面 / 菜单
  loadBest();
  refreshBestDom();
  // 页面打开时就预加载手势模型和面部模型，点"开始"后不用等，立刻进游戏
  loadGestureRecognizer();
  loadFaceLandmarker();
}

function startExperience() {
  if (started) {
    // 摄像头和模型已在跑，直接显示"选择游戏"界面
    showMenu();
    return;
  }
  setStatus("正在打开摄像头，请在浏览器弹窗中点击“允许”…");
  // 声音初始化失败不影响摄像头（例如无音频设备的环境）；用户点击是解锁音频的时机
  try { initAudio(); } catch (e) {}
  try { userStartAudio(); } catch (e) {}
  try {
    video = createCapture(VIDEO);
    video.size(640, 480);
    video.hide();
  } catch (e) {
    console.error("createCapture failed:", e);
    setStatus("摄像头打开失败：请用 Live Server 打开本页（直接双击文件时浏览器会禁用摄像头）");
    return;
  }
  select("#intro").hide();
  started = true;
  // 模型在页面打开时已预加载（setup 里调用），就绪后自动开始识别；
  // 先进"选择游戏"界面，选好游戏再开始。
  showMenu();
}

// 显示 / 隐藏"选择游戏"界面
function showMenu() {
  gameState = "menu";
  currentGame = 0;
  refreshBestDom();                     // 每次回到菜单都刷新最佳纪录
  select("#menu").style("display", "flex");
}

function hideMenu() {
  select("#menu").style("display", "none");
}

// ============ 游戏二 "反着来"（反应挑战）============
// 规则：屏幕显示一个手势，你的回应必须"与屏幕不同"且"不重复上一轮自己的手势"。
// 相同 → 炸弹，游戏结束；重复 → 提示不加分，倒计时继续；合法 → 得分 + 连击。
let roundTarget = "rock";        // 屏幕要求的手势
let roundReadyT = 0;             // 准备阶段结束时间
let roundCountStart = 0;         // 倒计时开始时间
let roundTimeTotal = 3;          // 本轮总时长（秒）
let roundTimeLeft = 3;
let lastPlayerGesture = "none";  // 上一轮玩家有效使用的手势
let score = 0;
let combo = 0;
let level = 1;
let feedback = "";
let feedbackT = 0;
let gameOverReason = "";
let g2CountStarted = false;          // 本轮是否已进入倒计时（用于准备结束时接受"保持中的手势"）

function levelTime() {
  return level === 1 ? 4 : level === 2 ? 3 : 2.5;   // L1 4 秒 → L2 3 秒 → L3 2.5 秒
}

function startGame2() {
  currentGame = 2;
  gameState = "playing";
  hideMenu();
  lastNewRecord = 0;         // 新一局开始，清掉上一局的新纪录标记
  score = 0;
  combo = 0;
  level = 1;
  lastPlayerGesture = "none";
  startRound2();
}

function startRound2() {
  roundTarget = random(GESTURES);
  roundReadyT = millis() + 1500;   // 1.5 秒准备：先看清目标
  roundCountStart = roundReadyT;
  roundTimeTotal = levelTime();
  roundTimeLeft = roundTimeTotal;
  feedback = "";
  feedbackT = 0;
  lastConsumedT = roundReadyT;     // 准备结束前的手势事件全部作废：玩家必须在"准备好！"之后重新做动作才算回应
  g2CountStarted = false;          // 进入倒计时后第一帧接受"保持中的手势"
}

function respond2(g) {
  if (g === roundTarget) {
    sfxBad();                         // 炸弹：失败音
    gameOver("炸弹！你做出了和屏幕相同的手势");
    return;
  }
  if (g === lastPlayerGesture) {
    feedback = "不能重复上一轮的手势！本轮不加分";
    feedbackT = millis();
    sfxHint();                        // 提示音（不是失败）
    return;
  }
  combo++;
  const gain = 10 + (combo - 1) * 2;
  score += gain;
  lastPlayerGesture = g;
  feedback = "正确 +" + gain + " 分 · 连击 x" + combo;
  feedbackT = millis();
  sfxGood();                          // 做对提示音
  if (score >= 25) level = 3;
  else if (score >= 10) level = 2;
  startRound2();
}

// ==================== 纪录系统（localStorage 保存每个游戏的最高分） ====================
const BEST_KEY = "rps_best_scores";
let best = { g1: 0, g2: 0, g3: 0 };
let lastNewRecord = 0;      // 本局结束时刚创纪录的游戏号（1 / 2 / 3），用于结束页显示"新纪录！"

function loadBest() {
  try {
    const d = JSON.parse(localStorage.getItem(BEST_KEY) || "{}");
    best = { g1: d.g1 || 0, g2: d.g2 || 0, g3: d.g3 || 0 };
  } catch (e) {
    best = { g1: 0, g2: 0, g3: 0 };
  }
}

function saveBest() {
  try { localStorage.setItem(BEST_KEY, JSON.stringify(best)); } catch (e) {}
}

// 游戏结束后记录最高分；返回 true 表示打破了纪录
function recordBest(g, v) {
  const key = { 1: "g1", 2: "g2", 3: "g3" }[g];
  if (!key) return false;
  if (v > best[key]) {
    best[key] = v;
    saveBest();
    lastNewRecord = g;
    return true;
  }
  return false;
}

// 刷新封面三个统计数字 + 菜单里的纪录行
function refreshBestDom() {
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  set("best1", best.g1);
  set("best2", best.g2);
  set("best3", best.g3);
  const line = document.getElementById("menuBest");
  if (line) line.innerHTML = "最佳纪录：照做 <b>" + best.g1 + "</b> · 反着来 <b>" + best.g2 + "</b> · 提灯 <b>" + best.g3 + "</b>";
}

// ==================== 音效（Web Audio，不额外引库；音量由设置面板控制） ====================
let audioCtx = null;
let masterVolume = 0.45;

// 在用户点击"开始游戏"时调用：解锁音频上下文（浏览器要求用户手势后才能出声）
function initAudio() {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
  } catch (e) {}
}

// 简单提示音：频率 / 时长 / 波形 / 音量
function sfx(freq, dur, type, vol) {
  if (!audioCtx || masterVolume <= 0.001) return;
  try {
    const t = audioCtx.currentTime;
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.type = type;
    o.frequency.value = freq;
    g.gain.setValueAtTime(Math.min(0.5, (vol || 0.25) * masterVolume), t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g);
    g.connect(audioCtx.destination);
    o.start(t);
    o.stop(t + dur + 0.03);
  } catch (e) {}
}

function sfxGood() { sfx(880, 0.12, "sine", 0.25); }          // 做对 / 消除成功
function sfxHint() { sfx(220, 0.12, "triangle", 0.2); }        // 提示（不能重复等）
function sfxBomb() { sfx(320, 0.15, "square", 0.18); }         // 炸弹警告
function sfxBad() { sfx(150, 0.45, "sawtooth", 0.26); }        // 失败
function sfxWin() {                                              // 通关（三个上行音符）
  sfx(660, 0.14, "sine", 0.22);
  setTimeout(() => sfx(880, 0.14, "sine", 0.22), 140);
  setTimeout(() => sfx(1320, 0.26, "sine", 0.24), 280);
}

// ==================== 弹窗：玩法指南 / 设置 ====================
function openGuide() {
  const m = document.getElementById("instructions");
  if (m) m.style.display = "flex";
}

function closeGuide() {
  const m = document.getElementById("instructions");
  if (m) m.style.display = "none";
}

function openSettings() {
  const m = document.getElementById("settings");
  if (m) m.style.display = "flex";
  updateSettingsPanel(true);   // 打开时立即刷新一次状态
}

function closeSettings() {
  const m = document.getElementById("settings");
  if (m) m.style.display = "none";
}

// 设置面板里的实时状态（只在面板打开时刷新，避免每帧写 DOM）
function updateSettingsPanel(force) {
  const m = document.getElementById("settings");
  if (!m || (m.style.display === "none" && !force)) return;
  const cam = document.getElementById("camStatus");
  if (cam) {
    if (!started) cam.textContent = "未开启（点开始游戏）";
    else if (video && video.elt && video.elt.readyState >= 2) cam.textContent = "已就绪";
    else cam.textContent = "连接中…";
  }
  const tr = document.getElementById("trackStatus");
  if (tr) {
    tr.textContent = (gameState === "menu" || gameState === "playing" || gameState === "gameover")
      ? handStatusText(0) : "—";
  }
  const vv = document.getElementById("volValue");
  if (vv) vv.textContent = Math.round(masterVolume * 100) + "%";
}

function gameOver(reason) {
  gameState = "gameover";
  gameOverReason = reason;
  recordBest(2, score);          // 游戏二结束即纪录（当前在玩游戏二）
  sfxBad();
}

function updateGame2() {
  const now = millis();
  // 倒计时
  if (now >= roundCountStart) {
    roundTimeLeft = roundTimeTotal - (now - roundCountStart) / 1000;
    if (roundTimeLeft <= 0) gameOver("超时！没有做出有效回应");
  }
  // 进入倒计时的第一帧：如果玩家正保持一个有效手势，把它算作一次回应
  // （准备期做的手势不提前结算，但准备一结束、手还举着，就算玩家已经开始回应）
  if (!g2CountStarted && now >= roundCountStart) {
    g2CountStarted = true;
    if (playerGesture !== "none") respond2(playerGesture);
  }
  // 消费最新的手势事件（只处理本轮"准备结束后"发生的新动作）
  const ev = lastGestureEvent;
  if (now >= roundReadyT && ev.t > lastConsumedT && ev.g !== "none") {
    lastConsumedT = ev.t;
    respond2(ev.g);
  }
}

function drawGame2() {
  push();
  // 顶部 HUD：左侧信息面板（得分 / 连击 / 档位）
  noStroke();
  fill(24, 32, 46, 205);
  rect(14, 12, 215, 92, 14);
  textAlign(LEFT, TOP);
  fill(255); textSize(18);
  text("得分 " + score, 30, 22);
  fill(255, 200, 80); textSize(16);
  text("连击 x" + combo, 30, 50);
  fill(255); textSize(16);
  text("档位 L" + level, 30, 76);
  // 顶部倒计时条 + 数字
  const frac = constrain(roundTimeLeft / roundTimeTotal, 0, 1);
  noStroke();
  fill(50, 70, 100);
  rect(width / 2 - 150, 16, 300, 8);
  fill(frac > 0.3 ? color(63, 168, 232) : color(220, 80, 80));
  rect(width / 2 - 150, 16, 300 * frac, 8);
  textAlign(CENTER, TOP);
  fill(255); textSize(28);
  text(max(ceil(roundTimeLeft), 0), width / 2, 30);
  // 中央目标手势
  textSize(90);
  text(GESTURE_EMOJI[roundTarget], width / 2, height / 2 - 120);
  fill(255); textSize(24);
  text("做出与「" + GESTURE_NAMES[roundTarget] + "」不同的手势", width / 2, height / 2 - 8);
  // 准备提示
  if (millis() < roundReadyT) {
    fill(255, 200, 80); textSize(26);
    text("准备好！", width / 2, height / 2 + 40);
  }
  // 玩家识别结果（底部状态条，颜色按状态分层）
  drawStatusBar("识别： " + handStatusText(0), handStatusColor(0));
  // 上一轮记录
  if (lastPlayerGesture !== "none") {
    fill(120, 140, 170); textSize(14);
    text("上一轮你出了：" + GESTURE_NAMES[lastPlayerGesture], width / 2, height - 96);
  }
  // 反馈
  if (millis() - feedbackT < 1500) {
    fill(255, 200, 80); textSize(20);
    text(feedback, width / 2, height / 2 + 84);
  }
  pop();
}

function drawGameOver2() {
  push();
  fill(10, 14, 20, 210);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  fill(255, 110, 110); textSize(44);
  text("游戏结束", width / 2, height / 2 - 130);
  fill(230, 240, 255); textSize(20);
  text(gameOverReason, width / 2, height / 2 - 70);
  text("得分 " + score + " · 最高连击 x" + combo, width / 2, height / 2 - 30);
  if (lastNewRecord === 2) { fill(255, 200, 80); textSize(24); text("★ 新纪录！", width / 2, height / 2 + 4); }
  // 重新挑战按钮（可点击，也可按 R）
  btnRetry = { x: width / 2, y: height / 2 + 24, w: 240, h: 58 };
  noStroke();
  fill(63, 168, 232);
  rect(btnRetry.x - btnRetry.w / 2, btnRetry.y - btnRetry.h / 2, btnRetry.w, btnRetry.h, 29);
  fill(16, 22, 32); textSize(20);
  text("重新挑战", btnRetry.x, btnRetry.y);
  fill(150, 175, 205); textSize(15);
  text("按 R 重玩 · 按 M 返回选择游戏", width / 2, btnRetry.y + btnRetry.h / 2 + 26);
  pop();
}

// ============ 游戏一 "照做"（模仿挑战）============
// 规则：屏幕显示目标手势，你做出一模一样的手势（单手：1 个；双手：2 个同时）。
// 时间先慢后快，每关 6 个手势，做对 5 个过关（给"未识别到"留容错），总分累计。
const G1_LEVELS = [
  { hands: 1, time: 5, need: 5, label: "单手" },
  { hands: 1, time: 4, need: 5, label: "单手" },
  { hands: 2, time: 5, need: 5, label: "双手" },
  { hands: 2, time: 4, need: 5, label: "双手" },
];
const G1_TOTAL = 6;                  // 每关手势数

let g1Level = 0;                     // 当前关卡 0..3
let g1Round = 0;                     // 本关第几个目标 0..5
let g1Target = { left: "rock", right: null };
let g1Targets = [];                  // 本关目标序列
let g1Correct = 0;                   // 本关做对数
let g1Score = 0;                     // 累计总分
let g1TimeTotal = 5;
let g1TimeLeft = 5;
let g1State = "intro";               // intro / doing / result / win / lose
let g1StateT = 0;
let g1Msg = "";
let g1MsgT = 0;
let g1MatchFrames = 0;               // 双手匹配连续帧数
let g1CoolT = 0;                     // 结算冷却结束时间
let g1NeedRelease = false;           // 结算后需"重新做一次"才能再匹配（防手一直举着自动过关）

function startGame1() {
  currentGame = 1;
  gameState = "playing";
  hideMenu();
  lastNewRecord = 0;         // 新一局开始，清掉上一局的新纪录标记
  g1Score = 0;
  g1Level = 0;
  startG1Level();
}

function startG1Level() {
  const lv = G1_LEVELS[g1Level];
  g1Round = 0;
  g1Correct = 0;
  g1Targets = [];
  for (let i = 0; i < G1_TOTAL; i++) {
    g1Targets.push({
      left: random(GESTURES),
      right: lv.hands === 2 ? random(GESTURES) : null,
    });
  }
  g1State = "intro";
  g1StateT = millis();
}

function nextG1Target() {
  if (g1Round >= G1_TOTAL) {
    const lv = G1_LEVELS[g1Level];
    if (g1Correct >= lv.need) {
      g1Score += 20;                 // 过关奖励
      g1Msg = "过关！ +20 奖励";
      g1State = "result";
      g1StateT = millis();
      sfxWin();                      // 过关提示音
    } else {
      g1State = "lose";
      recordBest(1, g1Score);        // 本关结束即纪录本局总分
      sfxBad();
    }
    return;
  }
  g1Target = g1Targets[g1Round];
  g1TimeTotal = G1_LEVELS[g1Level].time;
  g1TimeLeft = g1TimeTotal;
  g1MatchFrames = 0;
  g1CoolT = millis() + 600;          // 结算后 0.6 秒冷却，防止同一手势连续结算
  g1State = "doing";
  g1StateT = millis();
}

function checkG1Match() {
  const lv = G1_LEVELS[g1Level];
  if (lv.hands === 1) {
    // 单手：结算后必须"重新做一次"（松手或换手势）才能再次匹配，防止手一直举着自动过关
    return !g1NeedRelease && playerGesture === g1Target.left;
  }
  // 双手：屏幕左侧目标必须由玩家的左手完成、右侧由右手完成（严格对应），
  // 只按摄像头新帧计数（连续 3 个新画面才算确认），且两只手都要有足够把握（置信度 ≥ 0.5）
  const idxL = handSides.indexOf("Left");
  const idxR = handSides.indexOf("Right");
  if (idxL < 0 || idxR < 0) { g1MatchFrames = 0; g1NeedRelease = false; return false; }
  const a = handGestures[idxL];
  const b = handGestures[idxR];
  if (a === "none" || b === "none") { g1MatchFrames = 0; g1NeedRelease = false; return false; }
  if (!handsUpdated) return g1MatchFrames >= 3 && !g1NeedRelease;   // 没有新画面：维持已确认状态
  const ok = a === g1Target.left && b === g1Target.right &&
             (handScores[idxL] || 0) >= 0.5 && (handScores[idxR] || 0) >= 0.5 &&
             !g1NeedRelease;
  if (ok) g1MatchFrames++;
  else g1MatchFrames = 0;
  return g1MatchFrames >= 3;
}

function updateG1() {
  const now = millis();
  if (g1State === "intro") {
    if (now - g1StateT > 2000) nextG1Target();
  } else if (g1State === "doing") {
    g1TimeLeft = g1TimeTotal - (now - g1StateT) / 1000;
    if (g1TimeLeft <= 0) {
      g1Msg = "时间到 · 未识别到"; g1MsgT = now;
      g1Round++;
      nextG1Target();
      return;
    }
    if (now >= g1CoolT && checkG1Match()) {
      g1Correct++;
      g1Score += 10;
      g1Msg = "正确 +10"; g1MsgT = now;
      sfxGood();                     // 做对提示音
      g1NeedRelease = true;   // 结算后必须"重新做一次"才能再匹配（防手一直举着自动连过）
      // 成功粒子：从目标下方散开（短促，不遮住手势）
      if (G1_LEVELS[g1Level].hands === 2) {
        spawnBurst(width / 2 - 170, height / 2 - 30);
        spawnBurst(width / 2 + 170, height / 2 - 30);
      } else {
        spawnBurst(width / 2, height / 2 - 20);
      }
      g1Round++;
      nextG1Target();
    }
  } else if (g1State === "result") {
    if (now - g1StateT > 2200) {
      if (g1Level >= G1_LEVELS.length - 1) {
        g1State = "win";
        recordBest(1, g1Score);      // 全通关：纪录总分
      } else {
        g1Level++;
        startG1Level();
      }
    }
  }
}

function drawG1Target() {
  const lv = G1_LEVELS[g1Level];
  const cy = height / 2 - 70;
  const r = min(110, height * 0.17);
  if (lv.hands === 1) {
    // 单手：屏幕中央一个目标（深色圆盘 + 高亮圆环 + 手势 emoji）
    drawGestureRing(width / 2, cy, r, g1Target.left, null);
    fill(255); textSize(22);
    text("做出相同手势", width / 2, cy + r + 36);
  } else {
    // 双手：左右并排两个目标，明确标出左手 / 右手
    drawGestureRing(width / 2 - 170, cy, r, g1Target.left, "左手");
    drawGestureRing(width / 2 + 170, cy, r, g1Target.right, "右手");
    fill(255); textSize(22);
    text("两只手同时做出这两个手势", width / 2, cy + r + 36);
  }
}

function drawGame1() {
  push();
  const lv = G1_LEVELS[g1Level];
  textAlign(CENTER, TOP);

  if (g1State === "intro") {
    // 关卡开始画面：大字标题 + 规则提示
    fill(255); textSize(42);
    text("第 " + (g1Level + 1) + " 关", width / 2, height / 2 - 150);
    fill(150, 175, 205); textSize(20);
    text(lv.label + "模式 · 共 " + G1_TOTAL + " 个手势 · 做对 " + lv.need + " 个过关", width / 2, height / 2 - 96);
    fill(255, 200, 80); textSize(18);
    text("屏幕显示手势 → 你做出相同的手势", width / 2, height / 2 - 48);
    fill(255); textSize(20);
    text("总分 " + g1Score, width / 2, height / 2 + 4);
    return;
  }

  // 顶部 HUD：左侧信息面板（关卡 / 做对 / 总分）
  noStroke();
  fill(24, 32, 46, 205);
  rect(14, 12, 215, 92, 14);
  textAlign(LEFT, TOP);
  fill(255); textSize(18);
  text("第 " + (g1Level + 1) + " 关 · " + lv.label, 30, 22);
  fill(140, 255, 160); textSize(16);
  text("做对 " + g1Correct + " / " + G1_TOTAL, 30, 50);
  fill(255); textSize(16);
  text("总分 " + g1Score, 30, 76);

  // 中央倒计时条 + 数字
  const frac = constrain(g1TimeLeft / g1TimeTotal, 0, 1);
  noStroke();
  fill(50, 70, 100);
  rect(width / 2 - 150, 16, 300, 8);
  fill(frac > 0.3 ? color(63, 168, 232) : color(220, 80, 80));
  rect(width / 2 - 150, 16, 300 * frac, 8);
  textAlign(CENTER, TOP);
  fill(255); textSize(28);
  text(max(ceil(g1TimeLeft), 0), width / 2, 30);

  // 目标手势（圆环底座 + 左手/右手徽标）
  drawG1Target();

  // 底部识别状态条：单手一条居中 / 双手左右各一条（颜色按状态分层）
  // 匹配成功时短暂显示"匹配成功"，1.3 秒后恢复实时识别状态
  const justSuccess = millis() - g1MsgT < 1300 && g1Msg.indexOf("正确") === 0;
  if (lv.hands === 1) {
    if (justSuccess) {
      drawStatusBar("匹配成功 " + g1Msg, color(140, 255, 160));
    } else {
      drawStatusBar("识别： " + handStatusText(0), handStatusColor(0));
    }
  } else {
    if (justSuccess) {
      drawStatusBar("左：匹配成功", color(140, 255, 160), width / 2 - 170);
      drawStatusBar("右：匹配成功", color(140, 255, 160), width / 2 + 170);
    } else {
      const idxL = handSides.indexOf("Left");
      const idxR = handSides.indexOf("Right");
      drawStatusBar("左： " + handStatusText(idxL), handStatusColor(idxL), width / 2 - 170);
      drawStatusBar("右： " + handStatusText(idxR), handStatusColor(idxR), width / 2 + 170);
    }
  }

  // 成功/提示反馈（短暂显示，不持续闪烁）
  if (millis() - g1MsgT < 1300) {
    fill(140, 255, 160); textSize(22);
    text(g1Msg, width / 2, height / 2 + 104);
  }
  pop();
}

function drawGameOver1() {
  push();
  fill(10, 14, 20, 210);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  if (g1State === "win") {
    fill(140, 255, 160); textSize(44);
    text("通关！全部完成", width / 2, height / 2 - 140);
    fill(230, 240, 255); textSize(22);
    text("总分 " + g1Score, width / 2, height / 2 - 80);
    if (lastNewRecord === 1) { fill(255, 200, 80); textSize(24); text("★ 新纪录！", width / 2, height / 2 - 38); }
  } else {
    fill(255, 110, 110); textSize(44);
    text("本关失败", width / 2, height / 2 - 140);
    fill(230, 240, 255); textSize(20);
    text("第 " + (g1Level + 1) + " 关做对 " + g1Correct + "/" + G1_TOTAL + " 个（需要 " + G1_LEVELS[g1Level].need + " 个）", width / 2, height / 2 - 80);
    text("总分 " + g1Score, width / 2, height / 2 - 46);
    if (lastNewRecord === 1) { fill(255, 200, 80); textSize(24); text("★ 新纪录！", width / 2, height / 2 - 4); }
  }
  // 重新挑战按钮（可点击，也可按 R）
  btnRetry = { x: width / 2, y: height / 2 + 14, w: 240, h: 58 };
  noStroke();
  fill(63, 168, 232);
  rect(btnRetry.x - btnRetry.w / 2, btnRetry.y - btnRetry.h / 2, btnRetry.w, btnRetry.h, 29);
  fill(16, 22, 32); textSize(20);
  text("重新挑战", btnRetry.x, btnRetry.y);
  fill(150, 175, 205); textSize(15);
  text("按 R 重玩 · 按 M 返回选择游戏", width / 2, btnRetry.y + btnRetry.h / 2 + 26);
  pop();
}

function draw() {
  background(20, 26, 34);
  // 设置面板的实时状态每 20 帧刷新一次（面板关闭时函数内部直接跳过，不写 DOM）
  if (frameCount % 20 === 0) updateSettingsPanel(false);
  if (!started) return;
  handsUpdated = false;   // 每帧重置：等 updateHands 拿到新画面才置 true
  updateHands();
  updateFace();           // 面部追踪（游戏三"提灯照影"的光圈）：只在新的视频帧检测并限频
  if (showCamera) drawCamera();
  if (showHandTracking) {        // C 键：手势识别线（骨架连线 + 手腕标签，绑定在手上）
    if (showSkeleton) drawSkeleton();
    drawHandLabels();
  }
  updateGesture();
  if (gameState === "menu") {
    // 选择界面：顶部实时显示识别状态，方便玩家先确认手势能被识别
    push();
    textAlign(CENTER, TOP);
    fill(handStatusColor(0)); textSize(16);
    text("识别： " + handStatusText(0), width / 2, 16);
    pop();
    return;   // 选择界面由 DOM 显示
  }
  if (gameState === "playing") {
    if (currentGame === 1) {
      updateG1();
      drawGame1();
    } else if (currentGame === 2) {
      updateGame2();
      drawGame2();
    } else if (currentGame === 3) {
      updateG3();
      drawGame3();
    }
  } else if (gameState === "gameover") {
    if (currentGame === 1) drawGameOver1();
    else if (currentGame === 2) drawGameOver2();
    else if (currentGame === 3) drawGameOver3();
  }
  // 成功粒子画在最上层（短促、自动消散）
  updateBursts();
  drawBursts();
  // 屏幕边缘氛围光（绿：做对 · 橙：未识别到 · 红：做错）
  drawGlow();
  // 人脸追踪调试：F 键开启，小尺寸镜像摄像头预览 + 鼻尖位置标记
  if (faceDebug) drawFaceDebug();
}

// 人脸追踪调试小窗：左上角小尺寸镜像摄像头画面 + 鼻尖位置标记（不覆盖游戏主体）
function drawFaceDebug() {
  if (!video || video.elt.readyState < 2) return;
  const w = 240, h = 180, x = 10, y = 110;
  push();
  // 半透明底板
  fill(0, 0, 0, 165);
  rect(x - 3, y - 3, w + 6, h + 6, 6);
  // 镜像摄像头画面（scale(-1,1) 实现左右镜像，与游戏里一致）
  push();
  translate(x + w, y);
  scale(-1, 1);
  image(video, 0, 0, w, h);
  pop();
  // 鼻尖位置标记（先镜像再映射到小窗）
  if (g3FaceSeen && g3NoseX !== null && g3NoseY !== null) {
    const mx = x + (1 - g3NoseX) * w;
    const my = y + g3NoseY * h;
    stroke(255, 60, 60);
    strokeWeight(2);
    noFill();
    circle(mx, my, 16);
    line(mx - 11, my, mx + 11, my);
    line(mx, my - 11, mx, my + 11);
    noStroke();
    fill(255, 255, 255);
    textSize(11);
    text("鼻尖 (" + mx.toFixed(0) + "," + my.toFixed(0) + ")", x + 4, y + h - 5);
  } else {
    fill(255, 200, 80);
    textSize(12);
    text(g3FaceSeen ? "等待鼻尖数据…" : "未检测到人脸", x + 8, y + h / 2);
  }
  fill(255, 255, 255);
  textSize(11);
  text("F 键关闭调试预览", x + 4, y - 8);
  pop();
}

function keyPressed() {
  // C：手势识别线（骨架连线 + 手腕上的手势标签，绑定在手上）
  if (key === "c" || key === "C") showHandTracking = !showHandTracking;
  // V：摄像头画面（和老师示例的键位一致）
  if (key === "v" || key === "V") showCamera = !showCamera;
  // K：骨架连线（在手势识别线打开时有效）
  if (key === "k" || key === "K") showSkeleton = !showSkeleton;
  // F：人脸追踪调试开关（小尺寸镜像摄像头预览 + 鼻尖位置标记）
  if (key === "f" || key === "F") faceDebug = !faceDebug;
  // 选择界面：按 1 / 2 / 3 选游戏
  if (gameState === "menu") {
    if (key === "1") startGame1();
    if (key === "2") startGame2();
    if (key === "3") startGame3();
    return;
  }
  // 游戏中按 M 随时返回选择界面
  if (gameState === "playing" && (key === "m" || key === "M")) {
    showMenu();
    return;
  }
  // 键盘兜底：1 / 2 / 3 模拟石头 / 剪刀 / 布
  if (GESTURE_KEYS[key]) {
    onGestureChanged(GESTURE_KEYS[key]);
    playerGesture = GESTURE_KEYS[key];
    playerGestureSource = "key";
    playerGestureT = millis();
  }
  if (gameState === "gameover") {
    if (key === "r" || key === "R") {
      if (currentGame === 1) {
        if (g1State === "win") startGame1();
        else startG1Level();
      } else if (currentGame === 2) {
        startGame2();
      } else if (currentGame === 3) {
        startGame3();
      }
    }
    if (key === "m" || key === "M") showMenu();
  }
}

// 游戏结束页：点击画布内"重新挑战"按钮 = 按 R
function mousePressed() {
  if (gameState !== "gameover") return;
  const bx = btnRetry.x, by = btnRetry.y, bw = btnRetry.w, bh = btnRetry.h;
  if (mouseX > bx - bw / 2 && mouseX < bx + bw / 2 && mouseY > by - bh / 2 && mouseY < by + bh / 2) {
    if (currentGame === 1) {
      if (g1State === "win") startGame1();
      else startG1Level();
    } else if (currentGame === 2) {
      startGame2();
    } else if (currentGame === 3) {
      startGame3();
    }
  }
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
}

// =====================================================================
//  游戏三 "提灯照影"（2026-12-03 重写，替换原来的"危险线挑战"）
//
//  两条识别通道各管一件事，不是叠加：
//    脸 → 注意力：转头/移头决定光圈照向哪，靠近/后仰决定光圈多大（连续量）
//    手 → 判断与动作：做出和"被照到的目标"相同的手势接住它（离散动作）
//
//  规则：
//    目标在黑暗里飘落，只有被光圈罩住才显形，才知道是石头 / 剪刀 / 布；
//    做出相同手势 → 接住并得分；保持同一手势可以连续接（连击）；
//    光罩住炸弹时"出手势"算误击；目标或炸弹落到地面线各扣 1 条命，共 3 条。
//
//  技术：面部复用 PART A 的 Face Landmarker（这里额外读了脸宽，判远近）；
//        手势复用 PART B 的 playerGesture（5 帧投票，键盘 1/2/3 也能代打）。
//        手和脸共用同一个摄像头画面，检测都只在新的视频帧上跑。
// =====================================================================
const G3_CFG = {
  lives: 3,                 // 初始生命
  catchGap: 140,            // 连击时两次接住的间隔（毫秒）
  groundH: 56,              // 地面线离底部的高度
  spawnStart: 1700,         // 初始生成间隔（毫秒）
  spawnMin: 850,            // 最快生成间隔
  bombChance: 0.12,         // 初始炸弹比例
  bombChanceMax: 0.32,      // 炸弹比例上限
  fallRatio: 0.052,         // 下落速度（画布高度的倍数 / 秒）
  lightBase: 0.26,          // 光圈基准半径（画面短边倍数）
  zoomMin: 0.72,            // 脸离得最远时光圈缩小到基准的多少
  zoomMax: 1.45,            // 脸离得最近时光圈放大到基准的多少
  sensX: 0.060,             // 鼻尖横向偏移多少算走到最边
  sensY: 0.050,             // 鼻尖纵向偏移多少算走到最上 / 最下
  faceSmooth: 0.18,         // 光圈跟随的平滑系数
  zoomSmooth: 0.10,         // 光圈大小变化的平滑系数
  faceDetectEvery: 45,      // 面部检测间隔（毫秒，约 22fps）
  bombLitFactor: 0.60,      // 炸弹只有进到光圈中心区才算"照到"
  targetLitFactor: 0.90,    // 目标进到光圈这个范围就算"照到"
  scoreBase: 10,            // 每接住一个的基础分
  scoreComboCap: 12,        // 连击加成的上限档数（每档 +2）
};

// ——— 面部模型（独立于手势模型）———
let faceLandmarker = null;
let faceOk = false;
let faceModelStatus = "面部模型加载中…";
let faceModelError = "";
let faceError = "";
let lastFaceDetectT = 0;
let faceDebug = false;      // F 键：小尺寸镜像摄像头预览 + 鼻尖标记
let g3NoseX = null;         // 鼻尖归一化横坐标（0..1）
let g3NoseY = null;         // 鼻尖归一化纵坐标（0..1）
let g3FaceW = 0.2;          // 左右脸轮廓之间的距离（归一化）= 脸宽，判断远近
let g3FaceSeen = false;

const FACE_MODEL_URLS = [
  "face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];

// 加载 Face Landmarker（优先用项目文件夹里的文件，失败再试 Google）
async function loadFaceLandmarker() {
  try {
    for (const base of MP_URLS) {
      let vision, fileset;
      try {
        vision = await import(`${base}/vision_bundle.mjs`);
        fileset = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`);
      } catch (e) { continue; }
      for (const model of FACE_MODEL_URLS) {
        for (const delegate of ["GPU", "CPU"]) {
          try {
            faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
              baseOptions: { modelAssetPath: model, delegate },
              runningMode: "VIDEO",
              numFaces: 1,
              outputFaceBlendshapes: false,
              outputFacialTransformationMatrixes: false,
            });
            faceOk = true;
            faceModelStatus = "面部模型已加载";
            faceModelError = "";
            return;
          } catch (e) {
            faceModelError = String(e && e.message ? e.message : e);
          }
        }
      }
    }
    faceModelStatus = "⚠ 缺少 face_landmarker.task：请下载并放入项目文件夹";
    if (!faceModelError) faceModelError = "本地文件与 Google 地址都尝试失败";
  } catch (e) {
    faceModelStatus = "⚠ 面部模型加载失败";
    faceModelError = String(e && e.message ? e.message : e);
  }
}

// 面部追踪：只在新的视频帧到来时检测，并限频（约 22fps）
// 注意：视频帧时间用独立的 lastFaceVideoTime（在 PART A 顶部已声明），
// 不能和手势共用 lastVideoTime，否则会永远认为"没有新帧"
function updateFace() {
  if (!faceLandmarker) return;
  if (!video || video.elt.readyState < 2) return;
  if (video.elt.currentTime === lastFaceVideoTime) return;
  const now = millis();
  if (now - lastFaceDetectT < G3_CFG.faceDetectEvery) return;
  lastFaceDetectT = now;
  try {
    const res = faceLandmarker.detectForVideo(video.elt, performance.now());
    lastFaceVideoTime = video.elt.currentTime;
    if (res.faceLandmarks && res.faceLandmarks.length > 0) {
      const lm = res.faceLandmarks[0];
      g3NoseX = lm[1].x;                                  // 鼻尖
      g3NoseY = lm[1].y;
      g3FaceW = abs(lm[454].x - lm[234].x);               // 左右脸轮廓 → 脸宽
      g3FaceSeen = true;
      faceError = "";
    } else {
      g3FaceSeen = false;
    }
  } catch (e) {
    lastFaceVideoTime = video.elt.currentTime;
    g3FaceSeen = false;
    faceError = String(e && e.message ? e.message : e);
    console.error("Face landmarker error:", e);
  }
}

// ——— 游戏状态 ———
let g3State = "intro";        // intro（倒计时）/ playing
let g3IntroT = 0;             // 开场倒计时开始时刻
let g3EverSeen = false;       // 本局是否至少看到过一次人脸（没看到过就不算"脸丢了"）
let g3Items = [];             // 掉落物：{type, x, y, vy, dead, wob}
let g3Score = 0;
let g3Combo = 0;
let g3MaxCombo = 0;
let g3Caught = 0;
let g3Lives = 3;
let g3StartT = 0;
let g3NextSpawnT = 0;
let g3LastCatchT = 0;
let g3ConsumedT = 0;          // 已经处理过的手势事件时间
let g3Msg = "";
let g3MsgT = 0;
let g3MissT = 0;              // 最近一次扣命的时刻（红闪用）
let g3Paused = false;
let g3FaceLostSince = 0;

// 校准：坐正 1.2 秒后记下"正中间"的鼻尖位置和脸宽
let g3Calib = { noseX: 0.5, noseY: 0.5, faceW: 0.2, ready: false, t: 0, readyT: 0 };
// 平滑后的控制量与光圈
let g3Ctrl = { x: 0, y: 0, zoom: 1 };
let g3Light = { x: 0, y: 0, r: 0 };

function g3BaseLight() {
  return min(width, height) * G3_CFG.lightBase;
}

function g3GroundY() {
  return height - G3_CFG.groundH;
}

function g3IsLit(it, factor) {
  const f = factor === undefined ? G3_CFG.targetLitFactor : factor;
  return dist(it.x, it.y, g3Light.x, g3Light.y) < g3Light.r * f;
}

function startGame3() {
  currentGame = 3;
  gameState = "playing";
  hideMenu();
  lastNewRecord = 0;
  g3State = "intro";
  g3IntroT = millis();
  g3EverSeen = false;
  g3Items = [];
  g3Score = 0;
  g3Combo = 0;
  g3MaxCombo = 0;
  g3Caught = 0;
  g3Lives = G3_CFG.lives;
  g3StartT = millis();
  g3NextSpawnT = 0;
  g3LastCatchT = 0;
  g3ConsumedT = 0;
  g3Msg = "";
  g3MsgT = 0;
  g3MissT = 0;
  g3FaceLostSince = millis();
  g3Paused = false;
  g3Calib = { noseX: 0.5, noseY: 0.5, faceW: 0.2, ready: false, t: 0, readyT: 0 };
  g3Ctrl = { x: 0, y: 0, zoom: 1 };
  g3Light.x = width / 2;
  g3Light.y = height * 0.44;
  g3Light.r = g3BaseLight();
}

function updateG3() {
  const now = millis();

  if (g3FaceSeen) {
    g3FaceLostSince = now;
    g3EverSeen = true;
  }
  // 只有本局真的看到过脸，"脸丢了"才算异常；从没检测到脸时不暂停，改用键盘兜底
  g3Paused = g3EverSeen && faceOk && !g3FaceSeen && (now - g3FaceLostSince > 1200) && gameState === "playing";

  updateG3Calib(now);
  updateG3Light();

  // 开局：固定 3 秒倒计时。不再等"校准完成"，
  // 否则模型没加载成功 / 人脸一直没检测到时，会永远卡在开场画面
  if (g3State === "intro") {
    if (now - g3IntroT >= 3000) {
      g3State = "playing";
      g3StartT = now;
      g3NextSpawnT = now + 500;
    }
    return;
  }

  if (g3Paused) return;

  // 1) 生成：时间越久越快，炸弹越来越多
  if (now >= g3NextSpawnT) {
    const t = (now - g3StartT) / 1000;
    g3NextSpawnT = now + constrain(G3_CFG.spawnStart - t * 16, G3_CFG.spawnMin, 2000);
    const bombChance = constrain(G3_CFG.bombChance + t * 0.003, G3_CFG.bombChance, G3_CFG.bombChanceMax);
    g3SpawnItem(random() < bombChance ? "bomb" : random(GESTURES), t);
  }

  // 2) 下落
  for (const it of g3Items) it.y += it.vy / 60;

  // 3) 接住 / 误击
  g3TryCatch(now);
  if (gameState !== "playing") return;

  // 4) 落地线判定
  g3CheckGround(now);
  if (gameState !== "playing") return;

  g3Items = g3Items.filter((it) => !it.dead && it.y < height + 110);
}

function updateG3Calib(now) {
  if (!g3FaceSeen) { g3Calib.t = 0; return; }
  if (g3Calib.ready) return;
  if (g3Calib.t === 0) g3Calib.t = now;
  if (now - g3Calib.t > 1200) {
    g3Calib.noseX = g3NoseX;
    g3Calib.noseY = g3NoseY;
    g3Calib.faceW = g3FaceW;
    g3Calib.ready = true;
    g3Calib.readyT = now;
  }
}

// 光圈：转头 → 左右，抬头低头 → 上下，脸靠近/后仰 → 大小
function updateG3Light() {
  if (g3FaceSeen && g3Calib.ready && g3NoseX !== null) {
    // 摄像头是"面对面"，你往左转头鼻尖在画面里往右 → 取负号，光才跟着你的方向走
    const tx = constrain(-(g3NoseX - g3Calib.noseX) / G3_CFG.sensX, -1, 1);
    const ty = constrain((g3NoseY - g3Calib.noseY) / G3_CFG.sensY, -1, 1);
    const tz = constrain(g3Calib.faceW / max(g3FaceW, 0.02), G3_CFG.zoomMin, G3_CFG.zoomMax);
    g3Ctrl.x = lerp(g3Ctrl.x, tx, G3_CFG.faceSmooth);
    g3Ctrl.y = lerp(g3Ctrl.y, ty, G3_CFG.faceSmooth);
    g3Ctrl.zoom = lerp(g3Ctrl.zoom, tz, G3_CFG.zoomSmooth);
  } else {
    // 人脸暂时不可用时的键盘兜底：←/A 左 · →/D 右 · ↑/W 上 · ↓/S 下
    // （只在没有可用人脸数据时生效，正常玩还是用头控）
    const sp = 0.9 * (deltaTime / 1000);
    if (keyIsDown(LEFT_ARROW) || keyIsDown(65)) g3Ctrl.x -= sp;
    if (keyIsDown(RIGHT_ARROW) || keyIsDown(68)) g3Ctrl.x += sp;
    if (keyIsDown(UP_ARROW) || keyIsDown(87)) g3Ctrl.y -= sp;
    if (keyIsDown(DOWN_ARROW) || keyIsDown(83)) g3Ctrl.y += sp;
    g3Ctrl.x = constrain(g3Ctrl.x, -1, 1);
    g3Ctrl.y = constrain(g3Ctrl.y, -1, 1);
  }
  g3Light.x = width / 2 + g3Ctrl.x * width * 0.40;
  g3Light.y = height * 0.44 + g3Ctrl.y * height * 0.22;
  g3Light.r = lerp(g3Light.r, g3BaseLight() * g3Ctrl.zoom, 0.12);
  g3Light.x = constrain(g3Light.x, g3Light.r * 0.35, width - g3Light.r * 0.35);
  g3Light.y = constrain(g3Light.y, g3Light.r * 0.35, height - g3Light.r * 0.35);
}

function g3SpawnItem(type, tSec) {
  const speed = height * G3_CFG.fallRatio * (1 + constrain(tSec / 90, 0, 0.85));
  g3Items.push({
    type,
    x: random(90, width - 90),
    y: -50,
    vy: speed,
    dead: false,
    wob: random(TWO_PI),
  });
}

// 接住 / 误击：手势复用 playerGesture（已经是 5 帧投票后的结果）
function g3TryCatch(now) {
  // 误击只看"出手的那一下"（新的一次手势变化），不是一直举着就算，
  // 否则炸弹飘进光圈时会把举着手的人无故炸掉
  const ev = lastGestureEvent;
  if (ev.g !== "none" && ev.t > g3ConsumedT) {
    g3ConsumedT = ev.t;
    let bomb = null;
    for (const it of g3Items) {
      if (!it.dead && it.type === "bomb" && g3IsLit(it, G3_CFG.bombLitFactor)) {
        bomb = it;
        break;
      }
    }
    if (bomb) {
      bomb.dead = true;
      spawnBurst(bomb.x, bomb.y, FIRE_COL);
      sfxBomb();
      g3Msg = "误击炸弹 · 扣 1 条命";
      g3MsgT = now;
      g3LoseLife();
      return;
    }
  }

  // 连击接住：保持同一个手势就能一个接一个接下去，不用松手
  if (playerGesture === "none") return;
  if (now - g3LastCatchT < G3_CFG.catchGap) return;

  let target = null;
  for (const it of g3Items) {
    if (it.dead || it.type === "bomb") continue;
    if (it.type !== playerGesture) continue;
    if (!g3IsLit(it)) continue;
    if (!target || it.y > target.y) target = it;   // 优先接最靠近地面（最危险）的那个
  }
  if (!target) return;

  target.dead = true;
  g3LastCatchT = now;
  g3Combo++;
  g3MaxCombo = max(g3MaxCombo, g3Combo);
  g3Caught++;
  const gain = G3_CFG.scoreBase + min(g3Combo - 1, G3_CFG.scoreComboCap) * 2;
  g3Score += gain;
  spawnBurst(target.x, target.y, WATER_COL);
  sfxGood();
  g3Msg = "接住 +" + gain + (g3Combo > 1 ? " · 连击 x" + g3Combo : "");
  g3MsgT = now;
}

function g3CheckGround(now) {
  const line = g3GroundY();
  for (const it of g3Items) {
    if (it.dead) continue;
    if (it.y + 36 <= line) continue;
    it.dead = true;
    if (it.type === "bomb") {
      spawnBurst(it.x, it.y, FIRE_COL);
      sfxBomb();
      g3Msg = "炸弹落地 · 扣 1 条命";
      g3MsgT = now;
    } else {
      g3Msg = "漏掉一个目标 · 扣 1 条命";
      g3MsgT = now;
      sfxHint();
    }
    g3LoseLife();
    if (gameState !== "playing") return;
  }
}

function g3LoseLife() {
  g3Lives--;
  g3Combo = 0;
  g3MissT = millis();
  if (g3Lives <= 0) {
    g3Lives = 0;
    gameOverReason = "三条命用完了 · 灯灭了";
    gameState = "gameover";
    recordBest(3, g3Score);
    sfxBad();
  }
}

// ——— 掉落物绘制 ———
function drawG3Item(it) {
  const lit = g3IsLit(it);
  push();
  translate(it.x, it.y);
  if (it.type === "bomb") {
    noStroke();
    fill(lit ? color(66, 28, 28, 245) : color(38, 22, 26, 245));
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
    text("别在这里出手势", 0, 22);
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
    text(GESTURE_EMOJI[it.type], 0, -8);
    fill(150, 175, 205);
    textSize(12);
    text(GESTURE_NAMES[it.type], 0, 24);
  }
  pop();
}

// 黑暗 + 光圈：中心透明、越靠外越黑，透明圆的半径就是光圈大小
function drawG3Darkness() {
  const ctx = drawingContext;
  const maxR = Math.hypot(width, height) * 1.05;
  const r = max(g3Light.r, 40);
  const g = ctx.createRadialGradient(g3Light.x, g3Light.y, max(r * 0.08, 4), g3Light.x, g3Light.y, maxR);
  const innerStop = constrain((r * 0.72) / maxR, 0.02, 0.85);
  const edgeStop = constrain(r / maxR, innerStop + 0.02, 0.985);
  g.addColorStop(0, "rgba(3, 6, 12, 0)");
  g.addColorStop(innerStop, "rgba(3, 6, 12, 0.06)");
  g.addColorStop(edgeStop, "rgba(3, 6, 12, 0.93)");
  g.addColorStop(1, "rgba(2, 4, 8, 0.97)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, width, height);

  // 光圈里的暖色（叠加，让被照到的目标像在灯下）
  ctx.globalCompositeOperation = "lighter";
  const warm = ctx.createRadialGradient(g3Light.x, g3Light.y, 0, g3Light.x, g3Light.y, r * 1.05);
  warm.addColorStop(0, "rgba(255, 232, 188, 0.15)");
  warm.addColorStop(0.72, "rgba(255, 225, 180, 0.07)");
  warm.addColorStop(1, "rgba(255, 220, 170, 0)");
  ctx.fillStyle = warm;
  ctx.fillRect(0, 0, width, height);
  ctx.globalCompositeOperation = "source-over";

  noFill();
  stroke(255, 226, 170, g3FaceSeen ? 34 : 16);
  strokeWeight(2);
  circle(g3Light.x, g3Light.y, r * 2);
  noStroke();
}

function drawGame3() {
  push();
  textAlign(CENTER, TOP);

  // 地面 = 命线
  const line = g3GroundY();
  stroke(70, 100, 140, 90);
  strokeWeight(2);
  line(0, line, width, line);
  noStroke();
  fill(90, 120, 155);
  textSize(12);
  textAlign(LEFT, BOTTOM);
  text("命线 · 落到这里扣 1 条命", 34, line - 8);

  // 掉落物（先画，靠黑暗把它们藏起来）
  for (const it of g3Items) drawG3Item(it);

  // 黑暗 + 光圈
  drawG3Darkness();

  // 光圈里加识别环；光外只留一个模糊影子
  for (const it of g3Items) {
    if (g3IsLit(it)) {
      noFill();
      stroke(it.type === "bomb" ? color(255, 120, 100, 120) : color(140, 235, 255, 110));
      strokeWeight(1.5);
      circle(it.x, it.y, 96 + 6 * sin(millis() / 180 + it.wob));
    } else {
      noStroke();
      fill(130, 165, 210, 24);
      circle(it.x, it.y, 30);
    }
  }

  // ——— HUD ———
  noStroke();
  fill(24, 32, 46, 205);
  rect(14, 12, 205, 92, 14);
  textAlign(LEFT, TOP);
  fill(255);
  textSize(18);
  text("得分 " + g3Score, 30, 22);
  fill(255, 200, 80);
  textSize(16);
  text("连击 x" + g3Combo + " · 最高 x" + g3MaxCombo, 30, 50);
  fill(140, 200, 255);
  textSize(14);
  text("接住 " + g3Caught + " 个", 30, 76);

  // 右上：剩下的命
  textAlign(RIGHT, TOP);
  textSize(18);
  for (let i = 0; i < G3_CFG.lives; i++) {
    fill(i < g3Lives ? color(255, 110, 120) : color(70, 80, 95));
    text("♥", width - 24 - i * 24, 16);
  }
  fill(120, 145, 178);
  textSize(12);
  if (g3FaceSeen) {
    fill(140, 255, 160);
    text("光圈跟随头部", width - 24, 46);
  } else {
    fill(255, 200, 80);
    text("未检测到人脸", width - 24, 46);
  }

  // 左下：手势状态（复用 PART A 的状态文字与配色）
  noStroke();
  fill(24, 32, 46, 205);
  rect(14, height - 118, 236, 68, 14);
  textAlign(LEFT, TOP);
  fill(255);
  textSize(11);
  text("你的手", 30, height - 108);
  fill(handStatusColor(0));
  textSize(14);
  text(handStatusText(0), 30, height - 86);
  fill(140, 175, 210);
  textSize(11);
  text("照到目标才知道它是什么，做出同样的手势", 30, height - 64);

  // 光里认得出几个
  let litCount = 0;
  for (const it of g3Items) if (it.type !== "bomb" && g3IsLit(it)) litCount++;
  fill(150, 175, 205);
  textAlign(CENTER, TOP);
  textSize(12);
  text("光里认得出 " + litCount + " 个目标", width / 2, 20);

  // 反馈文字
  if (g3Msg && millis() - g3MsgT < 1200) {
    fill(g3Msg.indexOf("接住") === 0 ? color(140, 255, 160) : color(255, 170, 90));
    textAlign(CENTER, CENTER);
    textSize(18);
    text(g3Msg, width / 2, height / 2 - 70);
  }

  // 开局：校准 + 倒计时
  if (g3State === "intro") {
    fill(8, 12, 20, 215);
    rect(0, 0, width, height);
    textAlign(CENTER, CENTER);
    fill(255);
    textSize(40);
    text("提灯照影", width / 2, height / 2 - 130);
    fill(180, 205, 235);
    textSize(16);
    text("光在黑暗里，只有照到才看得见", width / 2, height / 2 - 84);

    // 倒计时固定 3 秒，同时把"模型 / 人脸"的真实状态写出来：
    // 开场一片黑时，玩家能一眼分清是在加载、还是没检测到脸，而不是以为卡死
    const left = 3 - (millis() - g3IntroT) / 1000;
    fill(255);
    textSize(54);
    text(max(ceil(left), 1), width / 2, height / 2 - 24);
    fill(150, 175, 205);
    textSize(14);
    text("转头移光 · 靠近/后仰改光圈大小 · 手做手势接住目标", width / 2, height / 2 + 30);
    text("3 条命 · 目标或炸弹碰到命线各扣 1 条", width / 2, height / 2 + 54);

    let fMsg, fCol;
    if (!faceOk) {
      fMsg = faceModelStatus + (faceModelError ? " · " + faceModelError : "");
      fCol = color(255, 180, 120);
    } else if (g3FaceSeen) {
      fMsg = g3Calib.ready ? "人脸已检测到 · 头部控制已生效" : "人脸已检测到 · 正在记录基准姿势…";
      fCol = color(140, 255, 160);
    } else {
      fMsg = "尚未检测到人脸 · 可先用键盘 ←→↑↓ 移光试玩";
      fCol = color(255, 200, 80);
    }
    fill(fCol);
    textSize(13);
    text(fMsg, width / 2, height / 2 + 88);
  }

  // 脸丢了暂停
  if (g3Paused) {
    fill(8, 12, 20, 180);
    rect(0, height / 2 - 45, width, 90);
    fill(255, 200, 80);
    textAlign(CENTER, CENTER);
    textSize(22);
    text("脸丢了 · 游戏暂停", width / 2, height / 2 - 6);
    fill(220, 235, 250);
    textSize(14);
    text("回到摄像头画面后自动继续", width / 2, height / 2 + 24);
  }
  pop();

  // 扣命红闪
  const now = millis();
  if (g3MissT > 0 && now - g3MissT < 240) {
    noStroke();
    fill(255, 70, 70, 130 * (1 - (now - g3MissT) / 240));
    rect(0, 0, width, height);
  }
}

function drawGameOver3() {
  push();
  fill(10, 14, 20, 215);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  fill(255, 120, 120);
  textSize(42);
  text("灯灭了", width / 2, height / 2 - 130);
  fill(230, 240, 255);
  textSize(20);
  text("得分 " + g3Score + " · 接住 " + g3Caught + " 个", width / 2, height / 2 - 72);
  fill(255, 200, 80);
  textSize(22);
  text("最高连击 x" + g3MaxCombo, width / 2, height / 2 - 32);
  if (lastNewRecord === 3) {
    fill(255, 200, 80);
    textSize(22);
    text("★ 新纪录！", width / 2, height / 2 + 4);
  }
  btnRetry = { x: width / 2, y: height / 2 + 56, w: 240, h: 58 };
  noStroke();
  fill(63, 168, 232);
  rect(btnRetry.x - btnRetry.w / 2, btnRetry.y - btnRetry.h / 2, btnRetry.w, btnRetry.h, 29);
  fill(16, 22, 32);
  textSize(20);
  text("再来一局", btnRetry.x, btnRetry.y);
  fill(150, 175, 205);
  textSize(15);
  text("按 R 重玩 · 按 M 返回选择游戏", width / 2, btnRetry.y + btnRetry.h / 2 + 26);
  pop();
}

// 人脸调试小窗沿用文件上半部分的 drawFaceDebug（F 键开关），这里不再重复定义。

