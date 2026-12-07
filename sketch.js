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
  Thumb_Up: "thumb",     // 竖大拇指 → 只在游戏一最后一关当彩蛋，别的游戏里按"未识别"处理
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
let lastHandDetectT = 0;      // 手势检测的上一次时刻（限频用：每帧都跑会把浏览器拖垮）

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
            // 必须是 2：游戏一的第 3 关起要"双手同时做两个不同手势"，
            // 设成 1 的话第二只手永远不会被读出来，那两关无论怎么比都判失败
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
  // 限频：摄像头 30fps 时不必每帧都算，55ms 一次（约 18fps）对"3 帧 2 票"完全够用，
  // 却能把算力省下来一半 —— 第三关还要同时跑人脸模型
  const nowT = millis();
  if (nowT - lastHandDetectT < 55) return;
  lastHandDetectT = nowT;
  lastVideoTime = video.elt.currentTime;
  handsUpdated = true;   // 只有拿到新识别结果才标记；投票和双手确认都以这个为准

  const result = gestureRecognizer.recognizeForVideo(video.elt, performance.now());
  // 关键点坐标跟着摄像头的铺法一起走：先按 cover 的缩放/偏移换算，
  // 否则画面改成了裁切、骨架还按拉伸算，线就会整片错位
  computeCamFit();
  hands = result.landmarks.map((pts) =>
    pts.map((p) => ({
      x: camFit.dx + (1 - p.x) * camFit.w,
      y: camFit.dy + p.y * camFit.h,
      z: p.z,
    }))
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
    // 骨节连线：青色细线，和整站的霓虹青统一
    stroke(79, 232, 245, 220);
    strokeWeight(2.4);
    for (const [a, b] of HAND_CONNECTIONS) {
      if (isVisible(hand[a]) && isVisible(hand[b])) line(hand[a].x, hand[a].y, hand[b].x, hand[b].y);
    }
    // 关节点：白点 + 一圈淡青光晕，点上要"发亮"才有电子感
    noStroke();
    for (const i of Object.values(HAND)) {
      if (!isVisible(hand[i])) continue;
      fill(79, 232, 245, 55);
      circle(hand[i].x, hand[i].y, 17);
      fill(242, 252, 255, 245);
      circle(hand[i].x, hand[i].y, 6);
    }
  }
  pop();
}

// 摄像头画面怎么铺满画布：等比放大到刚好盖住（cover），多出来的部分居中裁掉。
// 原来是 image(video, 0, 0, width, height) 直接拉伸 —— 640×480 的 4:3 画面铺到宽屏上，
// 左右方向被拉长四成，人脸会显宽、手指会变胖，骨架也跟着一起歪。
let camFit = { w: 640, h: 480, dx: 0, dy: 0 };
function computeCamFit() {
  const el = video && video.elt;
  // 优先读摄像头真实的视频尺寸（videoWidth），元素的 CSS 尺寸可能和它不一致
  const vw = (el && el.videoWidth) || (video && video.width) || 640;
  const vh = (el && el.videoHeight) || (video && video.height) || 480;
  if (!vw || !vh) return;
  const s = max(width / vw, height / vh);   // 取大的那个比例 = 盖满
  camFit.w = vw * s;
  camFit.h = vh * s;
  camFit.dx = -(camFit.w - width) / 2;      // 居中：两边各裁掉一半
  camFit.dy = -(camFit.h - height) / 2;
}

function drawCamera() {
  if (!video || !video.elt || video.elt.readyState < 2) return;
  computeCamFit();
  push();
  translate(width, 0);
  scale(-1, 1);
  tint(255, 90);
  image(video, camFit.dx, camFit.dy, camFit.w, camFit.h);
  pop();
}

// 全屏、不压暗的摄像头画面（游戏一用）：骨架线要落在真实的手上才看得懂
function drawCameraFull() {
  if (!video || !video.elt || video.elt.readyState < 2) return;
  computeCamFit();
  push();
  translate(width, 0);
  scale(-1, 1);
  image(video, camFit.dx, camFit.dy, camFit.w, camFit.h);
  pop();
}

// 双人 PK 的骨架：落在左半边的手用左边玩家的青，右半边的手用右边玩家的橙。
// 一个人举两只手单独测的时候，一眼就能看出"这只手现在算谁"。
function drawSkeletonSided() {
  const midX = width / 2;
  push();
  for (const hand of hands) {
    if (!hand || hand.length < 21) continue;
    const c = hand[9].x < midX ? G2P_C_L : G2P_C_R;   // 用中指根分边，比手腕稳
    stroke(c[0], c[1], c[2], 225);
    strokeWeight(2.4);
    for (const [a, b] of HAND_CONNECTIONS) {
      if (isVisible(hand[a]) && isVisible(hand[b])) line(hand[a].x, hand[a].y, hand[b].x, hand[b].y);
    }
    noStroke();
    for (const i of Object.values(HAND)) {
      if (!isVisible(hand[i])) continue;
      fill(c[0], c[1], c[2], 58);
      circle(hand[i].x, hand[i].y, 17);
      fill(242, 252, 255, 245);
      circle(hand[i].x, hand[i].y, 6);
    }
  }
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
const GESTURE_NAMES = { rock: "石头", scissors: "剪刀", paper: "布", thumb: "棒！" };
const GESTURE_EMOJI = { rock: "✊", scissors: "✌️", paper: "🖐", thumb: "👍" };
const GESTURE_KEYS = { "1": "rock", "2": "scissors", "3": "paper", "4": "thumb" };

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
  if (score < 0.45) return "手势不清楚 · 请做标准";
  if (g !== "none") return "识别为" + GESTURE_NAMES[g] + " " + Math.round(score * 100) + "%";
  return (RAW_EMOJI[raw] || "✋") + " " + raw + " · 请做石头/剪刀/布";
}

// 对应状态的颜色：正常绿 / 不清楚黄 / 其他动作橙 / 未检测到灰
function handStatusColor(i) {
  if (i < 0 || i >= hands.length) return color(150, 170, 190);
  const score = handScores[i] || 0;
  if (score < 0.45) return color(234, 190, 92);
  if (handGestures[i] !== "none") return color(150, 210, 130);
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
  fill(30, 24, 17, 176);
  rect(cx - w / 2, height - 76, w, 40, 20);
  fill(col);
  text(txt, cx, height - 56);
  pop();
}

// 目标手势底座：深色圆盘 + 高亮圆环 + 手势 emoji 和名字（side 传 "左手"/"右手"/null，col 可换圆环颜色）
function drawGestureRing(x, y, r, g, side, col) {
  push();
  textAlign(CENTER, CENTER);
  noStroke();
  fill(48, 40, 30, 236);
  circle(x, y, r * 2);
  stroke(col || color(222, 168, 62));
  strokeWeight(4);
  noFill();
  circle(x, y, r * 2);
  noStroke();
  fill(255);
  textSize(r * 1.0);
  text(GESTURE_EMOJI[g], x, y - r * 0.06);
  fill(190, 178, 158);
  textSize(r * 0.2);
  text(GESTURE_NAMES[g], x, y + r * 0.6);
  if (side) {
    fill(222, 168, 62);
    rect(x - 50, y - r - 26, 100, 28, 14);
    fill(40, 32, 24);
    textSize(15);
    text(side, x, y - r - 12);
  }
  pop();
}

// 画布内"重新挑战"按钮（游戏结束页可点击；也可按 R）
let btnRetry = { x: 0, y: 0, w: 240, h: 58 };

// ============ 游戏内 HUD 的两个小零件（2026-12-06） ============
// 参考 mid-air.games 的做法：信息都缩成小块贴边，画面主体留出来。
// 一、左下角圆形小按钮：只放一个图标，鼠标贴近了才浮出一行小字说明。
const HUD_BTN_R = 20;
// i = 0 重玩 / 1 返回封面。两个钮并排贴左下角
function hudBtnPos(i) {
  return { x: 38 + i * 54, y: height - 42, r: HUD_BTN_R };
}
function drawHudRoundBtn(i, glyph, tip) {
  const b = hudBtnPos(i);
  const hover = dist(mouseX, mouseY, b.x, b.y) < b.r + 5;
  push();
  noStroke();
  fill(10, 9, 8, hover ? 224 : 168);
  circle(b.x, b.y, b.r * 2);
  noFill();
  stroke(hover ? color(79, 232, 245, 220) : color(140, 128, 110, 120));
  strokeWeight(1.2);
  circle(b.x, b.y, b.r * 2);
  noStroke();
  fill(hover ? color(79, 232, 245) : color(196, 186, 172));
  textAlign(CENTER, CENTER);
  textSize(15);
  text(glyph, b.x, b.y);
  if (hover) {
    textAlign(LEFT, CENTER);
    textSize(11);
    fill(79, 232, 245, 220);
    text(tip, b.x + b.r + 9, b.y);
  }
  pop();
}

// 二、重开当前这一局（R 键、结算页按钮、左下角圆钮三处共用一份逻辑）
function retryCurrentGame() {
  if (currentGame === 1) {
    if (g1State === "win") beginGame1();
    else startG1Level();
  } else if (currentGame === 2) {
    beginGame2();
  } else if (currentGame === 3) {
    beginGame3();
  }
}

// 四、左下角那条 DOM 状态条（#status）会压住画布里的圆钮，
// 所以只在封面露出来：进游戏 / 准备页时给 body 挂一个 in-game，CSS 里把它淡掉。
let lastInGame = null;
function syncInGameClass() {
  const now = gameState !== "menu";
  if (now === lastInGame) return;   // 状态没变就不碰 DOM
  lastInGame = now;
  // 用原生 classList：p5 的 toggleClass 只认一个参数，第二个布尔参数会被忽略
  if (now) document.body.classList.add("in-game");
  else document.body.classList.remove("in-game");
}

// ============ 结算页的"再来一次 / 回封面"（2026-12-06） ============
// 参考 mid-air 的结算页：主按钮实心、次按钮描边，大小和颜色直接把主次说清楚。
// 快捷键不再单独占一行，缩成按钮右下角一个字母。
let btnHome = { x: 0, y: 0, w: 0, h: 0 };
function insideBtn(b) {
  return b.w > 0 && mouseX > b.x - b.w / 2 && mouseX < b.x + b.w / 2
    && mouseY > b.y - b.h / 2 && mouseY < b.y + b.h / 2;
}
function drawEndButtons(label, cy) {
  // 两个按钮横排要 376px，手机竖屏放不下，整体按屏宽收一点
  const k = min(1, width / 470);
  const h = 54 * k, wMain = 210 * k, wHome = 150 * k, gap = 16 * k;
  const total = wMain + wHome + gap;
  const xMain = width / 2 - total / 2 + wMain / 2;
  const xHome = width / 2 + total / 2 - wHome / 2;
  btnRetry = { x: xMain, y: cy, w: wMain, h: h };
  btnHome = { x: xHome, y: cy, w: wHome, h: h };
  const hovMain = insideBtn(btnRetry);
  const hovHome = insideBtn(btnHome);

  push();
  textAlign(CENTER, CENTER);

  // 主按钮：实心青胶囊，hover 时外面浮一圈淡光（不是把光盖在上面）
  noStroke();
  if (hovMain) {
    fill(79, 232, 245, 55);
    rect(xMain - wMain / 2 - 5, cy - h / 2 - 5, wMain + 10, h + 10, h / 2 + 5);
  }
  fill(hovMain ? color(122, 245, 255) : color(79, 232, 245));
  rect(xMain - wMain / 2, cy - h / 2, wMain, h, h / 2);
  fill(10, 12, 12);
  textSize(19 * k);
  text(label, xMain, cy - 1);

  // 次按钮：描边胶囊，hover 时描边变青并填一层很淡的青
  if (hovHome) {
    noStroke();
    fill(79, 232, 245, 24);
    rect(xHome - wHome / 2, cy - h / 2, wHome, h, h / 2);
  }
  noFill();
  stroke(hovHome ? color(79, 232, 245, 220) : color(120, 112, 100, 170));
  strokeWeight(1.2);
  rect(xHome - wHome / 2, cy - h / 2, wHome, h, h / 2);
  noStroke();
  fill(hovHome ? color(79, 232, 245) : color(200, 190, 175));
  textSize(16 * k);
  text("回封面", xHome, cy - 1);

  // 快捷键统一收在屏幕底部一行小字里，按钮上不再挂字母：
  // 缩到底边不抢眼，但字号还得让人一眼扫得到，太细太淡等于白写
  noStroke();
  fill(158, 150, 138, 235);
  textSize(13);
  text("R 重玩 · M 回封面", width / 2, height - 26);
  pop();
}

// ============ 公共基础 1.8：屏幕边缘氛围光（任务反馈） ============
// 绿色：做对了 · 橙色：未识别到（没检测到手 / 手势不标准）· 红色：识别到了但做错
const GLOW_GREEN = { r: 130, g: 200, b: 110, a: 0.55 };
const GLOW_ORANGE = { r: 255, g: 170, b: 80, a: 0.45 };
const GLOW_RED = { r: 228, g: 96, b: 70, a: 0.5 };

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
    // 游戏二双人 PK：反馈交给左右半屏各自的泛光，再加整屏边缘光会和阵营色打架
    return null;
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
let playerHandIdx = 0;            // 用哪只手的数据：取置信度最高的那只（两只手在画面里时顺序会变）
let playerGestureT = 0;

function updateGesture() {
  // 只在摄像头给出新识别结果时计票：同一帧结果不会在画面更新前反复投票
  if (!handsUpdated) return;
  // 选置信度最高的那只手当"玩家的手"：两只手同时在画面里时，MediaPipe 给的顺序会跳
  if (hands.length) {
    let bestS = -1;
    for (let i = 0; i < hands.length; i++) {
      if ((handScores[i] || 0) > bestS) { bestS = handScores[i] || 0; playerHandIdx = i; }
    }
  }
  // 置信度低的手势不算数（0.42：比老师的 0.6 松一些，手随便一点也能认出来）
  const g = hands.length && (handScores[playerHandIdx] || 0) >= 0.42 ? handGestures[playerHandIdx] : "none";
  gestureHistory.push(g);
  // 只用最近 3 次识别结果、2 票就算数：换成 5 次 3 票的话，
  // 识别稍微一抖就凑不够票，手一直举着也不会被判成"做出手势"
  if (gestureHistory.length > 3) gestureHistory.shift();
  const counts = {};
  for (const x of gestureHistory) if (x !== "none") counts[x] = (counts[x] || 0) + 1;
  let best = "none", bestN = 0;
  for (const k in counts) if (counts[k] > bestN) { best = k; bestN = counts[k]; }
  frameGesture = bestN >= 2 ? best : "none";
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
let currentGame = 0;       // 0 = 选择界面, 1 = 游戏一·照做, 2 = 游戏二·双人 PK

function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);
  // 封面就是选游戏的地方：三张卡各进各的
  select("#btn1").mouseClicked(() => startExperience(1));
  select("#btn2").mouseClicked(() => startExperience(2));
  select("#btn3").mouseClicked(() => startExperience(3));
  // 弹窗：玩法指南 / 设置
  select("#guideOpen").mouseClicked(openGuide);
  select("#guideClose").mouseClicked(closeGuide);
  select("#settingsOpen").mouseClicked(openSettings);
  select("#settingsClose").mouseClicked(closeSettings);
  // 全屏：体感游戏要站起来退后，窗口里那块地方太小
  select("#fsToggle").mouseClicked(toggleFullscreen);
  // 内嵌预览之类的环境本身不允许全屏，那就别显示这个按钮，免得点了没反应
  if (!document.fullscreenEnabled) select("#fsToggle").hide();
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
  initDust();
  // 页面打开时就预加载手势模型和面部模型，点"开始"后不用等，立刻进游戏
  loadGestureRecognizer();
  loadFaceLandmarker();
}

// 全屏开关：和 p5 的 fullscreen() 做的是同一件事，
// 但这里直接调浏览器接口，失败时能把原因显示在按钮上（比如内嵌预览窗口不允许全屏）
function toggleFullscreen() {
  if (document.fullscreenElement) {
    document.exitFullscreen();
    return;
  }
  const el = document.documentElement;
  if (!el.requestFullscreen) {
    flashFsBtn("浏览器不支持全屏");
    return;
  }
  const p = el.requestFullscreen();
  if (p && p.catch) {
    p.catch(function () {
      flashFsBtn("此窗口不允许全屏");
    });
  }
}

// 按钮上临时显示一句提示，两秒后变回"全屏"
function flashFsBtn(msg) {
  const btn = select("#fsToggle");
  if (!btn) return;
  btn.html(msg);
  setTimeout(function () { btn.html("全屏"); }, 2200);
}

// 摄像头只在第一次用到时打开；已经开着就直接返回
function ensureCamera() {
  if (started) return true;
  // 手机浏览器只在 https（或 localhost）下才允许摄像头。这一条最常见，先说清楚
  if (window.isSecureContext === false) {
    setStatus("⚠️ 现在不是 https 连接：手机浏览器会直接禁用摄像头，请用 https 网址打开");
    return false;
  }
  setStatus("正在打开摄像头，请在浏览器弹窗中点击“允许”…");
  // 声音初始化失败不影响摄像头（例如无音频设备的环境）；用户点击是解锁音频的时机
  try { initAudio(); } catch (e) {}
  try { userStartAudio(); } catch (e) {}
  try {
    // 手机上不指定 facingMode 时浏览器常选后置镜头，那样根本拍不到自己。
    // 分辨率：电脑上要 720p —— 640 宽铺到一千多像素的窗口上会被放大两三倍，
    // 画面糊、手指边缘全是虚的；720p 的 16:9 铺满宽屏几乎一对一。
    // 手机继续用 640×480，1280 宽每帧跑 MediaPipe 会明显掉帧。
    const smallScreen = width < 900 || /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    const wantW = smallScreen ? 640 : 1280;
    const wantH = smallScreen ? 480 : 720;
    video = createCapture({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: wantW },
        height: { ideal: wantH },
        aspectRatio: { ideal: wantW / wantH },
      },
    });
    // 不再强制 video.size()：让元素尺寸跟着摄像头实际给的分辨率走，
    // 万一设备只支持 640×480，铺满时用的是真实宽高比，不会被二次拉伸
    video.hide();
    // iOS / 微信里不加 playsinline，视频会被接管成全屏播放，画面就不在画布上了
    const el = video.elt;
    el.setAttribute("playsinline", "true");
    el.setAttribute("webkit-playsinline", "true");
    el.muted = true;
    const playing = el.play();
    if (playing && playing.catch) playing.catch(function () {});
    // 3 秒还没有画面：权限被拒、没有摄像头、或者在内置浏览器里。
    // 这时候页面一片黑，不说清楚的话只会以为"卡住了"
    setTimeout(function () {
      if (!started || !video || !video.elt) return;
      if (video.elt.readyState < 2) {
        setStatus("摄像头没有画面：请在地址栏允许摄像头权限；微信等内置浏览器不支持，请用 Chrome / Safari 打开");
      }
    }, 3000);
  } catch (e) {
    console.error("createCapture failed:", e);
    setStatus("摄像头打开失败：请允许摄像头权限，并用 https 打开本页");
    return false;
  }
  started = true;
  return true;
}

// 封面上的入口：没传参数时（点"开始游戏"大按钮）默认进游戏一
function startExperience(gameNo) {
  if (!ensureCamera()) return;
  select("#intro").hide();
  if (gameNo === 2) startGame2();
  else if (gameNo === 3) startGame3();
  else startGame1();
}

// 退回封面（封面就是选游戏的地方，摄像头不关，再点能立刻进）
function showMenu() {
  const wasG1 = currentGame === 1;
  gameState = "menu";
  currentGame = 0;
  // 游戏二自动打开的摄像头画面，回封面时收回去（玩家自己按 V 开的不会被关）
  if (g2AutoCamera) { showCamera = false; g2AutoCamera = false; }
  if (wasG1) showCamera = false;      // 游戏一自动开的全屏摄像头，回封面收回
  refreshBestDom();
  select("#intro").style("display", "flex");
}

function hideMenu() {
  select("#intro").hide();
}

function backToIntro() {
  showMenu();
}

// ============ 准备页 ============
// 从菜单点进任意游戏，先到这一页：摄像头铺满屏幕，一个（双人时两个）手框。
// 手进框并稳住不到一秒才真正开始 —— 免得一开局题目已经在掉、倒计时已经在走了。
let readyHoldStart = 0;     // 手停在框里的起始时间（0 = 现在框里没有手）
let readyInBoxes = [];      // 每个框里有没有手，用来分别给框上色

function enterReady() {
  if (!ensureCamera()) return;
  gameState = "ready";
  hideMenu();
  readyHoldStart = 0;
  readyInBoxes = [];
  if (g2AutoCamera) { showCamera = false; g2AutoCamera = false; }
}

// 手框：单人是中间一个竖长方形；游戏二左右各一个 —— 这个玩法本来就要求两人各站一边
function readyBoxes() {
  if (currentGame === 2) {
    const bw = min(width * 0.28, 300);
    const bh = bw * 1.25;
    const y = height * 0.46 - bh * 0.5;
    return [
      { x: width * 0.25 - bw / 2, y: y, w: bw, h: bh },
      { x: width * 0.75 - bw / 2, y: y, w: bw, h: bh },
    ];
  }
  const bw = min(width * 0.44, 480);
  const bh = bw * 1.15;
  return [{ x: (width - bw) / 2, y: height * 0.52 - bh * 0.5, w: bw, h: bh }];
}

function updateReady() {
  const now = millis();
  readyInBoxes = readyBoxes().map((b) => {
    for (const h of hands) {
      const p = h[9];   // 用掌心判断，比指尖稳
      if (p && p.x > b.x && p.x < b.x + b.w && p.y > b.y && p.y < b.y + b.h) return true;
    }
    return false;
  });
  // 双人时两个框都得有手（一个人举两只手也算，方便自己单独测）
  if (!readyInBoxes.every(Boolean)) { readyHoldStart = 0; return; }
  if (readyHoldStart === 0) readyHoldStart = now;
  if (now - readyHoldStart > 900) beginCurrentGame();
}

function beginCurrentGame() {
  if (currentGame === 1) beginGame1();
  else if (currentGame === 2) beginGame2();
  else if (currentGame === 3) beginGame3();
}

function drawReady() {
  const now = millis();
  // 准备页不铺摄像头画面：黑底 + 四角框 + 文字。
  // 手有没有进框，靠括号变绿来提示，不靠看自己。
  background(15, 13, 11);
  const boxes = readyBoxes();
  const ok = readyHoldStart > 0;
  const two = currentGame === 2;

  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const got = ok || readyInBoxes[i];
    // 四角括号：橙红 = 还没看到手，绿 = 这只手已经就位
    const c = got ? [110, 200, 110] : [232, 108, 84];
    const L = 34;
    noFill();
    stroke(c[0], c[1], c[2]);
    strokeWeight(3);
    line(b.x, b.y + L, b.x, b.y);
    line(b.x, b.y, b.x + L, b.y);
    line(b.x + b.w - L, b.y, b.x + b.w, b.y);
    line(b.x + b.w, b.y, b.x + b.w, b.y + L);
    line(b.x, b.y + b.h - L, b.x, b.y + b.h);
    line(b.x, b.y + b.h, b.x + L, b.y + b.h);
    line(b.x + b.w - L, b.y + b.h, b.x + b.w, b.y + b.h);
    line(b.x + b.w, b.y + b.h - L, b.x + b.w, b.y + b.h);
    noStroke();
  }

  // 标题与说明（放在框上方，离框留一点空）
  const topY = boxes[0].y;
  textAlign(CENTER, BOTTOM);
  fill(250, 244, 230);
  textSize(two ? 24 : 26);
  text(ok ? "开始！" : (two ? "两人各站一边，各举一只手" : "把手举进框里"), width / 2, topY - 54);
  fill(202, 188, 166);
  textSize(14);
  text(ok ? "马上开始…" : (two ? "看画面里能看到自己的手，就站好了" : "退后一步，让画面能看到手肘以上"), width / 2, topY - 32);

  // 稳住计时条
  if (ok) {
    const p = constrain((now - readyHoldStart) / 900, 0, 1);
    const pw = min(width * 0.24, 260);
    const px = width / 2 - pw / 2;
    const py = boxes[0].y + boxes[0].h + 30;
    noStroke();
    fill(250, 244, 230, 36);
    rect(px, py, pw, 5, 3);
    fill(110, 200, 110);
    rect(px, py, pw * p, 5, 3);
  }

  // 手机上不一定有实体键盘：画一个能点的入口，手没被识别到时也有路可走
  const bbw = min(width * 0.52, 250), bbh = 46;
  const bbx = width / 2 - bbw / 2, bby = height - 118;
  noFill();
  stroke(150, 140, 126, 190);
  strokeWeight(1.2);
  rect(bbx, bby, bbw, bbh, bbh / 2);
  noStroke();
  fill(225, 214, 198);
  textSize(16);
  textAlign(CENTER, CENTER);
  text("直接开始", width / 2, bby + bbh / 2);

  // 三件事一行：摄像头有没有画面、模型加载好没有、现在看到几只手。
  // 手机上没有反应时，这几行字能直接指出是哪一环卡住了
  const camLive = video && video.elt && video.elt.readyState >= 2;
  const stTxt = (camLive ? "摄像头 ✓" : "摄像头 ✗") + "   ·   " +
                (gestureRecognizer ? "模型 ✓" : "模型 加载中") + "   ·   " +
                (hands.length ? ("看到 " + hands.length + " 只手") : "还没看到手");
  fill(176, 164, 144);
  textSize(12);
  text(stTxt, width / 2, height - 62);

  // 底部提示
  fill(150, 140, 126);
  textSize(12);
  text("点屏幕任意处也能直接开始", width / 2, height - 30);
}

// ============ 游戏二「双人 PK」============
// 规则：屏幕中间一条中线，两个人各站一边。屏幕出一个手势，两人跟着出"一样"的手势。
// 先做对的一方 +1（抢的就是快）；做错这一轮该边就不能再答了。60 秒结束，比分高者胜。
// 判定用"屏幕左右半边"：手落在画布左半边就算左边玩家，不看它是左手还是右手
// —— 两个人各出一只右手很常见，MediaPipe 的 Left/Right 在这里根本不靠谱。
const G2P_TIME = 60;                 // 一局秒数
const G2P_ROUND0 = 3.0;              // 首轮时限（秒）
const G2P_ROUND_MIN = 1.5;           // 最快时限（秒）
const G2P_PHASE1 = 30;               // 前 30 秒是第 1 段（两边同一个题），之后转第 2 段（各出各的）

let g2pEndT = 0;                     // 整局结束时间
let g2pTargetL = "rock";             // 左边这一轮的目标
let g2pTargetR = "scissors";         // 右边这一轮的目标（第 2 段和左边不同）
let g2pRoundStartT = 0;              // 本轮开始时间（本轮内发生的手势动作才算数）
let g2pRoundLen = 3;                 // 本轮时限（秒）
let g2pRoundIdx = 0;                 // 第几轮
// 双人 PK 的一副配色：左边青、右边橙（跟整站同一套色）
const G2P_C_L = [79, 232, 245];
const G2P_C_R = [240, 178, 95];
let g2pScoreL = 0, g2pScoreR = 0;    // 左右比分
let g2pResL = "idle";                // 本轮该边结果：idle 还没答 / ok 对 / bad 错
let g2pResR = "idle";
let g2pNowL = "none";                // 当前识别到的左/右玩家手势
let g2pNowR = "none";
let g2pActL = { g: "none", t: 0, s: 0 };   // 本轮内左/右玩家"出拳"的时间（手势变化或按键才算一次出拳）
let g2pActR = { g: "none", t: 0, s: 0 };
// 手势稳定器：换手势的过渡帧不能算数，否则"布→石头"中途被抓到"剪刀"就冤判了
let g2pHoldL = { g: "none", t: 0 };
let g2pHoldR = { g: "none", t: 0 };
let g2pCertL = "none";      // 已经确认过的（提交过的）手势，同一个手势不会重复提交
let g2pCertR = "none";
let g2pPhase = 1;           // 1 = 前半段两边同一个题；2 = 后半段各出各的
let g2pStartT = 0;          // 整局开始时间，用来算现在是第几段
let g2pPhaseFlash = 0;      // 段位切换的提示大字
let g2pResT = 0;            // 本轮第一次出结果的时间（用来快点翻页）
let g2pLastL = "none", g2pLastR = "none";
let g2pFlashL = 0, g2pFlashR = 0;    // 判定瞬间的时间戳，用来刷半屏泛光
let g2pFlashOkL = false, g2pFlashOkR = false;
let gameOverReason = "";             // 结算页显示的原因（游戏二 PK 和游戏三共用）
let g2AutoCamera = false;            // 游戏二为了让人看清自己站哪半边，会自动打开摄像头画面

// 键盘兜底：左手 1/2/3，右手 ← / ↑ / →（两个人在同一台电脑上也能量着玩）
const GESTURE_ARROWS = { ArrowLeft: "rock", ArrowUp: "scissors", ArrowRight: "paper" };

function startGame2() {
  currentGame = 2;
  enterReady();
}

function beginGame2() {
  gameState = "playing";
  lastNewRecord = 0;         // 新一局开始，清掉上一局的新纪录标记
  showCamera = true;         // 双人 PK 得看得见自己站在哪半边
  showSkeleton = true;       // 骨架按左右分色：青 = 左边玩家，橙 = 右边玩家
  g2pScoreL = 0;
  g2pScoreR = 0;
  g2pRoundIdx = 0;
  g2pResL = "idle";
  g2pResR = "idle";
  g2pNowL = "none";
  g2pNowR = "none";
  g2pActL = { g: "none", t: 0, s: 0 };
  g2pActR = { g: "none", t: 0, s: 0 };
  g2pLastL = "none";
  g2pLastR = "none";
  g2pHoldL = { g: "none", t: 0 };
  g2pHoldR = { g: "none", t: 0 };
  g2pCertL = "none";
  g2pCertR = "none";
  g2pPhase = 1;
  g2pPhaseFlash = 0;
  g2pResT = 0;
  g2pStartT = millis();
  g2pEndT = millis() + G2P_TIME * 1000;
  // 两个人得看得见自己站在画面哪一边，所以这一关自动打开半透明摄像头（回菜单时自动关）
  if (!showCamera) { showCamera = true; g2AutoCamera = true; }
  startG2PRound();
}

function startG2PRound() {
  g2pRoundIdx++;
  // 时限：每 5 轮缩 0.25 秒，最快 1.5 秒
  g2pRoundLen = max(G2P_ROUND_MIN, G2P_ROUND0 - floor((g2pRoundIdx - 1) / 5) * 0.25);
  // 出的题要"两边手上都没有"，才逼得人必须动一下；
  // 也不能连着两轮同一个，否则举着一个不动就一直得分。
  let pool = GESTURES.filter((x) => x !== g2pNowL && x !== g2pNowR && x !== g2pTargetL);
  if (!pool.length) pool = GESTURES.filter((x) => x !== g2pTargetL);
  if (!pool.length) pool = GESTURES.slice();
  let a = random(pool);
  // 第 1 段：两边同一个题，各自跟着做，先热身
  let b = a;
  if (g2pPhase === 2) {
    // 第 2 段：两边各出各的题，各做各的，互不干扰
    let pool2 = GESTURES.filter((x) => x !== g2pNowR && x !== a);
    if (!pool2.length) pool2 = GESTURES.filter((x) => x !== a);
    b = random(pool2);
  }
  g2pTargetL = a;
  g2pTargetR = b;
  g2pResL = "idle";
  g2pResR = "idle";
  g2pResT = 0;
  g2pRoundStartT = millis();
}

// 一只手的中心横坐标：取 21 个点的平均，比只看手腕点（landmark 0）稳得多。
// 手稍微歪一点时手腕会跑到手掌外面去，用它分左右就会把这只手错分到对面。
function g2pHandX(i) {
  const h = hands[i];
  if (!h || !h.length) return null;
  let s = 0;
  for (let k = 0; k < h.length; k++) s += h[k].x;
  return s / h.length;
}

// 从 hands 里按"手落在屏幕哪半边"分出左右两个玩家，各取置信度最高的那只手
// 置信度低于 0.6 的一律不算：摄像头偶尔认错一下，就会把一整轮直接判死，太冤
function g2pReadSides() {
  const mid = width / 2;
  const cand = [];
  for (let i = 0; i < hands.length; i++) {
    const g = handGestures[i] || "none";
    if (g === "none" || g === "thumb") continue;   // 👍 是游戏一的彩蛋，别在双人 PK 里算成出拳
    const s = handScores[i] || 0;
    if (s < 0.6) continue;
    const x = g2pHandX(i);
    if (x === null) continue;
    cand.push({ x: x, g: g, s: s });
  }
  // 同一只手偶尔会被重复识别成两只，两只手中心挨得极近 → 只留更有把握的那只，
  // 不然一只手会把左右两边一起喂分
  cand.sort((a, b) => b.s - a.s);
  const kept = [];
  for (let i = 0; i < cand.length; i++) {
    if (kept.length && abs(kept[0].x - cand[i].x) < width * 0.09) continue;
    kept.push(cand[i]);
  }
  let gL = "none", sL = 0, gR = "none", sR = 0;
  for (let i = 0; i < kept.length; i++) {
    const c = kept[i];
    if (abs(c.x - mid) < 30) continue;      // 手正压在中线上，分不清，先不算，免得来回横跳
    if (c.x < mid) { if (c.s > sL) { sL = c.s; gL = c.g; } }
    else { if (c.s > sR) { sR = c.s; gR = c.g; } }
  }
  return { L: gL, R: gR, sL: sL, sR: sR };
}

// 某个玩家这一轮出拳了：跟他自己那半边的题比，各算各的对错
function g2pDecide(side, g, now) {
  const ok = g === (side === "L" ? g2pTargetL : g2pTargetR);
  if (g2pResT === 0) g2pResT = now;      // 这一轮第一次出结果的时间，用来决定什么时候换下一题
  if (side === "L") {
    g2pResL = ok ? "ok" : "bad";
    g2pFlashL = now; g2pFlashOkL = ok;
    if (ok) { g2pScoreL++; sfxGood(); } else sfxBad();
  } else {
    g2pResR = ok ? "ok" : "bad";
    g2pFlashR = now; g2pFlashOkR = ok;
    if (ok) { g2pScoreR++; sfxGood(); } else sfxBad();
  }
  // 第 1 段是抢答：谁先做对，这一轮就归他，立刻换下一题（慢的那边没机会再追）
  if (ok && g2pPhase === 1) startG2PRound();
}

// 键盘出拳（没摄像头也能两个人玩）：按一次就算这一轮出了一次拳
function g2pPress(side, g) {
  if (gameState !== "playing" || currentGame !== 2) return;
  if (g === "thumb") return;          // 👍 只在游戏一最后一关有效
  // 手快按在"换轮口"上时别白按：剩余不到 0.14 秒就直接进下一轮，把这一拳算进新轮
  if (millis() - g2pRoundStartT > g2pRoundLen * 1000 - 140) startG2PRound();
  if (side === "L") { g2pActL = { g: g, t: millis(), s: 1 }; g2pNowL = g; g2pCertL = g; }
  else { g2pActR = { g: g, t: millis(), s: 1 }; g2pNowR = g; g2pCertR = g; }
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
  if (line) line.innerHTML = "最佳纪录：照做 <b>" + best.g1 + "</b> · 双人 <b>" + best.g2 + "</b> · 提灯 <b>" + best.g3 + "</b>";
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
  sfxBad();
}

function updateGame2() {
  const now = millis();
  // 先读一次两边此刻的手势（每帧都读，界面上要实时显示各自出了什么）
  const cur = g2pReadSides();
  if (cur.L !== g2pLastL) g2pLastL = cur.L;
  if (cur.R !== g2pLastR) g2pLastR = cur.R;
  g2pNowL = cur.L;
  g2pNowR = cur.R;

  // 手势稳定器：同一个手势连续保持 90 毫秒才算"出拳"。
  // 换手势的那一两帧过渡（布→剪刀→石头）根本来不及稳住，所以不会被当成出拳。
  if (cur.L !== g2pHoldL.g) g2pHoldL = { g: cur.L, t: now };
  if (cur.R !== g2pHoldR.g) g2pHoldR = { g: cur.R, t: now };
  const dL = now - g2pHoldL.t;
  const dR = now - g2pHoldR.t;
  if (cur.L === "none") g2pCertL = "none";
  else if (dL >= 90 && cur.L !== g2pCertL) {
    g2pActL = { g: cur.L, t: now, s: cur.sL };
    g2pCertL = cur.L;
  }
  if (cur.R === "none") g2pCertR = "none";
  else if (dR >= 90 && cur.R !== g2pCertR) {
    g2pActR = { g: cur.R, t: now, s: cur.sR };
    g2pCertR = cur.R;
  }

  // 整局时间到：结算
  if (now >= g2pEndT) {
    gameState = "gameover";
    gameOverReason = g2pScoreL > g2pScoreR ? "左边赢了！"
                    : g2pScoreR > g2pScoreL ? "右边赢了！" : "平局，谁也没服气";
    recordBest(2, max(g2pScoreL, g2pScoreR));
    sfxWin();
    return;
  }

  // 第 1 段 → 第 2 段：到点就换玩法，并弹出提示大字
  const phase = (now - g2pStartT) < G2P_PHASE1 * 1000 ? 1 : 2;
  if (phase !== g2pPhase) {
    g2pPhase = phase;
    g2pPhaseFlash = now;
    startG2PRound();
  }

  // 本轮判定：只有"本轮开始之后"做出的动作才算，手一直举着不动不算（那等于没出拳）
  // 做对就立刻给分（抢的就是快）；做错反而要求这个手势已经稳住 300 毫秒，
  // 这样"手上还没换完"绝不会被冤枉成做错
  if (g2pResL === "idle" && g2pActL.t >= g2pRoundStartT && now - g2pActL.t < 1200) {
    if (g2pActL.g === g2pTargetL) g2pDecide("L", g2pActL.g, now);
    else if (dL >= 300 && g2pActL.s >= 0.68) g2pDecide("L", g2pActL.g, now);
  }
  if (g2pResR === "idle" && g2pActR.t >= g2pRoundStartT && now - g2pActR.t < 1200) {
    if (g2pActR.g === g2pTargetR) g2pDecide("R", g2pActR.g, now);
    else if (dR >= 300 && g2pActR.s >= 0.68) g2pDecide("R", g2pActR.g, now);
  }

  // 换下一题：两边都答完 / 本轮时间到 / 一边答完另一边 0.9 秒还没动静（别干等）
  const roundOver = now - g2pRoundStartT > g2pRoundLen * 1000;
  const bothDone = g2pResL !== "idle" && g2pResR !== "idle";
  const oneDoneStale = (g2pResL !== "idle" || g2pResR !== "idle") && g2pResT > 0 && now - g2pResT > 600;
  if (roundOver || bothDone || oneDoneStale) {
    startG2PRound();
  }
}

function drawGame2() {
  push();
  const now = millis();
  const midX = width / 2;
  const leftTime = max(0, (g2pEndT - now) / 1000);

  // 中线：灰色虚线，把画面一分为二（不压暗画面，两边各自脸色靠自己那半边读）
  stroke(190, 198, 208, 95);
  strokeWeight(2);
  for (let y = 0; y < height; y += 20) line(midX, y, midX, y + 10);
  noStroke();

  // 左右上角：大分数 + 玩家名，颜色就是各自那半边。
  // 分数用默认无衬线体加粗（BOLD），比正文大一大截，扫一眼就读得出来。
  push();
  textStyle(BOLD);
  textSize(72);
  textAlign(LEFT, TOP);
  fill(G2P_C_L[0], G2P_C_L[1], G2P_C_L[2]);
  text(g2pScoreL, 26, 18);
  textAlign(RIGHT, TOP);
  fill(G2P_C_R[0], G2P_C_R[1], G2P_C_R[2]);
  text(g2pScoreR, width - 26, 18);

  // 玩家名小一号、不加粗，别跟数字抢
  textStyle(NORMAL);
  textSize(13);
  textAlign(LEFT, TOP);
  fill(G2P_C_L[0], G2P_C_L[1], G2P_C_L[2]);
  text("玩 家 1", 28, 108);
  textAlign(RIGHT, TOP);
  fill(G2P_C_R[0], G2P_C_R[1], G2P_C_R[2]);
  text("玩 家 2", width - 28, 108);
  pop();

  // 题目卡：第 1 段两边同一题，一张卡居中；第 2 段各出各的，左右各一张（描边各用各的颜色）
  const frac = constrain(1 - (now - g2pRoundStartT) / (g2pRoundLen * 1000), 0, 1);
  // 手机上分数和玩家名占了更宽的一行，卡片往下让开，不然会压住"玩家 1/2"
  const g2CardTop = (width < 520) ? 134 : 96;
  if (g2pPhase === 1) {
    // 手机上 360 宽会顶到屏幕边，卡宽跟着屏宽收，高度按同比例
    const cw = min(360, width * 0.86);
    drawG2Card(midX, g2CardTop, cw, cw * 0.489, g2pTargetL, color(238, 236, 230), frac);
  } else {
    // 两张并排：各占半边的 86%，再往中间留出中线两侧的空隙
    const cw = min(300, width * 0.43);
    drawG2Card(midX * 0.5, g2CardTop, cw, cw * 0.56, g2pTargetL, color(G2P_C_L[0], G2P_C_L[1], G2P_C_L[2]), frac);
    drawG2Card(midX * 1.5, g2CardTop, cw, cw * 0.56, g2pTargetR, color(G2P_C_R[0], G2P_C_R[1], G2P_C_R[2]), frac);
  }

  // 左右两侧各自的实时状态
  g2pDrawSide(midX * 0.5, "L");
  g2pDrawSide(midX * 1.5, "R");

  // 每只手都标一个小圆牌：这只手现在算哪一边的（一个人举两只手单独测时最容易搞混）
  for (let i = 0; i < hands.length; i++) {
    if (hands[i].length < 21) continue;
    const hx = g2pHandX(i);
    if (hx === null) continue;
    const hy = hands[i][9].y;
    const isLeft = hx < midX;
    const c = isLeft ? G2P_C_L : G2P_C_R;
    noStroke();
    fill(c[0], c[1], c[2], 228);
    circle(hx, hy, 26);
    fill(10, 14, 18); textSize(12); textAlign(CENTER, CENTER);
    text(isLeft ? "1" : "2", hx, hy - 1);
  }

  // 整局剩余时间：贴着顶边一条细线（比分在它下面），最后 10 秒转红
  const timeFrac = constrain(leftTime / G2P_TIME, 0, 1);
  noStroke();
  fill(38, 44, 52);
  rect(0, 0, width, 10);
  fill(leftTime <= 10 ? color(232, 90, 80) : color(238, 236, 230));
  rect(0, 0, width * timeFrac, 10);

  // 左下角两个圆钮：重玩 / 返回封面（键盘 R / M 照样能用，钮上悬停会提示）
  drawHudRoundBtn(0, "↻", "重玩这一局 （R）");
  drawHudRoundBtn(1, "←", "返回封面 （M）");

  // 第 1 段转第 2 段时，屏幕中间弹一下大字，别让人莫名其妙
  if (g2pPhaseFlash > 0 && now - g2pPhaseFlash < 1500) {
    const a = 255 * constrain(1 - (now - g2pPhaseFlash - 900) / 600, 0, 1);
    textAlign(CENTER, CENTER);
    fill(20, 26, 36, a * 0.75);
    noStroke();
    rect(0, height * 0.40, width, 92);
    fill(255, 200, 120, a); textSize(30);
    text("第 2 段 · 各出各的题！", midX, height * 0.40 + 46);
  }
  pop();
}

// 双人 PK 的题目卡：emoji + 手势名 + 本轮剩余时间条（描边用这一侧的顔色）
function drawG2Card(cx, top, w, h, g, strokeCol, frac) {
  push();
  noStroke();
  fill(8, 8, 10, 238);
  rect(cx - w / 2, top, w, h, 20);
  stroke(strokeCol);
  strokeWeight(3);
  noFill();
  rect(cx - w / 2, top, w, h, 20);

  textAlign(CENTER, CENTER);
  noStroke();
  fill(255);
  textSize(min(w * 0.23, 78));
  text(GESTURE_EMOJI[g], cx, top + h * 0.34);
  textSize(min(w * 0.11, 34));
  text(GESTURE_NAMES[g], cx, top + h * 0.67);

  // 本轮剩余时间：白条，只剩不到三成时转红
  const bw = w - 40, bh = 11, by = top + h - 26;
  noFill();
  stroke(238, 236, 230, 200);
  strokeWeight(2);
  rect(cx - bw / 2, by, bw, bh, 6);
  noStroke();
  if (frac > 0.02) {
    fill(frac < 0.3 ? color(230, 88, 78) : color(240, 238, 232));
    rect(cx - bw / 2 + 2, by + 2, (bw - 4) * frac, bh - 4, 4);
  }
  pop();
}

// 一侧玩家的底色与判定反馈。中间不放 emoji、不写文字 —— 手就在摄像头里，骨架本身已经分了色
function g2pDrawSide(cx, side) {
  const now = millis();
  const isL = side === "L";
  const flashT = isL ? g2pFlashL : g2pFlashR;
  const flashOk = isL ? g2pFlashOkL : g2pFlashOkR;
  const c = isL ? G2P_C_L : G2P_C_R;
  const x0 = isL ? 0 : width / 2;

  // 平时：这半边压一层几乎是本色的极淡底色，左右归属一直成立，但完全不影响看镜头
  noStroke();
  fill(c[0], c[1], c[2], 10);
  rect(x0, 0, width / 2, height);

  // 判定瞬间：做对 → 这整半边亮起自己的颜色（半透明，镜头照样透得出来）
  //           做错 → 压一层很淡的暗红，别做得像报警
  if (now - flashT < 520) {
    const t = 1 - (now - flashT) / 520;
    noStroke();
    if (flashOk) fill(c[0], c[1], c[2], 92 * t);
    else fill(190, 70, 60, 52 * t);
    rect(x0, 0, width / 2, height);
  }
}

function drawGameOver2() {
  push();
  fill(8, 9, 11, 224);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  const lWin = g2pScoreL > g2pScoreR;
  const rWin = g2pScoreR > g2pScoreL;
  const cL = color(G2P_C_L[0], G2P_C_L[1], G2P_C_L[2]);
  const cR = color(G2P_C_R[0], G2P_C_R[1], G2P_C_R[2]);
  // 赢的那一方用自己的颜色说话
  fill(lWin ? cL : rWin ? cR : color(238, 236, 230));
  textSize(42);
  text(lWin ? "玩家 1 赢" : rWin ? "玩家 2 赢" : "平局", width / 2, height / 2 - 178);
  // 比分：左青右橙，中间一个灰冒号
  textSize(72);
  fill(cL); text(g2pScoreL, width / 2 - 86, height / 2 - 94);
  fill(cR); text(g2pScoreR, width / 2 + 86, height / 2 - 94);
  fill(150, 150, 150); textSize(32); text(":", width / 2, height / 2 - 98);
  if (lastNewRecord === 2) { fill(234, 190, 92); textSize(20); text("★ 本机最高分 " + best.g2, width / 2, height / 2 - 22); }
  fill(160, 155, 145); textSize(14);
  text("前 " + G2P_PHASE1 + " 秒抢同一题 · 之后各做各的", width / 2, height / 2 + 24);
  drawEndButtons("重新挑战", height / 2 + 96);
  pop();
}

// ============ 游戏一 "照做"（模仿挑战）============
// 规则：屏幕显示目标手势，你做出一模一样的手势（单手：1 个；双手：2 个同时）。
// 时间先慢后快，每关 6 个手势，做对 5 个过关（给"未识别到"留容错），总分累计。
const G1_LEVELS = [
  { hands: 1, time: 5, need: 5, label: "单手", mirror: false },
  { hands: 1, time: 4, need: 5, label: "单手", mirror: false },
  { hands: 2, time: 5, need: 5, label: "双手", mirror: false },
  { hands: 2, time: 4, need: 5, label: "双手", mirror: false },
  { hands: 2, time: 4.5, need: 5, label: "双手 · 左右互换", mirror: true },
  { hands: 2, time: 3.5, need: 5, label: "双手 · 互换加速", mirror: true },
];
const G1_TOTAL = 6;                  // 每关手势数

let g1Level = 0;                     // 当前关卡 0..5
let g1Round = 0;                     // 本关第几个目标 0..5
let g1Target = { left: "rock", right: null };
let g1Targets = [];                  // 本关目标序列
let g1Correct = 0;                   // 本关做对数
let g1Score = 0;                     // 累计总分
let g1TimeTotal = 5;
let g1TimeLeft = 5;
let g1State = "intro";               // intro / doing / result / win / lose
let g1StateT = 0;
let g1MatchFrames = 0;               // 双手匹配连续帧数
let g1CoolT = 0;                     // 结算冷却结束时间
let g1NeedRelease = false;           // 结算后需"重新做一次"才能再匹配（防手一直举着自动过关）
let g1GreenT = -99999;               // 上一次做对的时刻：整屏泛一层绿就靠它
let g1PopT = -99999;                 // 换题的时刻：新卡轻轻弹一下
let g1Marks = [];                    // 本关 6 个目标的结果：null 未做 / "ok" 做对 / "miss" 漏掉
let g1Streak = 0;                    // 连对计数（跨关累计，漏一个清零）
let g1RunStartT = 0;                 // 这一局开始的时刻（算总用时）
let g1ClockStarted = false;          // 秒表是否已经起表（第一张卡出现时起）
let g1RunMs = 0;                     // 结束时定格的总用时（毫秒）
let g1CelebT = -99999;               // 一轮 6 个全对的庆祝时刻（整屏放大 + 震动 + 变色）
let g1CelebN = 0;                    // 这次全中几个，用来写"N 连击"
const G1_CELEB_MS = 620;             // 庆祝持续多久

// 用时写成人话：58 秒 / 2 分 05 秒
function g1TimeText(ms) {
  const total = max(0, floor(ms / 1000));
  const m = floor(total / 60);
  const s = total % 60;
  if (m <= 0) return s + " 秒";
  return m + " 分 " + nf(s, 2) + " 秒";
}

// 屏幕右上角那个实时秒表：00:32 / 02:05
function g1ClockText(ms) {
  const total = max(0, floor(ms / 1000));
  return nf(floor(total / 60), 2) + ":" + nf(total % 60, 2);
}

function startGame1() {
  currentGame = 1;
  enterReady();
}

function beginGame1() {
  gameState = "playing";
  lastNewRecord = 0;         // 新一局开始，清掉上一局的新纪录标记
  // 游戏一要看得见自己的手：摄像头全屏 + 骨架默认开（V / K 随时关）
  showCamera = true;
  showSkeleton = true;
  g1GreenT = -99999;
  g1PopT = -99999;
  g1Score = 0;
  g1Level = 0;
  g1Streak = 0;
  g1RunStartT = 0;
  g1ClockStarted = false;
  g1RunMs = 0;
  g1CelebT = -99999;
  startG1Level();
}

// 关卡开场停留时长：第一关要把三层文字读完，给足一点；后面几关一闪就过，别拖节奏
function g1IntroLen() {
  return g1Level === 0 ? 2400 : 1000;
}

function startG1Level() {
  gameState = "playing";     // 输了按 R 重来本关时，结算页也要一起收起来
  const lv = G1_LEVELS[g1Level];
  g1Round = 0;
  g1Correct = 0;
  g1Marks = [];
  for (let i = 0; i < G1_TOTAL; i++) g1Marks.push(null);
  g1Targets = [];
  // 最后一关多一个彩蛋手势 👍（"棒！"）：前五关只有石头剪刀布，第六关才第一次见到它
  const pool = g1Level >= G1_LEVELS.length - 1 ? GESTURES.concat(["thumb"]) : GESTURES;
  const hasBonus = pool.indexOf("thumb") >= 0;
  for (let i = 0; i < G1_TOTAL; i++) {
    // 相邻两个目标不能完全一样：否则手一直举着不动就能白拿下一个，也让人分不清是"又出一题"还是"没反应"
    let t = null, guard = 0;
    do {
      // 彩蛋固定放在第 3 题：开局就出太突兀，放中间正好"前面都顺、突然来一个新东西"
      const left = (hasBonus && i === 2) ? "thumb" : random(pool);
      let right = null;
      if (lv.hands === 2) {
        // 左右一定不同：双手关如果两边一样，"同时做两个手势"就没有意义了
        do { right = random(pool); } while (right === left);
      }
      // 镜面关：把"左手该做的"和"右手该做的"直接对调。
      // 这样判定和绘制都不用改，屏幕上左边的圈就是左手要做的那个
      t = lv.mirror ? { left: right, right: left } : { left, right };
      guard++;
    } while (guard < 30 && i > 0 &&
             t.left === g1Targets[i - 1].left && t.right === g1Targets[i - 1].right);
    g1Targets.push(t);
  }
  g1State = "intro";
  g1StateT = millis();
}

function nextG1Target() {
  if (g1Round >= G1_TOTAL) {
    const lv = G1_LEVELS[g1Level];
    if (g1Correct >= lv.need) {
      g1Score += 20;                 // 过关奖励
      g1State = "result";
      g1StateT = millis();
      // 一个都没漏：整屏放大、震一下、底色换色，算是"这轮猛"的奖励
      if (g1Correct >= G1_TOTAL) {
        g1CelebT = millis();
        g1CelebN = g1Correct;
        spawnBurst(width / 2, height * 0.5);
      }
      sfxWin();                      // 过关提示音
    } else {
      g1State = "lose";
      g1RunMs = millis() - g1RunStartT;   // 定格用时，结算页不再跟着时间跑
      recordBest(1, g1Score);        // 本关结束即纪录本局总分
      sfxBad();
      // 交给结算页：不设 gameover 的话画面会停在最后那一帧，看着像卡死
      gameState = "gameover";
    }
    return;
  }
  g1Target = g1Targets[g1Round];
  g1TimeTotal = G1_LEVELS[g1Level].time;
  g1TimeLeft = g1TimeTotal;
  g1MatchFrames = 0;
  // 秒表从"第一张卡真正出现"那一刻起走，不把关卡开场的准备时间算进去；
  // 只有本局第一次出题才起表，换关 / 重玩本关都接着上一次的时间往下走
  if (!g1ClockStarted) {
    g1RunStartT = millis();
    g1ClockStarted = true;
  }
  // 冷却只留 150ms：纯粹防"同一帧连续结算"，再长就会让人觉得自己明明比对了却没反应
  g1CoolT = millis() + 150;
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
    if (now - g1StateT > g1IntroLen()) nextG1Target();
  } else if (g1State === "doing") {
    g1TimeLeft = g1TimeTotal - (now - g1StateT) / 1000;
    if (g1TimeLeft <= 0) {
      g1Marks[g1Round] = "miss";
      g1Streak = 0;                  // 漏一个，连对归零
      g1Round++;
      nextG1Target();
      return;
    }
    if (now >= g1CoolT && checkG1Match()) {
      g1Correct++;
      g1Marks[g1Round] = "ok";
      g1Streak++;
      // 连对 3 个起每个多给分，最多多给 10 分（连对 8 个封顶）——给"稳住不要抖"一个理由
      const bonus = g1Streak >= 3 ? min((g1Streak - 2) * 2, 10) : 0;
      g1Score += 10 + bonus;
      sfxGood();                     // 做对提示音
      g1NeedRelease = true;   // 结算后必须"重新做一次"才能再匹配（防手一直举着自动连过）
      // 做对就立刻换下一题，不等进度条走完：
      // 反馈全部交给颜色——整屏泛一层绿、卡片边框变绿并弹一下，一个字的解释都不写
      g1GreenT = now;
      g1PopT = now;
      spawnBurst(width / 2, 200);
      g1Round++;
      nextG1Target();
      return;
    }
  } else if (g1State === "result") {
    // 过关不再占一屏：留 0.6 秒让绿闪退干净，然后直接进下一关
    if (now - g1StateT > 600) {
      if (g1Level >= G1_LEVELS.length - 1) {
        g1State = "win";
        g1RunMs = millis() - g1RunStartT;   // 定格总用时
        recordBest(1, g1Score);      // 全通关：纪录总分
        gameState = "gameover";      // 进结算页，否则最后一关会停在原地像卡死
      } else {
        g1Level++;
        startG1Level();
      }
    }
  }
}

// 顶部题目卡（学 mid-air 的任务卡）：大 emoji → 手势名 → 第几个 → 剩余时间条。
// 一题只有这一张卡，一张卡只放这四样东西。
function drawG1Card(cx, top, w, h, g, popAmt) {
  push();
  textAlign(CENTER, CENTER);
  // 换题瞬间弹一下：以卡片中心为基准放大 5% 再回落
  translate(cx, top + h / 2);
  scale(1 + popAmt * 0.05);
  translate(-cx, -(top + h / 2));

  const x0 = cx - w / 2;
  noStroke();
  fill(8, 8, 10, 240);
  rect(x0, top, w, h, 22);

  // 白描边；做对的那一下整圈变绿
  const ok = constrain(1 - (millis() - g1GreenT) / 450, 0, 1);
  stroke(lerpColor(color(238, 236, 230), color(150, 210, 130), ok));
  strokeWeight(3);
  noFill();
  rect(x0, top, w, h, 22);

  // emoji：卡里最大的一件东西
  noStroke();
  fill(255);
  textSize(min(w * 0.19, 74));
  text(GESTURE_EMOJI[g], cx, top + h * 0.28);

  // 手势名
  textSize(min(w * 0.10, 34));
  text(GESTURE_NAMES[g], cx, top + h * 0.60);

  // 第几个
  fill(178, 174, 166);
  textSize(13);
  text("第 " + (g1Round + 1) + " / " + G1_TOTAL + " 个", cx, top + h * 0.78);

  // 剩余时间条：白色描边胶囊 + 白色填充；只剩 3 秒才转红提醒
  const frac = constrain(g1TimeLeft / g1TimeTotal, 0, 1);
  const bw = w - 44, bh = 12, by = top + h - 30;
  noFill();
  stroke(238, 236, 230, 210);
  strokeWeight(2);
  rect(cx - bw / 2, by, bw, bh, 6);
  noStroke();
  if (frac > 0.015) {
    fill(g1TimeLeft <= 3 ? color(230, 88, 78) : color(240, 238, 232));
    rect(cx - bw / 2 + 2, by + 2, (bw - 4) * frac, bh - 4, 4);
  }
  pop();
}

// 双手关的长卡：把两张卡并成一张，两个手势左右分开、中间一个加号，读作"左手 + 右手"。
// 这里不写手势名——两只手并排摆着，一眼就认得出——把省下来的地方全给 emoji
function drawG1CardPair(cx, top, w, h, gL, gR, popAmt) {
  push();
  textAlign(CENTER, CENTER);
  translate(cx, top + h / 2);
  scale(1 + popAmt * 0.05);
  translate(-cx, -(top + h / 2));

  const x0 = cx - w / 2;
  noStroke();
  fill(8, 8, 10, 240);
  rect(x0, top, w, h, 22);

  // 白描边；做对的那一下整圈变绿（和单张卡同一套反馈）
  const ok = constrain(1 - (millis() - g1GreenT) / 450, 0, 1);
  stroke(lerpColor(color(238, 236, 230), color(150, 210, 130), ok));
  strokeWeight(3);
  noFill();
  rect(x0, top, w, h, 22);

  // 两个 emoji 对称摆在中间两侧，加号落在正中央
  noStroke();
  fill(255);
  textSize(min(w * 0.19, 100));
  text(GESTURE_EMOJI[gL], cx - w * 0.20, top + h * 0.42);
  text(GESTURE_EMOJI[gR], cx + w * 0.20, top + h * 0.42);

  fill(234, 190, 92);
  textStyle(BOLD);
  textSize(52);
  text("+", cx, top + h * 0.42);
  textStyle(NORMAL);

  // 第几个
  fill(178, 174, 166);
  textSize(13);
  text("第 " + (g1Round + 1) + " / " + G1_TOTAL + " 个", cx, top + h * 0.80);

  // 剩余时间条：白色描边胶囊 + 白色填充；只剩 3 秒才转红提醒
  const frac = constrain(g1TimeLeft / g1TimeTotal, 0, 1);
  const bw = w - 56, bh = 12, by = top + h - 30;
  noFill();
  stroke(238, 236, 230, 210);
  strokeWeight(2);
  rect(cx - bw / 2, by, bw, bh, 6);
  noStroke();
  if (frac > 0.015) {
    fill(g1TimeLeft <= 3 ? color(230, 88, 78) : color(240, 238, 232));
    rect(cx - bw / 2 + 2, by + 2, (bw - 4) * frac, bh - 4, 4);
  }
  pop();
}

function drawGame1() {
  push();
  const celebDt = millis() - g1CelebT;
  const lv = G1_LEVELS[g1Level];
  // 摄像头没画面时铺深黑，别露出画布那层暖褐底色（那是提灯照影的场景色）
  const camLive = showCamera && video && video.elt && video.elt.readyState >= 2;
  if (!camLive) { noStroke(); fill(10, 10, 10); rect(0, 0, width, height); }
  textAlign(CENTER, TOP);

  if (g1State === "intro") {
    // 关卡开场：学 mid-air 的 Stage 开屏——三层文字，从"这是什么性质"到"第几关"再到"一句规则"。
    // 摄像头画面先压暗到几乎黑，只留人影轮廓，文字才压得住。
    const t = constrain((millis() - g1StateT) / g1IntroLen(), 0, 1);
    const secTxt = (lv.time % 1 === 0) ? String(lv.time) : lv.time.toFixed(1);
    noStroke();
    fill(6, 5, 4, 196);
    rect(0, 0, width, height);
    textAlign(CENTER, TOP);

    // 顶部小卡：红色问号 + 准备 + 1.5 秒进度条（进度条走完就出第一个手势）
    const cw = 250, ch = 84, cyTop = 24;
    const cx0 = width / 2 - cw / 2;
    fill(10, 10, 12, 226);
    rect(cx0, cyTop, cw, ch, 14);
    noFill();
    stroke(238, 236, 230, 185);
    strokeWeight(2);
    rect(cx0, cyTop, cw, ch, 14);
    noStroke();
    fill(226, 104, 82);
    textSize(24);
    text("?", width / 2, cyTop + 5);
    fill(206, 198, 186);
    textSize(12);
    text("准 备", width / 2, cyTop + 36);
    fill(58, 54, 48);
    rect(cx0 + 16, cyTop + ch - 16, cw - 32, 5, 3);
    fill(240, 238, 232);
    rect(cx0 + 16, cyTop + ch - 16, (cw - 32) * t, 5, 3);

    // 中间三层：性质标签（黄小字）→ 关卡号（白巨字）→ 规则（灰小字）
    const midY = height * 0.52;
    fill(234, 190, 92);
    textSize(15);
    text(lv.label + " · 每个 " + secTxt + " 秒", width / 2, midY - 96);
    fill(255);
    textSize(70);
    text("第 " + (g1Level + 1) + " 关", width / 2, midY - 72);
    fill(196, 188, 174);
    textSize(16);
    text("共 " + G1_TOTAL + " 个手势 · 做对 " + lv.need + " 个即可", width / 2, midY + 20);
    pop();
    return;
  }

  // 做对的那一下：整屏泛一层绿，半透明所以还能看见镜头里的自己，0.45 秒淡掉
  const gt = millis() - g1GreenT;
  if (gt < 450) {
    noStroke();
    fill(108, 226, 138, 96 * (1 - gt / 450));
    rect(0, 0, width, height);
  }

  // 左上只留两样：第几关 + 分数。解释性文字一律不写。
  // 手机屏窄，整套 HUD 按比例收一点，另外卡片要整体下移让开这一行（见下面的 cardTop）
  const hk = min(1, width / 520);
  textAlign(LEFT, TOP);
  fill(234, 190, 92);
  textSize(13 * hk);
  text("第 " + (g1Level + 1) + " 关", 22, 20);
  // 分数跟游戏二一样：大、粗，颜色是本作那个青
  textStyle(BOLD);
  fill(79, 232, 245);
  textSize(58 * hk);
  text(g1Score, 22, 34);
  textStyle(NORMAL);
  fill(79, 232, 245, 170);
  textSize(11);
  text("分", 24, 34 + 58 * hk + 12);

  // 右上角：这一局的总用时，一直在走（像秒表）。没起表（还在关卡开场）就先不画。
  // 颜色用和左上一模一样的青，两角是同一套信息
  if (g1ClockStarted) {
    textAlign(RIGHT, TOP);
    textStyle(BOLD);
    fill(79, 232, 245);
    textSize(36 * hk);
    text(g1ClockText(millis() - g1RunStartT), width - 22, 12);
    textStyle(NORMAL);
    fill(79, 232, 245, 170);
    textSize(11);
    text("用 时", width - 22, 12 + 36 * hk + 10);
  }

  // 顶部题目卡：题目就是这一张卡，手势、第几个、剩余时间都在里面
  if (g1State === "doing") {
    const popAmt = constrain(1 - (millis() - g1PopT) / 260, 0, 1);
    // 手机竖屏只有 5% 的边，左上分数必然被卡片压住：整套 HUD 占顶部一行，卡片往下让开
    const cardTop = (width < 520) ? 96 : 16;
    if (lv.hands === 1) {
      // 卡宽跟着屏幕走：手机上 384 就装不下了，比例一缩高度也跟着缩，里面是相对布局
      const cw = min(384, width * 0.90);
      drawG1Card(width / 2, cardTop, cw, cw * 0.536, g1Target.left, popAmt);
    } else {
      const cw = min(520, width * 0.90);
      drawG1CardPair(width / 2, cardTop, cw, cw * 0.419, g1Target.left, g1Target.right, popAmt);
    }
  }

  // 全对的庆祝：底色在两色之间来回换（青 / 白闪），配上中间一句"N 连击！"
  if (celebDt < G1_CELEB_MS) {
    const ck = 1 - celebDt / G1_CELEB_MS;
    noStroke();
    if (floor(celebDt / 80) % 2 === 0) fill(79, 232, 245, 62 * ck);
    else fill(255, 255, 255, 40 * ck);
    rect(0, 0, width, height);

    push();
    translate(width / 2, height * 0.62);
    scale(1 + 0.2 * sin(ck * PI));
    textAlign(CENTER, CENTER);
    textStyle(BOLD);
    fill(255, 255, 255, 255 * min(1, ck * 2.2));
    textSize(54);
    text(g1CelebN + " 连击！", 0, 0);
    textStyle(NORMAL);
    pop();
  }

  // 过关：不写"过关"两个字、也不单独占一屏，只留一层很快退干净的绿，
  // 0.6 秒后直接进下一关的开场。节奏靠颜色交代，不靠文字
  // （全对的那一关例外：绿罩让给上面的庆祝，不然两种颜色叠在一起发灰）
  if (g1State === "result" && celebDt >= G1_CELEB_MS) {
    const a = 100 * constrain(1 - (millis() - g1StateT) / 600, 0, 1);
    noStroke();
    fill(108, 226, 138, a);
    rect(0, 0, width, height);
  }
  pop();
}

function drawGameOver1() {
  push();
  fill(10, 14, 20, 215);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);

  // 照 mid-air 结算页的层级：状态 → 超粗的用时 → 总分另起一行 → 小说明 → 按钮。
  // 用时最大最亮，是这页真正想给人看的东西；总分退到第二行
  const cy0 = height / 2 - 200;
  const cy1 = height / 2 - 120;
  const cy2 = height / 2 - 56;
  const cy3 = height / 2 - 8;
  const cy4 = height / 2 + 30;

  if (g1State === "win") {
    textStyle(BOLD);
    fill(150, 210, 130); textSize(44);
    text("成功通关！", width / 2, cy0);
    fill(255); textSize(58);
    text("用时 " + g1ClockText(g1RunMs), width / 2, cy1);
    fill(79, 232, 245); textSize(34);
    text("总分 " + g1Score, width / 2, cy2);
    textStyle(NORMAL);
  } else {
    textStyle(BOLD);
    fill(240, 130, 100); textSize(44);
    text("本关失败", width / 2, cy0);
    fill(255); textSize(58);
    text("用时 " + g1ClockText(g1RunMs), width / 2, cy1);
    fill(79, 232, 245); textSize(34);
    text("总分 " + g1Score, width / 2, cy2);
    textStyle(NORMAL);
    fill(196, 188, 174); textSize(16);
    text("第 " + (g1Level + 1) + " 关做对 " + g1Correct + "/" + G1_TOTAL + " 个 · 需要 " + G1_LEVELS[g1Level].need + " 个", width / 2, cy3);
  }
  if (lastNewRecord === 1) { fill(234, 190, 92); textSize(20); text("★ 新纪录！", width / 2, cy4); }
  drawEndButtons("重新挑战", cy4 + 76);
  pop();
}

// ============ 封面背景：点阵 + 连线 ============
// 黑底上撒一层很淡的小点：大部分暖橙、少量青色，缓慢往上飘 + 轻微左右摆。
// 邻近的点之间拉一条极淡的线，鼠标靠近时点会被推开、并朝光标拉出一条线，移开后慢慢收回。
// 从"每个点贴一张会化开的模糊光斑"改成"小而锐的实心点 + 稀疏的连线"：
// 光斑叠在一起会整片发虚，锐点才有参照图那种空气感 —— 靠留白和线，不靠柔光。
let dust = [];
const DUST_MAX = 96;           // 点数上限
const DUST_LINK = 62;          // 点与点之间连线的最大距离（连太多会变成一张网）
const DUST_NEAR = 200;         // 鼠标影响半径
const DUST_LEASH = 0.5;         // 只有半径一半以内的点才和光标连线；被推出去就断

function initDust() {
  dust = [];
  let n = Math.round((windowWidth * windowHeight) / 11000);
  if (n > DUST_MAX) n = DUST_MAX;
  if (n < 40) n = 40;
  for (let i = 0; i < n; i++) dust.push(makeDust(random(windowHeight)));
}

function makeDust(y) {
  return {
    x: random(windowWidth),
    y: y === undefined ? windowHeight + random(80) : y,
    r: random(1.1, 2.4),                 // 半径：直径 2.2~4.8px，边缘是硬的
    vy: random(-0.20, -0.05),
    sway: random(8, 26),
    phase: random(TWO_PI),
    speed: random(0.006, 0.016),
    alpha: random(110, 220),
    cool: random(1) < 0.22,              // 青点只做点缀，主角仍是暖橙
    ox: 0,                               // 被鼠标推开的位移，逐帧衰减回零
    oy: 0,
  };
}

function drawIntroDust() {
  const mx = mouseX;
  const my = mouseY;
  const px = [];
  const py = [];

  // 先算这一帧每个点的位置：自己往上飘 + 摆动 + 被鼠标推开的残留位移
  for (let i = 0; i < dust.length; i++) {
    const d = dust[i];
    d.y += d.vy;
    d.phase += d.speed;
    if (d.y < -24) {
      const nd = makeDust();
      nd.y = height + 20;
      dust[i] = nd;
      continue;
    }
    const dx = d.x + sin(d.phase) * d.sway + d.ox - mx;
    const dy = d.y + d.oy - my;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist < DUST_NEAR && dist > 0.001) {
      const k = 1 - dist / DUST_NEAR;
      // 固定底力 + 越近越猛：点会被真的推开几十上百像素，而不是原地晃两下。
      // 回位靠下面的衰减，所以是"跑开 → 慢慢飘回来"，不是弹回来
      const f = 0.45 + 1.1 * k;
      d.ox += (dx / dist) * f;
      d.oy += (dy / dist) * f;
    }
    d.ox *= 0.99;
    d.oy *= 0.99;
    px[i] = d.x + sin(d.phase) * d.sway + d.ox;
    py[i] = d.y + d.oy;
  }

  push();
  // ① 点与点之间的细线：先画线，点压在线上面
  strokeWeight(1);
  for (let i = 0; i < dust.length; i++) {
    for (let j = i + 1; j < dust.length; j++) {
      const ddx = px[i] - px[j];
      const ddy = py[i] - py[j];
      const dd = ddx * ddx + ddy * ddy;
      if (dd > DUST_LINK * DUST_LINK) continue;
      const k = 1 - Math.sqrt(dd) / DUST_LINK;   // 越近越实
      if (dust[i].cool || dust[j].cool) stroke(79, 232, 245, 20 * k);
      else stroke(228, 169, 93, 22 * k);
      line(px[i], py[i], px[j], py[j]);
    }
  }

  // ② 鼠标附近的点朝光标拉一条线：就是"伸出来连到箭头"的那一下。
  // 只连半径一半以内的点 —— 它们随后会被推开，一推出去线就没了，所以线是"断掉"而不是慢慢变淡
  const leash = DUST_NEAR * DUST_LEASH;
  for (let i = 0; i < dust.length; i++) {
    const dx = px[i] - mx;
    const dy = py[i] - my;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist > leash) continue;
    const k = 1 - dist / leash;
    if (dust[i].cool) stroke(79, 232, 245, 100 * k);
    else stroke(228, 169, 93, 110 * k);
    line(px[i], py[i], mx, my);
  }

  // ③ 点本体：实心小圆，边缘是硬的；只有稍大那几个补一圈很淡的光
  noStroke();
  for (let i = 0; i < dust.length; i++) {
    const d = dust[i];
    const a = d.alpha * (0.55 + 0.45 * sin(d.phase * 1.7));   // 明暗呼吸
    const r = d.cool ? 79 : 228;
    const g = d.cool ? 232 : 169;
    const b = d.cool ? 245 : 93;
    fill(r, g, b, a);
    circle(px[i], py[i], d.r * 2);
    if (d.r > 1.9) {
      fill(r, g, b, a * 0.10);
      circle(px[i], py[i], d.r * 6);
    }
  }
  pop();
}

function draw() {
  // 左下角那条 DOM 状态条会压住画布里的圆钮：只在封面显示，进游戏就收起来
  syncInGameClass();
  // 设置面板的实时状态每 20 帧刷新一次（面板关闭时函数内部直接跳过，不写 DOM）
  if (frameCount % 20 === 0) updateSettingsPanel(false);
  // 封面：画布清成透明，只画浮尘，真正的封面是压在上面的 DOM
  if (gameState === "menu") {
    clear();
    drawIntroDust();
    if (started) {
      handsUpdated = false;
      updateHands();
      push();
      textAlign(CENTER, TOP);
      fill(handStatusColor(0)); textSize(16);
      text("识别： " + handStatusText(0), width / 2, 16);
      pop();
    }
    return;
  }
  background(26, 21, 16);
  if (!started) return;
  handsUpdated = false;   // 每帧重置：等 updateHands 拿到新画面才置 true
  updateHands();
  // 准备页：摄像头全屏 + 手框，手进了框才开始，所以要在画摄像头之前拦下来
  if (gameState === "ready") { updateReady(); drawReady(); return; }
  // 面部追踪只给第三关用：别的界面开着它只会白白吃掉帧率，手势识别就跟着变卡
  if (currentGame === 3) updateFace();
  // 游戏一：一轮全对的庆祝要连摄像头画面一起胀开，所以缩放抖动得包在画摄像头之前，
  // 不然只有卡片和分数在动，看起来像贴纸在晃而不是屏幕在震
  let g1CelebPush = false;
  if (currentGame === 1 && gameState === "playing") {
    const cd = millis() - g1CelebT;
    if (cd < G1_CELEB_MS) {
      const ck = 1 - cd / G1_CELEB_MS;
      const amp = 8 * ck;
      push();
      translate(width / 2 + random(-amp, amp), height / 2 + random(-amp, amp));
      scale(1 + 0.055 * sin(ck * PI));
      translate(-width / 2, -height / 2);
      g1CelebPush = true;
    }
  }
  // 游戏二：同样要看自己的手，骨架按左右两边分色
  if (currentGame === 1) {
    if (showCamera) drawCameraFull();
    if (showSkeleton) drawSkeleton();
  } else if (currentGame === 2) {
    if (showCamera) drawCameraFull();
    if (showSkeleton) drawSkeletonSided();
  } else {
    if (showCamera) drawCamera();
    if (showHandTracking) {      // C 键：手势识别线（骨架连线 + 手腕标签，绑定在手上）
      if (showSkeleton) drawSkeleton();
      drawHandLabels();
    }
  }
  updateGesture();
  if (gameState === "playing") {
    if (currentGame === 1) {
      updateG1();
      drawGame1();
      if (g1CelebPush) pop();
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
    fill(234, 190, 92);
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
  // 准备页：空格直接开始，M 退回选择界面，其他键不往下传
  if (gameState === "ready") {
    if (key === " " || keyCode === 32) beginCurrentGame();
    else if (key === "m" || key === "M") showMenu();
    return;
  }
  // 游戏中按 M 随时返回选择界面
  if (gameState === "playing" && (key === "m" || key === "M")) {
    showMenu();
    return;
  }
  // 0：把当前头部位置重设为"正中"（校准偏了时手动纠一次）
  if (gameState === "playing" && currentGame === 3 && (key === "0" || keyCode === 48)) {
    g3RecalCenter();
    return;
  }
  // 键盘兜底：游戏二 PK 时左手 1/2/3、右手 ← / ↑ / →；其他游戏里 1 / 2 / 3 = 石头 / 剪刀 / 布
  if (currentGame === 2 && gameState === "playing") {
    if (GESTURE_KEYS[key]) g2pPress("L", GESTURE_KEYS[key]);
    if (GESTURE_ARROWS[key]) g2pPress("R", GESTURE_ARROWS[key]);
  } else if (GESTURE_KEYS[key]) {
    onGestureChanged(GESTURE_KEYS[key]);
    playerGesture = GESTURE_KEYS[key];
    playerGestureSource = "key";
    playerGestureT = millis();
  }
  if (gameState === "gameover") {
    // 重开不进准备页：手刚才还在画面里，直接重来
    if (key === "r" || key === "R") retryCurrentGame();
    if (key === "m" || key === "M") showMenu();
  }
}

// 准备页：点一下画面 = 直接开始
function mousePressed() {
  if (gameState === "ready") { beginCurrentGame(); return; }
  // 游戏进行中：左下角两个圆钮可点（重玩 / 返回封面）。游戏一沿用原来的结算页按钮，不受影响
  if (gameState === "playing" && currentGame !== 1) {
    if (dist(mouseX, mouseY, hudBtnPos(0).x, hudBtnPos(0).y) < HUD_BTN_R + 5) {
      retryCurrentGame();
      return;
    }
    if (dist(mouseX, mouseY, hudBtnPos(1).x, hudBtnPos(1).y) < HUD_BTN_R + 5) {
      showMenu();
      return;
    }
    // 两个圆钮以外的位置：点一下 = 把当前脑袋位置认作正中（提灯照影专用）
    if (currentGame === 3 && g3State === "playing") g3RecalCenter();
    return;
  }
  if (gameState !== "gameover") return;
  // 主按钮 = 再来一次，次按钮 = 回封面（R / M 两个键照样能用）
  if (insideBtn(btnRetry)) { retryCurrentGame(); return; }
  if (insideBtn(btnHome)) { showMenu(); return; }
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
  initDust();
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
  fallRatio: 0.150,         // 下落速度（画布高度的倍数 / 秒），约 6.5 秒落到地面
  lightBase: 0.22,          // 光圈基准半径（画面短边倍数）：0.26 时直径占了半个屏以上，
                            // 太挡视线，缩到 0.22
  zoomMin: 0.78,            // 脸离得最远时光圈缩小到基准的多少
  zoomMax: 1.42,            // 脸离得最近时光圈放大到基准的多少
  sensX: 0.045,             // 鼻尖横向偏移多少算走到最边（越小越灵敏）
  sensY: 0.020,             // 鼻尖纵向偏移多少算走到最上 / 最下（抬头低头幅度本来就比转头小，
                            // 所以要给得比横向更灵敏，不然"想往上得把头抬很高"）
  faceSmooth: 0.32,         // 光圈跟随的平滑系数（越大越跟手，太小会有"拖着走"的黏滞感）
  zoomSmooth: 0.14,         // 光圈大小变化的平滑系数
  faceDetectEvery: 48,      // 面部检测间隔（毫秒，约 20fps）：提快到 26ms 并没有更好，
                            // landmark 的抖动被喂得更密，反而"起步慢、动起来乱飘"，
                            // 退回 48ms 的稳。手机上 resolveFaceEvery() 再放宽到 56ms
  noseLead: 0.035,          // 速度外推（秒）：只补一点点。原来是 0.065，外推过量会出现
                            // "静止时不动、一动就冲过头"的飘感，这是跟手与稳定的分界线
  bombLitFactor: 0.78,      // 炸弹只有进到光圈中心区才算"照到"
  bombGrace: 800,           // 照到炸弹后，给多久把手松开（毫秒）
  targetLitFactor: 1.10,    // 目标进到光圈这个范围就算"照到"（略大于光圈，多给一点反应时间）
  litGrace: 800,            // 离开光圈的宽限时间（毫秒）：判断用"照到过"而不是"此刻正好在光里"
  scoreBase: 10,            // 每接住一个的基础分
  scoreComboCap: 12,        // 连击加成的上限档数（每档 +2）
};

// ——— 难度阶段 / 星级 / 段位 ———
// 难度按"接住几个"推进：分数会被连击加成放大，用分数推难度容易一下子跳档；
// 按接住的个数走，节奏跟你实际处理掉的目标量一致。
// 后五档会"成串错开"下落（burst: 2）：一个刚出来，另一个更高的随后跟上。
const G3_PHASES = [
  { at: 0,   speedMul: 1.00, bombChance: 0.12, lightMul: 1.00, spawnEvery: 2000, maxItems: 3, burst: 1, tip: "" },
  { at: 8,   speedMul: 1.07, bombChance: 0.15, lightMul: 1.00, spawnEvery: 1860, maxItems: 3, burst: 1, tip: "节奏加快" },
  { at: 18,  speedMul: 1.20, bombChance: 0.19, lightMul: 0.98, spawnEvery: 1620, maxItems: 4, burst: 2, tip: "成串错开落下" },
  { at: 32,  speedMul: 1.35, bombChance: 0.22, lightMul: 0.95, spawnEvery: 1380, maxItems: 5, burst: 2, tip: "光圈收紧" },
  { at: 50,  speedMul: 1.52, bombChance: 0.25, lightMul: 0.92, spawnEvery: 1150, maxItems: 6, burst: 2, tip: "落得更快" },
  { at: 72,  speedMul: 1.70, bombChance: 0.27, lightMul: 0.90, spawnEvery: 950,  maxItems: 7, burst: 2, tip: "越来越密" },
  { at: 100, speedMul: 1.90, bombChance: 0.30, lightMul: 0.88, spawnEvery: 800,  maxItems: 8, burst: 2, tip: "极限" },
];
// 段位按分数走，跟玩家眼睛看到的那个数字是同一套，一眼就知道还差多少分。
// 原来"接住 90 个就是王者"，一局能刷到九千分，段位早就没意义了；
// 现在七档一路铺到 9000 分才算最强王者。
const G3_RANK_LIST = [
  { name: "青铜",     at: 0,     color: [200, 150, 95] },
  { name: "白银",     at: 600,   color: [208, 218, 230] },
  { name: "黄金",     at: 1600,  color: [242, 196, 96] },
  { name: "铂金",     at: 3000,  color: [140, 220, 205] },
  { name: "钻石",     at: 4600,  color: [127, 212, 255] },
  { name: "王者",     at: 6500,  color: [255, 122, 217] },
  { name: "最强王者", at: 9000,  color: [255, 96, 96] },
];
function g3RankIndex() {
  let r = 0;
  for (let i = 0; i < G3_RANK_LIST.length; i++) if (g3Score >= G3_RANK_LIST[i].at) r = i;
  return r;
}
function g3RankName() {
  return G3_RANK_LIST[g3RankIndex()].name;
}

// ——— 段位轨：三格一组，满格直接换下一种形状 ———
// 菱形 3（青铜 → 黄金）→ 五角星 3（铂金 → 王者）→ 皇冠 3（7500 分起冲最强王者）。
// 一次只露三个格子：满三格就整组换形状，比排一排七个小图标更容易一眼看出走到了哪。
// 注意第一组的起点是 100 而不是 0：0 分是开局状态，一进来就亮一格会显得"白送"
const G3_TRACK_GROUPS = [
  { shape: "d", at: [100, 700, 1600] },
  { shape: "s", at: [3000, 4600, 6500] },
  { shape: "c", at: [7500, 8300, 9000] },
];
let g3TrackGi = -1;          // 上一帧是哪一组（换组 = 整排庆祝）
let g3TrackLit = -1;         // 上一帧亮了几格（多亮一格 = 那一格弹一下）
let g3TrackPopT = 0;
let g3TrackPopIdx = -1;
let g3TrackSwapT = 0;
let g3ScoreShown = -1;       // 上一帧画出来的分数（变了就让数字弹一下）
let g3ScorePopT = 0;

function g3TrackState() {
  let gi = 0;
  for (let i = 0; i < G3_TRACK_GROUPS.length; i++) {
    if (g3Score >= G3_TRACK_GROUPS[i].at[0]) gi = i;
  }
  let lit = 0;
  for (const at of G3_TRACK_GROUPS[gi].at) if (g3Score >= at) lit++;
  return { gi: gi, lit: lit };
}

function drawG3RankTrack(cx, cy, gap, size) {
  const st = g3TrackState();
  const now = millis();
  if (st.gi !== g3TrackGi) {
    if (g3TrackGi >= 0) g3TrackSwapT = now;   // 换组才弹整排，开局进场不弹
    g3TrackPopT = 0;
    g3TrackPopIdx = -1;
  } else if (st.lit > g3TrackLit) {
    g3TrackPopT = now;
    g3TrackPopIdx = st.lit - 1;
  }
  g3TrackGi = st.gi;
  g3TrackLit = st.lit;

  const shape = G3_TRACK_GROUPS[st.gi].shape;
  const halfW = gap + size + 14;
  push();
  textAlign(CENTER, CENTER);
  noStroke();
  // 底衬：掉落物会从这一带经过，不垫深色的话，暗格子会跟路过的影子圆盘糊成一片
  fill(10, 9, 8, 175);
  rect(cx - halfW, cy - size - 9, halfW * 2, size * 2 + 18, size + 9);
  for (let i = 0; i < 3; i++) {
    const on = i < st.lit;
    const x = cx + (i - 1) * gap;
    // 刚点亮的那一格：放大弹一下，同时撒一圈金光，用余光都能抓到
    let k = 1, haloA = 0;
    if (i === g3TrackPopIdx && g3TrackPopT > 0) {
      const t = (now - g3TrackPopT) / 460;
      if (t < 1) { k = 1 + 0.55 * (1 - t); haloA = 150 * (1 - t); }
    }
    const ts = (now - g3TrackSwapT) / 520;
    if (ts < 1) k *= 1 + 0.28 * sin(ts * PI);
    push();
    translate(x, cy);
    scale(k);
    noStroke();
    if (haloA > 0) {
      fill(255, 216, 140, haloA);
      ellipse(0, 0, size * 4.6, size * 4.6);
    }
    const litCol = shape === "c" ? color(255, 190, 70) : color(255, 205, 90);
    const dimCol = color(96, 88, 74);   // 未点亮也看得清形状，只是不发光
    if (shape === "d") {
      // 菱形手绘：这个尺寸比字形利落，也不依赖字体里有没有这个字符
      fill(on ? litCol : dimCol);
      quad(0, -size, size * 0.74, 0, 0, size, -size * 0.74, 0);
    } else if (shape === "s") {
      fill(on ? litCol : dimCol);
      textSize(size * 2.05);
      text("★", 0, 0);
    } else {
      fill(on ? litCol : dimCol);
      textSize(size * 2.05);
      text("♛", 0, 0);
    }
    pop();
  }
  pop();
}
// 距下一段还差多少分（mid-air 的 "White Belt — 50 pts to Yellow" 那种写法：
// 只报名字玩家不知道该往哪练，报出还差多少才有目标感）
function g3NextRankHint() {
  const i = g3RankIndex();
  if (i >= G3_RANK_LIST.length - 1) return "已经是最高段位";
  const next = G3_RANK_LIST[i + 1];
  const need = next.at - g3Score;
  return "距" + next.name + "还差 " + need + " 分";
}
function g3RankColor() {
  const c = G3_RANK_LIST[g3RankIndex()].color;
  return color(c[0], c[1], c[2]);
}
let g3Phase = 0;                     // 当前难度阶段（0..3）

function g3PhaseInfo() {
  return G3_PHASES[min(g3Phase, G3_PHASES.length - 1)];
}

// 接住数量跨过某条阶段线时，升一档（只会升，不会降）
function g3CheckPhase(now) {
  let p = 0;
  for (let i = 0; i < G3_PHASES.length; i++) if (g3Caught >= G3_PHASES[i].at) p = i;
  // 只推进难度，不再往屏幕中间报"第 N 阶段 · 节奏加快"：玩家从落得越来越密
  // 自己就能感觉出来，多一行字反而打断视线
  if (p > g3Phase) g3Phase = p;
}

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
let g3NoseVX = 0;           // 鼻尖横向速度（每秒变化量，平滑过）
let g3NoseVY = 0;           // 鼻尖纵向速度
let g3NosePrevT = 0;        // 上一次人脸检测的时刻（算速度用）
let g3NosePrevX = 0;
let g3NosePrevY = 0;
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

// 检测频率：桌面跑满摄像头帧率；手机算力有限，放宽一点，
// 免得人脸检测把 CPU 吃满、整体掉帧，反而更卡
function resolveFaceEvery() {
  return width < 520 ? 56 : G3_CFG.faceDetectEvery;
}

// 面部追踪：只在新的视频帧到来时检测，并限频
// 注意：视频帧时间用独立的 lastFaceVideoTime（在 PART A 顶部已声明），
// 不能和手势共用 lastVideoTime，否则会永远认为"没有新帧"
function updateFace() {
  if (!faceLandmarker) return;
  if (!video || video.elt.readyState < 2) return;
  if (video.elt.currentTime === lastFaceVideoTime) return;
  const now = millis();
  if (now - lastFaceDetectT < resolveFaceEvery()) return;
  lastFaceDetectT = now;
  try {
    const res = faceLandmarker.detectForVideo(video.elt, performance.now());
    lastFaceVideoTime = video.elt.currentTime;
    if (res.faceLandmarks && res.faceLandmarks.length > 0) {
      const lm = res.faceLandmarks[0];
      // 顺手记一下鼻尖这一下的移动速度：检测有几十毫秒延迟，
      // 靠它把光圈往前补一点点，转头才不会觉得"光圈慢半拍"
      const tNow = performance.now();
      if (g3NosePrevT > 0) {
        const dtv = (tNow - g3NosePrevT) / 1000;
        if (dtv > 0.008 && dtv < 0.3) {
          g3NoseVX = lerp(g3NoseVX, (lm[1].x - g3NosePrevX) / dtv, 0.45);
          g3NoseVY = lerp(g3NoseVY, (lm[1].y - g3NosePrevY) / dtv, 0.45);
        }
      }
      g3NosePrevT = tNow;
      g3NosePrevX = lm[1].x;
      g3NosePrevY = lm[1].y;
      g3NoseX = lm[1].x;                                  // 鼻尖
      g3NoseY = lm[1].y;
      g3FaceW = abs(lm[454].x - lm[234].x);               // 左右脸轮廓 → 脸宽
      g3FaceSeen = true;
      // 存一份最近 8 帧的鼻尖：手动回中时取平均，避免又碰上单帧抖动
      g3NoseHist.push([g3NoseX, g3NoseY, g3FaceW]);
      if (g3NoseHist.length > 8) g3NoseHist.shift();
      faceError = "";
    } else {
      g3FaceSeen = false;
      g3NoseVX = 0;
      g3NoseVY = 0;
      g3NosePrevT = 0;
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
let g3Calib = { noseX: 0.5, noseY: 0.5, faceW: 0.2, ready: false, t: 0, readyT: 0, n: 0, sx: 0, sy: 0, sw: 0 };
let g3NoseHist = [];          // 最近几帧的鼻尖（手动回中时取平均用）
let g3RecalFlashT = 0;        // 上一次手动回中的时刻（光圈描边闪白）
// 平滑后的控制量与光圈
let g3Ctrl = { x: 0, y: 0, zoom: 1 };
let g3Light = { x: 0, y: 0, r: 0 };

function g3BaseLight() {
  return min(width, height) * G3_CFG.lightBase * g3PhaseInfo().lightMul;
}

function g3GroundY() {
  return height - G3_CFG.groundH;
}

function g3IsLit(it, factor) {
  const f = factor === undefined ? G3_CFG.targetLitFactor : factor;
  if (dist(it.x, it.y, g3Light.x, g3Light.y) < g3Light.r * f) {
    it.litT = millis();    // 记住最近一次被光照到的时刻
    return true;
  }
  return false;
}

// "照到过"的宽限：目标离开光圈后还会再亮 0.7 秒，
// 这样你看到它、再出手势是来得及的（否则光圈一扫过去它就又黑了）
function g3Catchable(it) {
  if (g3IsLit(it)) return true;
  return it.litT > 0 && millis() - it.litT < G3_CFG.litGrace;
}

function startGame3() {
  currentGame = 3;
  enterReady();
}

function beginGame3() {
  gameState = "playing";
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
  g3Phase = 0;
  g3ScoreShown = -1;
  g3TrackGi = -1;
  g3TrackLit = -1;
  g3Calib = { noseX: 0.5, noseY: 0.5, faceW: 0.2, ready: false, t: 0, readyT: 0, n: 0, sx: 0, sy: 0, sw: 0 };
  g3Ctrl = { x: 0, y: 0, zoom: 1 };
  g3Light.x = width / 2;
  g3Light.y = height * 0.50;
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

  // 1) 生成：按固定节拍持续投放，不再"等上一个结束才放下一个"。
  //    原来的写法，一个目标从出现到落地要 8 秒，这 8 秒里画面上只有它一个，
  //    所以整局节奏被拖得很慢。现在按节拍来，同屏最多 2～3 个，
  //    但生成时间是错开的（相隔 1～2 秒），你有时间逐个照、逐个比手势——
  //    真正不公平的是"同一瞬间齐射两个不同手势"，那个不做。
  if (now >= g3NextSpawnT) {
    const ph = g3PhaseInfo();
    g3NextSpawnT = now + ph.spawnEvery;
    if (g3Items.length < ph.maxItems) {
      g3SpawnItem(random() < ph.bombChance ? "bomb" : random(GESTURES));
      // 后期成串错开：再补一个更高的，横向和高度都跟前一个错开，看起来是一串而不是齐射
      if (ph.burst > 1 && g3Items.length < ph.maxItems && random() < 0.55) {
        g3SpawnItem(random() < ph.bombChance ? "bomb" : random(GESTURES), -190);
      }
    }
  }

  // 2) 下落：按真实时间推进（写成 vy/60 的话，帧率一低掉落就会慢得像卡住，
  //    掉落物全堆在画面顶上，光圈里永远没东西可接）
  const dt = min(deltaTime, 100) / 1000;
  for (const it of g3Items) it.y += it.vy * dt;

  // 3) 误击炸弹 / 接住
  g3CheckBombs(now);
  if (gameState !== "playing") return;
  g3TryCatch(now);
  if (gameState !== "playing") return;

  // 4) 落地线判定
  g3CheckGround(now);
  if (gameState !== "playing") return;

  g3Items = g3Items.filter((it) => !it.dead && it.y < height + 110);
}

function updateG3Calib(now) {
  if (!g3FaceSeen) { g3Calib.t = 0; g3Calib.n = 0; g3Calib.sx = 0; g3Calib.sy = 0; g3Calib.sw = 0; return; }
  if (g3Calib.ready) return;
  if (g3Calib.t === 0) { g3Calib.t = now; g3Calib.n = 0; g3Calib.sx = 0; g3Calib.sy = 0; g3Calib.sw = 0; }
  // 只把"人没有在动"的帧算进平均。
  // 光平均还不够：刚点完开始那一下，人往往还在往回坐、往前凑看倒计时，
  // 把这些移动中的帧也平均进去，基准就会被拽到偏左或偏右，
  // 于是正脸时光圈却停在屏幕一边——偏哪边取决于你开场时头往哪边晃。
  const still = abs(g3NoseVX) < 0.12 && abs(g3NoseVY) < 0.09;
  if (still) {
    g3Calib.n++;
    g3Calib.sx += g3NoseX;
    g3Calib.sy += g3NoseY;
    g3Calib.sw += g3FaceW;
  }
  // 攒够 12 个"静止帧"、且已经采样 1.6 秒才定稿（稳稳地看住屏幕那一下）。
  // 开场结束还没攒够就立刻用已有的定稿，免得拖进正式开始之后；
  // 再留一个 6 秒硬兜底，人一直不安分也不至于永远没有基准
  const warm = now - g3Calib.t > 1600;
  const enough = g3State === "playing"
    ? (g3Calib.n >= 5)
    : ((warm && g3Calib.n >= 12) || now - g3Calib.t > 6000);
  if (enough && g3Calib.n === 0) { g3Calib.n = 1; g3Calib.sx = g3NoseX; g3Calib.sy = g3NoseY; g3Calib.sw = g3FaceW; }
  if (enough) {
    g3Calib.noseX = g3Calib.sx / g3Calib.n;
    g3Calib.noseY = g3Calib.sy / g3Calib.n;
    g3Calib.faceW = g3Calib.sw / g3Calib.n;
    g3Calib.ready = true;
    g3Calib.readyT = now;
  }
}

// 手动回中：把"此刻脑袋的位置"记成正中。
// 不管开场校准被什么带偏了（坐姿、摄像头歪、模型第一下没跟稳），
// 玩家把脸摆正、点一下屏幕（或按 0），光圈立刻回到中间，不用重开一局
function g3RecalCenter() {
  if (!g3NoseHist.length) return;
  let x = 0, y = 0, w = 0;
  for (const p of g3NoseHist) { x += p[0]; y += p[1]; w += p[2]; }
  const n = g3NoseHist.length;
  g3Calib.noseX = x / n;
  g3Calib.noseY = y / n;
  g3Calib.faceW = w / n;
  g3Calib.ready = true;
  g3Ctrl.x = 0;
  g3Ctrl.y = 0;
  g3RecalFlashT = millis();
}

// 光圈：转头 → 左右，抬头低头 → 上下，脸靠近/后仰 → 大小
function updateG3Light() {
  // 平滑按真实时间算：固定"每帧 0.18"在帧率掉下来时会追得很慢，
  // 手感就是"迟钝"；换成按 deltaTime 折算，帧率高低都追得住。
  const dtSec = min(deltaTime, 100) / 1000;
  const kPos = 1 - pow(1 - G3_CFG.faceSmooth, dtSec * 60);
  const kZoom = 1 - pow(1 - G3_CFG.zoomSmooth, dtSec * 60);

  if (g3FaceSeen && g3Calib.ready && g3NoseX !== null) {
    // 脸越靠近摄像头，鼻尖在画面里的位移越被放大——同样的转头，位移更大。
    // 按脸宽把偏移折回"相对脸的大小"，远近手感才一致；
    // 不折算的话一凑近，光圈几下就冲到边上卡住，看起来像动不了。
    // 下限从 0.62 抬到 0.80：坐得离摄像头近的时候，脸宽变大会把灵敏度压掉近四成，
    // 感觉就是"明明头动了光却不太走"，只能把头甩得更大
    const faceScale = constrain(g3Calib.faceW / max(g3FaceW, 0.05), 0.80, 1.18);
    // 检测本身有几十毫秒延迟，按鼻尖这一下的速度往前补一点：
    // 补的量限幅，转头猛地一抖也不至于让光圈冲出画面
    const px = g3NoseX + constrain(g3NoseVX * G3_CFG.noseLead, -0.030, 0.030);
    const py = g3NoseY + constrain(g3NoseVY * G3_CFG.noseLead, -0.020, 0.020);
    // 摄像头是"面对面"，你往左转头鼻尖在画面里往右 → 取负号，光才跟着你的方向走
    const tx = constrain(-(px - g3Calib.noseX) * faceScale / G3_CFG.sensX, -1, 1);
    const ty = constrain((py - g3Calib.noseY) * faceScale / G3_CFG.sensY, -1, 1);
    const tz = constrain(g3Calib.faceW / max(g3FaceW, 0.02), G3_CFG.zoomMin, G3_CFG.zoomMax);
    g3Ctrl.x = lerp(g3Ctrl.x, tx, kPos);
    g3Ctrl.y = lerp(g3Ctrl.y, ty, kPos);
    g3Ctrl.zoom = lerp(g3Ctrl.zoom, tz, kZoom);
  } else {
    // 没有人脸数据时，光圈停着不动——先由下面的键盘兜底接管
  }
  // 键盘随时都能微调（叠加在头控之上）：
  // 摄像头/人脸识别一有闪失，玩家也不至于"完全动不了" ←→↑↓ 或 WASD
  {
    const sp = 1.7 * (deltaTime / 1000);
    if (keyIsDown(LEFT_ARROW) || keyIsDown(65)) g3Ctrl.x -= sp;
    if (keyIsDown(RIGHT_ARROW) || keyIsDown(68)) g3Ctrl.x += sp;
    if (keyIsDown(UP_ARROW) || keyIsDown(87)) g3Ctrl.y -= sp;
    if (keyIsDown(DOWN_ARROW) || keyIsDown(83)) g3Ctrl.y += sp;
    g3Ctrl.x = constrain(g3Ctrl.x, -1, 1);
    g3Ctrl.y = constrain(g3Ctrl.y, -1, 1);
  }
  g3Light.x = width / 2 + g3Ctrl.x * width * 0.46;
  // 纵向要走满：原来基准 0.44、幅度只有 0.22，光圈最高只到 0.66 屏高，
  // 而命线在底部 0.94 屏高，快落地的手势根本照不到 —— 这就是"想往下很困难"
  g3Light.y = height * 0.50 + g3Ctrl.y * height * 0.34;
  g3Light.r = lerp(g3Light.r, g3BaseLight() * g3Ctrl.zoom, kZoom);
  // 光圈中心被压在半径以内：留 0.28 倍，既能贴到屏幕两侧，
  // 又不至于让光圈一大半露到画面外（露出去的部分照不到东西，等于白给）
  g3Light.x = constrain(g3Light.x, g3Light.r * 0.28, width - g3Light.r * 0.28);
  g3Light.y = constrain(g3Light.y, g3Light.r * 0.28, height - g3Light.r * 0.28);
}

function g3SpawnItem(type, yStart) {
  const ph = g3PhaseInfo();
  // 每个目标的速度略有差异（±6%）：后面的会慢慢追上前面那个，"错开"才不会排成一列
  const speed = height * G3_CFG.fallRatio * ph.speedMul * random(0.94, 1.06);
  const y0 = yStart === undefined ? -50 : yStart;
  // 避开顶部已有的目标：两个影子叠在一起会看不清到底有几个
  let x = random(90, width - 90);
  for (let k = 0; k < 12; k++) {
    let clash = false;
    for (const it of g3Items) {
      if (!it.dead && it.y < 260 && abs(it.x - x) < 84) clash = true;
    }
    if (!clash) break;
    x = random(90, width - 90);
  }
  g3Items.push({
    type,
    x,
    y: y0,
    vy: speed,
    dead: false,
    wob: random(TWO_PI),
    bombLitT: 0,
  });
}

// 炸弹：照亮它之后，只要你的手还比着某个手势，就算误击；
// 给 0.7 秒反应时间——看到是炸弹、把手松开，就安全。
// 这样"照亮才知道是什么"和"别去碰它"能同时成立，也不至于照到就必炸。
function g3CheckBombs(now) {
  for (const it of g3Items) {
    if (it.dead || it.type !== "bomb") continue;
    if (g3IsLit(it, G3_CFG.bombLitFactor)) {
      if (playerGesture === "none") {
        it.bombLitT = 0;      // 手已经放下 → 安全，计时清零（再举起来也重新算 0.7 秒）
      } else {
        if (!it.bombLitT) it.bombLitT = now;
        if (now - it.bombLitT > G3_CFG.bombGrace) {
          it.dead = true;
          spawnBurst(it.x, it.y, FIRE_COL);
          sfxBomb();
          g3Msg = "照到炸弹还在比手势 · 扣 1 条命";
          g3MsgT = now;
          g3LoseLife();
          return;
        }
      }
    } else {
      it.bombLitT = 0;        // 离开光圈就重新计时
    }
  }
}

// 接住：手势复用 playerGesture（已经是 3 帧 2 票后的结果）
function g3TryCatch(now) {
  // 连击接住：保持同一个手势就能一个接一个接下去，不用松手
  if (playerGesture === "none") return;
  if (now - g3LastCatchT < G3_CFG.catchGap) return;

  let target = null;
  for (const it of g3Items) {
    if (it.dead || it.type === "bomb") continue;
    if (it.type !== playerGesture) continue;
    if (!g3Catchable(it)) continue;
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
  // 屏幕中央不再飘"接住 +10 · 连击 x2"这类字：正反馈交给左上分数的跳动
  // 和顶部段位轨亮格，画面中央留给判断本身
  g3CheckPhase(now);
}

function g3CheckGround(now) {
  const groundLineY = g3GroundY();
  for (const it of g3Items) {
    if (it.dead) continue;
    if (it.y + 36 <= groundLineY) continue;
    it.dead = true;
    // 炸弹落地不扣命：它不是"必须接住"的目标，只是照亮后不能去碰的东西
    if (it.type === "bomb") continue;
    g3Msg = "漏掉一个目标 · 扣 1 条命";
    g3MsgT = now;
    sfxHint();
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
// mode: "lit" 强制画成被照到的样子 / "shadow" 强制画成暗处剪影 / 不传就按实际情况判断
function drawG3Item(it, mode) {
  const lit = mode === "shadow" ? false : (mode === "lit" ? true : g3IsLit(it));
  push();
  translate(it.x, it.y);
  // 暗处一律画成同一个"影子"：你知道有东西在落、落点在哪，
  // 但认不出是目标还是炸弹——照亮的那一刻才是"开盲盒"
  if (!lit) {
    noStroke();
    fill(20, 26, 38, 240);
    circle(0, 0, 52);
    stroke(96, 118, 146, 130);
    strokeWeight(1.5);
    noFill();
    circle(0, 0, 52);
    noStroke();
    fill(162, 150, 130, 160);
    textAlign(CENTER, CENTER);
    textSize(20);
    text("?", 0, 1);
    pop();
    return;
  }
  if (it.type === "bomb") {
    noStroke();
    fill(66, 28, 28, 245);
    rect(-34, -34, 68, 68, 12);
    stroke(255, 110, 90, 235);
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
    text("松手！", 0, 22);
  } else {
    noStroke();
    fill(26, 36, 54, 245);
    rect(-38, -38, 76, 76, 14);
    stroke(100, 175, 235, 240);
    strokeWeight(2);
    noFill();
    rect(-38, -38, 76, 76, 14);
    noStroke();
    textAlign(CENTER, CENTER);
    fill(255);
    textSize(32);
    text(GESTURE_EMOJI[it.type], 0, -8);
    fill(190, 178, 158);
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
  const innerStop = constrain((r * 0.86) / maxR, 0.02, 0.88);
  const edgeStop = constrain(r / maxR, innerStop + 0.015, 0.985);
  g.addColorStop(0, "rgba(3, 6, 12, 0)");
  g.addColorStop(innerStop, "rgba(3, 6, 12, 0.03)");
  g.addColorStop(edgeStop, "rgba(3, 6, 12, 0.88)");
  g.addColorStop(1, "rgba(2, 4, 8, 0.90)");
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

  // 地面 = 命线（变量名不能叫 line：会把 p5 的 line() 函数遮住）
  const groundLineY = g3GroundY();
  stroke(122, 102, 80, 90);
  strokeWeight(2);
  line(0, groundLineY, width, groundLineY);
  // 这条地上原来常驻一行"命线 · 落到这里扣 1 条命"：
  // 开场已经说过"漏一个扣一条命"，而且东西掉到线上会红闪一下，规则是自明的。
  // 一行从第一秒挂到最后一秒的字，属于永久噪音，删掉。
  noStroke();

  // 掉落物：被照到的画在前面（会被黑暗边缘削弱，正好是"光下"的效果），
  // 黑暗之外的剪影等遮罩铺好之后再画，才能保证看得见
  for (const it of g3Items) if (g3IsLit(it)) drawG3Item(it, "lit");

  // 黑暗 + 光圈
  drawG3Darkness();

  // 手动回中的反馈：光圈描边闪一下白，告诉玩家"这一下把当前位置认作正中了"
  if (millis() - g3RecalFlashT < 430) {
    const rf = 1 - (millis() - g3RecalFlashT) / 430;
    noFill();
    stroke(255, 255, 255, 190 * rf);
    strokeWeight(2.5);
    circle(g3Light.x, g3Light.y, g3Light.r * 2 + 6);
    noStroke();
  }

  // 光圈外的剪影：让你知道"那边还有东西在落"，但认不出是哪个手势
  for (const it of g3Items) if (!g3IsLit(it)) drawG3Item(it, "shadow");

  // 落点预告：每样还没落地的目标都在命线上留一个刻度，
  // 光圈在别处时也能一眼看出"哪一段有东西要掉下来"，不会漏
  for (const it of g3Items) {
    if (it.dead) continue;
    // 刻度也统一成中性色：知道"这一段会掉东西"，但不知道掉的是什么
    stroke(152, 140, 120, 180);
    strokeWeight(3);
    line(it.x, groundLineY - 7, it.x, groundLineY + 9);
    noStroke();
    fill(150, 138, 120, 110);
    triangle(it.x, groundLineY + 12, it.x - 6, groundLineY + 22, it.x + 6, groundLineY + 22);
  }

  // 光圈里加一个识别环（只在真的被照到时）
  for (const it of g3Items) {
    if (!g3IsLit(it)) continue;
    noFill();
    stroke(it.type === "bomb" ? color(255, 120, 100, 120) : color(236, 192, 96, 130));
    strokeWeight(1.5);
    circle(it.x, it.y, 96 + 6 * sin(millis() / 180 + it.wob));
  }

  // 照到炸弹、手还没放下：红圈往里收，收完就炸——给"松手"一个明确的紧迫感
  for (const it of g3Items) {
    if (it.dead || it.type !== "bomb" || !it.bombLitT) continue;
    if (playerGesture === "none") continue;
    const k = constrain((millis() - it.bombLitT) / G3_CFG.bombGrace, 0, 1);
    noFill();
    stroke(255, 90, 70, 230);
    strokeWeight(3);
    circle(it.x, it.y, 130 - 62 * k);
  }

  // ——— HUD ———
  const fpsNow = Math.round(frameRate());
  const camOkNow = !!(video && video.elt && video.elt.readyState >= 2);

  // 左上：纯黑小方块 + 大分数。数字跟游戏一用的是同一个青色，三个游戏统一
  noStroke();
  fill(10, 9, 8, 168);
  rect(14, 12, 124, 78, 12);
  textAlign(LEFT, TOP);
  fill(148, 136, 118);
  textSize(11);
  text("得分", 26, 18);
  // 加分时数字弹一下：原来屏幕中央会飘一行"接住 +10 · 连击 x2"，
  // 那行删掉之后，正反馈就靠这个跳动 + 段位轨亮格来给
  if (g3Score !== g3ScoreShown) { g3ScoreShown = g3Score; g3ScorePopT = millis(); }
  const scoreT = (millis() - g3ScorePopT) / 260;
  const scoreK = scoreT < 1 ? 1 + 0.20 * (1 - scoreT) : 1;
  push();
  translate(24, 34);
  scale(scoreK);
  fill(79, 232, 245);
  textSize(46);
  text(g3Score, 0, 0);
  pop();

  // 顶部正中：段位轨（三格一组，满格直接换形状）
  const trackY = width < 520 ? 112 : 26;
  const trackGap = width < 520 ? 36 : 48;
  const trackSize = width < 520 ? 12 : 15;
  drawG3RankTrack(width / 2, trackY, trackGap, trackSize);

  // 右上：三颗心（掉血最要紧，做成大号）+ 当前段位
  textAlign(RIGHT, TOP);
  textSize(28);
  for (let i = 0; i < G3_CFG.lives; i++) {
    fill(i < g3Lives ? color(255, 92, 108) : color(84, 74, 60));
    text("♥", width - 24 - i * 33, 12);
  }
  fill(g3RankColor());
  textSize(19);
  text(g3RankName(), width - 24, 50);
  // 段位下面补一句"还差多少"，玩家才知道该往哪练
  fill(190, 178, 158);
  textSize(10);
  text(g3NextRankHint(), width - 24, 72);
  // 正常玩的时候这一行不写：光圈跟着头走是玩家自己感觉得到的，
  // 常驻"光圈跟随头部"只是在反复告诉你已经知道的事。只有没认到脸才需要说
  if (!g3FaceSeen) {
    fill(234, 190, 92);
    textSize(11);
    text("未检测到人脸", width - 24, 90);
  }

  // 段位轨下面原来还有一条"光里需要：石头"的胶囊，撤掉了：
  // 被照亮的掉落物自己就带着手势名和 emoji，玩家看的是那个；
  // 顶部再复述一遍只是把画面切碎，还容易跟光照到的目标抢注意力

  // 左下：两个圆钮（重玩 / 返回封面）。
  // 原来钮上方还有一行"你的手：… · 读到 None 0.85"：它和屏幕中间那句
  // "举起一只手放进画面"说的是同一件事，位置更偏、字更小，后半截还是只有
  // 开发者看得懂的原始识别值，所以整行撤掉，诊断只保留中间那一条。
  drawHudRoundBtn(0, "↻", "重玩这一局 （R）");
  drawHudRoundBtn(1, "←", "返回封面 （M）");

  // 摄像头没画面：这是"光圈不动 + 手势不识别"最常见的原因，必须直接说
  if (!camOkNow && g3State === "playing" && !g3Paused) {
    fill(10, 14, 22, 230);
    rect(0, height / 2 - 60, width, 120);
    textAlign(CENTER, CENTER);
    fill(255, 170, 120);
    textSize(20);
    text("摄像头画面还没开", width / 2, height / 2 - 24);
    fill(225, 235, 250);
    textSize(13);
    text("① 只保留一个这个页面的标签，其余关掉（摄像头只能给一个）", width / 2, height / 2 + 8);
    text("② 地址栏左侧的摄像头图标 → 允许 · ③ 刷新后点“开始游戏”", width / 2, height / 2 + 32);
  } else if (fpsNow < 15 && g3State === "playing" && !g3Paused) {
    textAlign(CENTER, TOP);
    fill(255, 160, 110, 220);
    textSize(12);
    // 往下再让 26px：它和下面那行"举起一只手放进画面"只差 16px，会叠在一起
    text("帧率偏低：关掉别的标签页、把窗口放大一点", width / 2, height - 258);
  }

  // 手不在画面里：直接告诉玩家怎么办（多数"接不到"其实是手没被识别到）
  if (hands.length === 0 && g3State === "playing" && !g3Paused) {
    textAlign(CENTER, CENTER);
    fill(234, 190, 92, 220);
    textSize(15);
    // 手机上没键盘：别把"按 C"写给他们看
    text(width < 520 ? "举起一只手放进画面" : "举起一只手放进画面（按 C 可看识别线）", width / 2, height - 216);
  } else if (hands.length && playerGesture === "none" && g3State === "playing") {
    textAlign(CENTER, CENTER);
    fill(234, 190, 92, 220);
    textSize(15);
    text("照到了，手势没认出来 · 再比清楚一点", width / 2, height - 216);
  }

  // 反馈文字
  if (g3Msg && millis() - g3MsgT < 1200) {
    fill(g3Msg.indexOf("接住") === 0 ? color(150, 210, 130) : color(255, 170, 90));
    textAlign(CENTER, CENTER);
    textSize(18);
    text(g3Msg, width / 2, height / 2 - 70);
  }

  // 星级 / 皇冠 / 升阶段的浮字都撤了：中央只留"扣命原因"那种解释性提示，
  // 奖励和进度改由分数跳动 + 顶部段位轨光效承担，不再往画面中间丢字

  // 开局：一句话讲清怎么玩 + 倒计时
  if (g3State === "intro") {
    fill(8, 12, 20, 215);
    rect(0, 0, width, height);
    textAlign(CENTER, CENTER);
    // 只留三行：这是什么、怎么操作、什么会扣命。写成一句一眼能读完的话，
    // 倒计时只有 3 秒，说明文字长了等于没写
    fill(255);
    textSize(34);
    text("提灯照影", width / 2, height / 2 - 140);
    fill(180, 205, 235);
    textSize(19);
    text("摇头挪光圈，照到什么比什么", width / 2, height / 2 - 96);
    fill(196, 188, 174);
    textSize(15);
    text("炸弹照到就松手  ·  漏一个扣一条命", width / 2, height / 2 - 64);

    // 倒计时固定 3 秒，同时把"模型 / 人脸"的真实状态写出来：
    // 开场一片黑时，玩家能一眼分清是在加载、还是没检测到脸，而不是以为卡死
    const left = 3 - (millis() - g3IntroT) / 1000;
    fill(255);
    textSize(54);
    text(max(ceil(left), 1), width / 2, height / 2 - 4);

    let fMsg, fCol;
    if (!faceOk) {
      fMsg = faceModelStatus + (faceModelError ? " · " + faceModelError : "");
      fCol = color(255, 180, 120);
    } else if (g3FaceSeen) {
      fMsg = g3Calib.ready ? "人脸已检测到 · 头部控制已生效" : "人脸已检测到 · 请正视屏幕，正在记录正中姿势…";
      fCol = color(150, 210, 130);
    } else {
      fMsg = "尚未检测到人脸 · 可先用键盘 ←→↑↓ 移光试玩";
      fCol = color(234, 190, 92);
    }
    fill(fCol);
    textSize(13);
    text(fMsg, width / 2, height / 2 + 56);
  }

  // 脸丢了暂停
  if (g3Paused) {
    fill(26, 21, 15, 184);
    rect(0, height / 2 - 45, width, 90);
    fill(234, 190, 92);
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
  fill(10, 14, 20, 225);
  rect(0, 0, width, height);
  textAlign(CENTER, CENTER);
  noStroke();

  // 三格形状 + 等级名 —— 跟游戏里那条进度轨是同一套口径：
  // 形状看停在菱形/五角星/皇冠哪一组，亮几个就是这一组里过了几个门槛。
  // 上方全为空、只报"本局段位"的话，玩家看不出自己离下一档到底差多少。
  const st = g3TrackState();
  const shape = G3_TRACK_GROUPS[st.gi].shape;
  const sy = height / 2 - 150;
  const sg = 68, ss = 24;
  for (let i = 0; i < 3; i++) {
    const on = i < st.lit;
    const x = width / 2 + (i - 1) * sg;
    const litCol = shape === "c" ? color(255, 190, 70) : color(255, 205, 90);
    fill(on ? litCol : color(58, 66, 82));
    if (shape === "d") {
      quad(x, sy - ss, x + ss * 0.74, sy, x, sy + ss, x - ss * 0.74, sy);
    } else {
      textSize(ss * 2.05);
      text(shape === "s" ? "★" : "♛", x, sy);
    }
  }

  // 到手的等级，直接用段位色写大的
  fill(g3RankColor());
  textSize(38);
  text(g3RankName(), width / 2, height / 2 - 68);

  fill(230, 240, 255);
  textSize(19);
  text("得分 " + g3Score + " · 接住 " + g3Caught + " 个", width / 2, height / 2 - 12);

  fill(190, 178, 158);
  textSize(13);
  text("本机最高 " + best.g3 + " 分", width / 2, height / 2 + 26);

  if (lastNewRecord === 3) {
    fill(234, 190, 92);
    textSize(17);
    text("★ 新纪录！", width / 2, height / 2 + 50);
  }

  drawEndButtons("再来一局", height / 2 + 106);
  pop();
}

// 人脸调试小窗沿用文件上半部分的 drawFaceDebug（F 键开关），这里不再重复定义。

