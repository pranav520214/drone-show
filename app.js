const canvas = document.getElementById('skyCanvas');
const ctx = canvas.getContext('2d');

const setupOverlay = document.getElementById('setupOverlay');
const showHud = document.getElementById('showHud');
const stagePill = document.getElementById('stagePill');

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const dropPlaceholder = document.getElementById('dropPlaceholder');
const previewBox = document.getElementById('previewBox');
const previewImg = document.getElementById('previewImg');
const fileNameEl = document.getElementById('fileName');
const changeImgBtn = document.getElementById('changeImgBtn');

const captionInput = document.getElementById('captionInput');
const themeSelect = document.getElementById('themeSelect');
const thresholdSlider = document.getElementById('thresholdSlider');
const thresholdVal = document.getElementById('thresholdVal');
const bgRemoveToggle = document.getElementById('bgRemoveToggle');

const launchBtn = document.getElementById('launchBtn');
const demoBtn = document.getElementById('demoBtn');
const recordBtn = document.getElementById('recordBtn');
const replayBtn = document.getElementById('replayBtn');
const newPhotoBtn = document.getElementById('newPhotoBtn');

const DRONE_COUNT = 3200;
const THEMES = {
  warm: ['#fff3e4', '#ffd8b0', '#f4b886', '#e89968'],
  cyber: ['#e0fbff', '#8be9fd', '#38bdf8', '#818cf8'],
  rose: ['#fff0f3', '#ffb3c6', '#fb7185', '#f59e0b'],
  aurora: ['#ecfdf5', '#6ee7b7', '#38bdf8', '#a78bfa'],
};

let width = 0;
let height = 0;
let dpr = 1;

let stars = [];
let buildings = [];
let fireworks = [];
let drones = [];

let loadedImage = null;
let cachedMask = null;
let cachedMaskKey = '';
let segmenterPromise = null;
let rustCvPromise = null;
let sphereTargets = [];
let portraitTargets = [];
let currentStage = 'idle'; // 'idle' | 'scatter' | 'sphere' | 'burst' | 'portrait'
let sphereAngle = 0;
let stageTimers = [];
let lastFireworkTime = 0;
let mediaRecorder = null;
let recordedChunks = [];
let recordStopTimer = null;

async function getRustCv() {
  if (rustCvPromise) return rustCvPromise;
  rustCvPromise = (async () => {
    try {
      const resp = await fetch('./drone_cv.wasm?v=4');
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      return instance.exports;
    } catch (err) {
      console.warn('Rust WASM CV unavailable, using JS fallback:', err);
      return null;
    }
  })();
  return rustCvPromise;
}

getRustCv();

async function getSegmenter() {
  if (segmenterPromise) return segmenterPromise;
  segmenterPromise = (async () => {
    try {
      const vision = await import(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'
      );
      const fileset = await vision.FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );
      return await vision.ImageSegmenter.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite',
          delegate: 'GPU',
        },
        runningMode: 'IMAGE',
        outputCategoryMask: false,
        outputConfidenceMasks: true,
      });
    } catch (err) {
      console.warn('Background segmenter unavailable, using fallback:', err);
      return null;
    }
  })();
  return segmenterPromise;
}

// Preload segmenter in background
getSegmenter();

function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  width = window.innerWidth;
  height = window.innerHeight;
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  generateStars();
  generateSkyline();
  sphereTargets = createSphereTargets(DRONE_COUNT);

  if (loadedImage && currentStage !== 'idle') {
    buildPortraitAndCaptionTargets(loadedImage).then((pts) => {
      portraitTargets = pts;
      if (currentStage === 'portrait') {
        assignTargets(portraitTargets);
      }
    });
  }
}

function generateStars() {
  const count = Math.floor((width * height) / 9000);
  stars = Array.from({ length: count }, () => ({
    x: Math.random() * width,
    y: Math.random() * (height * 0.82),
    r: Math.random() * 1.3 + 0.3,
    phase: Math.random() * Math.PI * 2,
    speed: 0.5 + Math.random() * 1.5,
  }));
}

function generateSkyline() {
  buildings = [];
  let x = 0;
  const maxH = Math.min(130, height * 0.18);
  while (x < width) {
    const bw = 24 + Math.random() * 44;
    const bh = 28 + Math.random() * maxH;
    const windows = [];
    const cols = Math.floor((bw - 8) / 8);
    const rows = Math.floor((bh - 10) / 10);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (Math.random() < 0.28) {
          windows.push({
            rx: 5 + c * 8,
            ry: 6 + r * 10,
            warm: Math.random() < 0.75,
          });
        }
      }
    }
    buildings.push({ x, w: bw + 1, h: bh, windows });
    x += bw - 2;
  }
}

function initDrones() {
  const palette = THEMES[themeSelect.value] || THEMES.warm;
  drones = Array.from({ length: DRONE_COUNT }, (_, i) => {
    const x = (Math.random() - 0.5) * width * 1.1;
    const y = (Math.random() - 0.5) * height * 0.85;
    const z = (Math.random() - 0.5) * 500;
    return {
      x,
      y,
      z,
      vx: 0,
      vy: 0,
      vz: 0,
      tx: x,
      ty: y,
      tz: z,
      phase: Math.random() * Math.PI * 2,
      size: 0.95 + Math.random() * 0.25,
      alpha: 1,
      color: palette[i % palette.length],
      active: true,
    };
  });
}

function recolorDrones() {
  const palette = THEMES[themeSelect.value] || THEMES.warm;
  drones.forEach((d, i) => {
    d.color = palette[i % palette.length];
  });
}

function createSphereTargets(count) {
  const radius = Math.min(width, height) * 0.24;
  const pts = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / (count - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    pts.push({
      x: Math.cos(theta) * r * radius,
      y: y * radius - height * 0.04,
      z: Math.sin(theta) * r * radius,
    });
  }
  return pts;
}

function createScatterTargets(count, spread = 1) {
  return Array.from({ length: count }, () => ({
    x: (Math.random() - 0.5) * width * 0.95 * spread,
    y: (Math.random() - 0.5) * height * 0.72 * spread - height * 0.05,
    z: (Math.random() - 0.5) * 420 * spread,
  }));
}

const BAYER_4X4 = [
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
];

async function computePersonMask(offCanvas) {
  if (!bgRemoveToggle || !bgRemoveToggle.checked) return null;
  const key = `${offCanvas.width}x${offCanvas.height}:${loadedImage?.src?.slice(0, 64) || ''}`;
  if (cachedMask && cachedMaskKey === key) return cachedMask;

  const segmenter = await getSegmenter();
  if (!segmenter) return null;

  try {
    const result = segmenter.segment(offCanvas);
    const masks = result.confidenceMasks;
    if (!masks || !masks.length) return null;

    const raw = masks[0].getAsFloat32Array();
    const mask = new Float32Array(raw.length);
    let fgCount = 0;
    for (let i = 0; i < raw.length; i++) {
      mask[i] = raw[i];
      if (raw[i] > 0.45) fgCount++;
    }
    result.close();

    // If almost nothing was detected (e.g. non-portrait logo), skip mask
    if (fgCount < raw.length * 0.04) return null;

    cachedMask = mask;
    cachedMaskKey = key;
    return mask;
  } catch (err) {
    console.warn('Segmentation failed, using fallback:', err);
    return null;
  }
}

async function buildPortraitAndCaptionTargets(img) {
  const threshold = Number(thresholdSlider.value);
  const caption = captionInput.value.trim().toUpperCase();

  // First pass: detect person bounding box with padding (keeps full-body & close-up poses intact)
  const preCanvas = document.createElement('canvas');
  const preCtx = preCanvas.getContext('2d');
  const preSize = 110;
  const imgAspect = img.width / img.height || 1;
  const pw = imgAspect >= 1 ? preSize : Math.round(preSize * imgAspect);
  const ph = imgAspect >= 1 ? Math.round(preSize / imgAspect) : preSize;
  preCanvas.width = pw;
  preCanvas.height = ph;
  preCtx.drawImage(img, 0, 0, pw, ph);

  const preMask = await computePersonMask(preCanvas);

  let sx = 0;
  let sy = 0;
  let sWidth = img.width;
  let sHeight = img.height;

  if (preMask) {
    let minX = pw, maxX = 0, minY = ph, maxY = 0;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        if (preMask[y * pw + x] > 0.45) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX > minX && maxY > minY) {
      const padX = Math.max(2, (maxX - minX) * 0.06);
      const padY = Math.max(2, (maxY - minY) * 0.05);
      const left = Math.max(0, (minX - padX) / pw);
      const top = Math.max(0, (minY - padY) / ph);
      const right = Math.min(1, (maxX + padX) / pw);
      const bottom = Math.min(1, (maxY + padY) / ph);

      sx = Math.round(left * img.width);
      sy = Math.round(top * img.height);
      sWidth = Math.max(16, Math.round((right - left) * img.width));
      sHeight = Math.max(16, Math.round((bottom - top) * img.height));
    }
  }

  // Second pass: sample framed subject on a 76-cell hex grid (clean spacing like video)
  const off = document.createElement('canvas');
  const octx = off.getContext('2d');
  const sampleSize = 76;
  const aspect = sWidth / sHeight || 1;
  const sw = aspect >= 1 ? sampleSize : Math.round(sampleSize * aspect);
  const sh = aspect >= 1 ? Math.round(sampleSize / aspect) : sampleSize;
  off.width = sw;
  off.height = sh;

  octx.fillStyle = '#000';
  octx.fillRect(0, 0, sw, sh);
  octx.drawImage(img, sx, sy, sWidth, sHeight, 0, 0, sw, sh);

  const mask = await computePersonMask(off);
  const imgData = octx.getImageData(0, 0, sw, sh).data;

  const targetSpan = Math.min(width * 0.68, height * 0.56);
  const scaleX = targetSpan / Math.max(sw, sh);
  const offsetY = caption ? -height * 0.09 : -height * 0.04;

  const textPoints = caption ? sampleTextTargets(caption, offsetY + (sh * scaleX) / 2 + 42) : [];
  const maxPortrait = Math.max(400, DRONE_COUNT - textPoints.length);

  const rustCv = await getRustCv();
  if (rustCv) {
    const rgbaLen = sw * sh * 4;
    const maskLen = sw * sh * 4;
    const rgbaPtr = rustCv.alloc_bytes(rgbaLen);
    const maskPtr = mask ? rustCv.alloc_bytes(maskLen) : 0;

    new Uint8Array(rustCv.memory.buffer, rgbaPtr, rgbaLen).set(imgData);
    if (mask && maskPtr) {
      new Float32Array(rustCv.memory.buffer, maskPtr, sw * sh).set(mask);
    }

    const count = rustCv.process_portrait(
      rgbaPtr,
      maskPtr,
      sw,
      sh,
      mask ? 1 : 0,
      threshold,
      maxPortrait
    );

    const outPtr = rustCv.get_output_ptr();
    const outFloats = new Float32Array(rustCv.memory.buffer, outPtr, count * 3);
    const spanW = sw * scaleX;
    const spanH = sh * scaleX;
    const portraitPts = new Array(count);

    for (let i = 0; i < count; i++) {
      portraitPts[i] = {
        x: outFloats[i * 3] * spanW,
        y: outFloats[i * 3 + 1] * spanH + offsetY,
        z: 0,
        alpha: outFloats[i * 3 + 2],
      };
    }

    rustCv.free_bytes(rgbaPtr, rgbaLen);
    if (maskPtr) rustCv.free_bytes(maskPtr, maskLen);

    if (portraitPts.length >= 60) {
      return [...portraitPts, ...textPoints];
    }
  }

  // JS fallback if WASM unavailable
  const candidates = [];
  for (let py = 0; py < sh; py++) {
    for (let px = 0; px < sw; px++) {
      const idx = py * sw + px;
      if (mask && mask[idx] < 0.45) continue;
      const p = idx * 4;
      const lum = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
      if (lum > threshold) {
        candidates.push({
          x: (px - sw / 2) * scaleX,
          y: (py - sh / 2) * scaleX + offsetY,
          z: 0,
          alpha: 0.85,
        });
      }
    }
  }
  return [...candidates.slice(0, maxPortrait), ...textPoints];
}

function sampleTextTargets(text, centerY) {
  const tCanvas = document.createElement('canvas');
  const tCtx = tCanvas.getContext('2d');
  tCanvas.width = 560;
  tCanvas.height = 96;

  tCtx.fillStyle = '#000';
  tCtx.fillRect(0, 0, tCanvas.width, tCanvas.height);
  tCtx.strokeStyle = '#fff';
  tCtx.lineWidth = 2.2;
  tCtx.font = '500 42px "Space Grotesk", Inter, sans-serif';
  tCtx.textAlign = 'center';
  tCtx.textBaseline = 'middle';
  tCtx.strokeText(text, tCanvas.width / 2, tCanvas.height / 2);

  const data = tCtx.getImageData(0, 0, tCanvas.width, tCanvas.height).data;
  const pts = [];
  const textScale = Math.min(0.95, width / 600);

  for (let y = 0; y < tCanvas.height; y += 3) {
    for (let x = 0; x < tCanvas.width; x += 3) {
      const idx = (y * tCanvas.width + x) * 4;
      if (data[idx] > 120) {
        pts.push({
          x: (x - tCanvas.width / 2) * textScale,
          y: (y - tCanvas.height / 2) * textScale + centerY,
          z: 0,
          alpha: 0.92,
        });
      }
    }
  }
  if (pts.length > 750) {
    const stride = pts.length / 750;
    const sampled = [];
    for (let i = 0; i < 750; i++) sampled.push(pts[Math.floor(i * stride)]);
    return sampled;
  }
  return pts;
}

function assignTargets(targets, hideExcess = true) {
  for (let i = 0; i < drones.length; i++) {
    const d = drones[i];
    if (i < targets.length) {
      d.tx = targets[i].x;
      d.ty = targets[i].y;
      d.tz = targets[i].z;
      d.alpha = targets[i].alpha ?? 1;
      d.active = true;
    } else if (hideExcess) {
      // Send extra drones gently to outer sky as ambient stars
      d.tx = (Math.random() - 0.5) * width * 1.1;
      d.ty = -height * 0.45 + Math.random() * height * 0.25;
      d.tz = 260 + Math.random() * 200;
      d.alpha = 0.25;
      d.active = false;
    }
  }
}

function clearStageTimers() {
  stageTimers.forEach((id) => clearTimeout(id));
  stageTimers = [];
}

async function startShow() {
  if (!loadedImage) return;
  clearStageTimers();
  recolorDrones();

  setupOverlay.classList.add('hidden');
  showHud.classList.remove('hidden');

  // Stage 1: Scattered sky while subject segmentation runs
  currentStage = 'scatter';
  stagePill.textContent = 'Stage 1/3 · Launching Swarm';
  assignTargets(createScatterTargets(DRONE_COUNT, 1.0), false);
  sphereTargets = createSphereTargets(DRONE_COUNT);

  portraitTargets = await buildPortraitAndCaptionTargets(loadedImage);

  // Stage 2: Rotating 3D Sphere
  stageTimers.push(
    setTimeout(() => {
      currentStage = 'sphere';
      sphereAngle = 0;
      stagePill.textContent = 'Stage 2/3 · Forming 3D Sphere';
      assignTargets(sphereTargets, false);
      spawnFirework();
    }, 1800)
  );

  // Stage 3a: Brief outward burst
  stageTimers.push(
    setTimeout(() => {
      currentStage = 'burst';
      stagePill.textContent = 'Stage 3/3 · Developing Portrait';
      assignTargets(createScatterTargets(DRONE_COUNT, 0.75), false);
    }, 5600)
  );

  // Stage 3b: Portrait + Caption formation
  stageTimers.push(
    setTimeout(() => {
      currentStage = 'portrait';
      stagePill.textContent = captionInput.value.trim()
        ? `Formation · ${captionInput.value.trim().toUpperCase()}`
        : 'Formation · Portrait';
      assignTargets(portraitTargets, true);
      spawnFirework();
      setTimeout(spawnFirework, 450);
    }, 6600)
  );
}

function spawnFirework() {
  const x = width * (0.12 + Math.random() * 0.76);
  const targetY = height * (0.14 + Math.random() * 0.35);
  const hue = Math.floor(Math.random() * 360);
  fireworks.push({
    phase: 'rocket',
    x,
    y: height - 40,
    vy: -(7.5 + Math.random() * 3.5),
    targetY,
    hue,
    sparks: [],
  });
}

function updateAndDrawFireworks() {
  for (let i = fireworks.length - 1; i >= 0; i--) {
    const fw = fireworks[i];
    if (fw.phase === 'rocket') {
      fw.y += fw.vy;
      fw.vy *= 0.985;
      ctx.fillStyle = `hsla(${fw.hue}, 100%, 75%, 0.9)`;
      ctx.beginPath();
      ctx.arc(fw.x, fw.y, 2, 0, Math.PI * 2);
      ctx.fill();

      if (fw.y <= fw.targetY || fw.vy > -1.5) {
        fw.phase = 'burst';
        const count = 46;
        for (let s = 0; s < count; s++) {
          const angle = (Math.PI * 2 * s) / count + Math.random() * 0.12;
          const speed = 1.4 + Math.random() * 3.4;
          fw.sparks.push({
            x: fw.x,
            y: fw.y,
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed,
            alpha: 1,
            decay: 0.012 + Math.random() * 0.012,
          });
        }
      }
    } else {
      let alive = 0;
      for (const sp of fw.sparks) {
        if (sp.alpha <= 0) continue;
        sp.x += sp.vx;
        sp.y += sp.vy;
        sp.vy += 0.045;
        sp.vx *= 0.985;
        sp.alpha -= sp.decay;
        if (sp.alpha > 0) {
          alive++;
          ctx.fillStyle = `hsla(${fw.hue}, 95%, 70%, ${sp.alpha})`;
          ctx.beginPath();
          ctx.arc(sp.x, sp.y, 1.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if (alive === 0) {
        fireworks.splice(i, 1);
      }
    }
  }
}

function drawSkyAndCity(time) {
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, '#03040a');
  grad.addColorStop(0.7, '#090d1b');
  grad.addColorStop(1, '#11162a');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Stars
  for (const s of stars) {
    const twinkle = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(time * s.speed + s.phase));
    ctx.fillStyle = `rgba(255, 248, 235, ${twinkle})`;
    ctx.beginPath();
    ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
    ctx.fill();
  }

  updateAndDrawFireworks();

  // City Skyline
  for (const b of buildings) {
    const by = height - b.h;
    ctx.fillStyle = '#060811';
    ctx.fillRect(b.x, by, b.w, b.h);
    for (const w of b.windows) {
      ctx.fillStyle = w.warm ? 'rgba(255, 214, 150, 0.38)' : 'rgba(165, 210, 255, 0.25)';
      ctx.fillRect(b.x + w.rx, by + w.ry, 3, 4);
    }
  }
}

function animate(now) {
  const time = now * 0.001;
  drawSkyAndCity(time);

  if (now - lastFireworkTime > (currentStage === 'idle' ? 3200 : 2400)) {
    lastFireworkTime = now;
    if (Math.random() < 0.75) spawnFirework();
  }

  if (currentStage === 'sphere') {
    sphereAngle += 0.009;
  }

  const fov = 560;
  const cx = width / 2;
  const cy = height / 2;
  const stiffness = currentStage === 'portrait' ? 0.055 : 0.042;
  const damping = 0.82;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  const cosA = Math.cos(sphereAngle);
  const sinA = Math.sin(sphereAngle);

  for (let i = 0; i < drones.length; i++) {
    const d = drones[i];
    let tx = d.tx;
    let ty = d.ty;
    let tz = d.tz;

    if (currentStage === 'sphere') {
      const rx = tx * cosA - tz * sinA;
      const rz = tx * sinA + tz * cosA;
      tx = rx;
      tz = rz;
    }

    // Subtle hover motion (tighter during portrait formation for crisp detail)
    const hoverAmp = currentStage === 'portrait' ? 0.18 : 1.4;
    const hoverX = Math.sin(time * 1.4 + d.phase) * hoverAmp;
    const hoverY = Math.cos(time * 1.1 + d.phase) * hoverAmp;

    d.vx = (d.vx + (tx + hoverX - d.x) * stiffness) * damping;
    d.vy = (d.vy + (ty + hoverY - d.y) * stiffness) * damping;
    d.vz = (d.vz + (tz - d.z) * stiffness) * damping;

    d.x += d.vx;
    d.y += d.vy;
    d.z += d.vz;

    const depth = fov + d.z;
    if (depth <= 10) continue;

    const scale = fov / depth;
    const sx = cx + d.x * scale;
    const sy = cy + d.y * scale;
    const r = Math.max(0.55, d.size * scale * (d.active ? 1.0 : 0.55));

    const b = d.alpha ?? 1;
    ctx.globalAlpha = d.active ? Math.min(1, (0.55 + scale * 0.42) * b) : 0.16;
    ctx.fillStyle = d.color;
    ctx.beginPath();
    ctx.arc(sx, sy, r * 1.75, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = d.active ? Math.min(1, b * 1.05) : 0.28;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(sx, sy, r * 0.78, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
  requestAnimationFrame(animate);
}

// --- Image Upload & Demo Handling ---
function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      cachedMask = null;
      cachedMaskKey = '';
      previewImg.src = e.target.result;
      fileNameEl.textContent = file.name;
      dropPlaceholder.classList.add('hidden');
      previewBox.classList.remove('hidden');
      launchBtn.disabled = false;
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

function createSamplePortrait() {
  const c = document.createElement('canvas');
  c.width = 240;
  c.height = 240;
  const g = c.getContext('2d');

  g.fillStyle = '#000';
  g.fillRect(0, 0, 240, 240);

  // Stylized high-contrast portrait silhouette
  const grad = g.createRadialGradient(120, 102, 12, 120, 112, 85);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.65, '#dcdcdc');
  grad.addColorStop(1, '#222222');

  g.fillStyle = grad;
  g.beginPath();
  g.arc(120, 102, 54, 0, Math.PI * 2);
  g.fill();

  // Shoulders
  g.beginPath();
  g.ellipse(120, 206, 78, 52, 0, Math.PI, Math.PI * 2);
  g.fill();

  // Subtle hair / crown highlights
  g.strokeStyle = '#ffffff';
  g.lineWidth = 6;
  g.beginPath();
  g.arc(120, 96, 60, Math.PI * 1.1, Math.PI * 1.9);
  g.stroke();

  const img = new Image();
  img.onload = () => {
    loadedImage = img;
    if (!captionInput.value.trim()) captionInput.value = 'AARZOO';
    previewImg.src = c.toDataURL();
    fileNameEl.textContent = 'sample-portrait.png';
    dropPlaceholder.classList.add('hidden');
    previewBox.classList.remove('hidden');
    launchBtn.disabled = false;
    startShow();
  };
  img.src = c.toDataURL();
}

dropZone.addEventListener('click', () => fileInput.click());
changeImgBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});
dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  handleFile(e.dataTransfer.files[0]);
});

thresholdSlider.addEventListener('input', () => {
  thresholdVal.textContent = thresholdSlider.value;
});

function getSupportedMimeType() {
  const candidates = [
    'video/mp4;codecs=avc1',
    'video/mp4',
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  for (const type of candidates) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(type)) {
      return type;
    }
  }
  return '';
}

function stopRecordingClip(save = true) {
  if (recordStopTimer) {
    clearTimeout(recordStopTimer);
    recordStopTimer = null;
  }
  recordBtn.classList.remove('recording');
  recordBtn.textContent = 'Download Clip';

  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    if (!save) {
      mediaRecorder.onstop = null;
    }
    mediaRecorder.stop();
  }
}

async function toggleRecordingClip() {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    stopRecordingClip(true);
    return;
  }

  if (typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
    alert('Video recording is not supported in this browser.');
    return;
  }

  const mimeType = getSupportedMimeType();
  const stream = canvas.captureStream(60);
  recordedChunks = [];

  try {
    mediaRecorder = mimeType
      ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 })
      : new MediaRecorder(stream);
  } catch (err) {
    console.warn('MediaRecorder fallback:', err);
    mediaRecorder = new MediaRecorder(stream);
  }

  const ext = (mediaRecorder.mimeType || mimeType).includes('mp4') ? 'mp4' : 'webm';
  const baseName = (captionInput.value.trim() || 'drone-show')
    .toLowerCase()
    .replace(/[^a-z0-9-_]+/g, '-');

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) {
      recordedChunks.push(e.data);
    }
  };

  mediaRecorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    if (!recordedChunks.length) return;
    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'video/webm' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${baseName}-drone-show.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  recordBtn.classList.add('recording');
  recordBtn.textContent = 'Stop & Save';

  // Restart show from Stage 1 and record full sequence + 2.5s final portrait hold
  await startShow();
  mediaRecorder.start(250);

  recordStopTimer = setTimeout(() => {
    stopRecordingClip(true);
  }, 10500);
}

launchBtn.addEventListener('click', startShow);
demoBtn.addEventListener('click', createSamplePortrait);
recordBtn.addEventListener('click', toggleRecordingClip);
replayBtn.addEventListener('click', startShow);
newPhotoBtn.addEventListener('click', () => {
  stopRecordingClip(false);
  clearStageTimers();
  currentStage = 'idle';
  showHud.classList.add('hidden');
  setupOverlay.classList.remove('hidden');
  assignTargets(createScatterTargets(DRONE_COUNT, 1.0), false);
});

window.addEventListener('resize', resize);

// Boot
resize();
initDrones();
assignTargets(createScatterTargets(DRONE_COUNT, 1.0), false);
requestAnimationFrame(animate);
