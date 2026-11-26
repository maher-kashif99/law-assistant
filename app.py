import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import (
    PAGE_CONFIG,
    DATASET_OPTIONS,
    DEFAULT_DATASET,
    USE_LM_STUDIO,
    LM_STUDIO_API_URL,
)
from src.model_loader import load_model, generate_response
from src.law_database import (
    search_by_section_number,
    search_by_crime_name,
    get_section_context,
    get_all_sections,
    save_training_corpus,
)

st.set_page_config(**PAGE_CONFIG)

# ============================================================================
# HERO: 3D NETWORK GLOBE + TITLE (light, soft-shadow globe in Pakistan green)
# ============================================================================
HERO_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: transparent; }
  #c { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
  .hero {
    position: absolute; left: 0; right: 0; top: 50%;
    text-align: center; pointer-events: none;
  }
  .title {
    font-family: 'Cinzel', 'Trajan Pro', Georgia, serif;
    font-weight: 700;
    font-size: clamp(2rem, 6.2vw, 4.4rem);
    letter-spacing: .2em;
    color: #0c3b27;
    text-shadow: 0 2px 0 rgba(255,255,255,.9), 5px 8px 16px rgba(60,100,80,.28);
    line-height: 1.05;
    white-space: nowrap;
  }
  .sub {
    margin-top: 14px;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    font-size: clamp(.62rem, 1.35vw, 1rem);
    letter-spacing: clamp(2px, .5vw, 6px);
    color: #5d7a6b;
    white-space: nowrap;
  }
  .sub i { font-style: normal; color: #f08a3c; margin: 0 .9em; font-weight: 600; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div class="hero">
  <div class="title">KNOW PAKISTAN</div>
  <div class="sub">PENAL CODE<i>|</i>LEGAL ASSISTANT<i>|</i>AI POWERED</div>
</div>
<script>
const cv = document.getElementById('c');
const ctx = cv.getContext('2d');
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let W, H, R, CX, CY, dpr;

function resize() {
  dpr = window.devicePixelRatio || 1;
  W = window.innerWidth; H = window.innerHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  R = Math.min(H * 0.40, W * 0.26);
  CX = W / 2; CY = H * 0.47;
}
window.addEventListener('resize', resize);
resize();

const N = 240, pts = [];
const ga = Math.PI * (3 - Math.sqrt(5));
for (let i = 0; i < N; i++) {
  const y = 1 - (i / (N - 1)) * 2;
  const r = Math.sqrt(1 - y * y);
  const th = ga * i;
  pts.push({ x: Math.cos(th) * r, y: y, z: Math.sin(th) * r, s: 0.7 + Math.random() * 1.5 });
}
const pairs = [];
for (let i = 0; i < N; i++) {
  for (let j = i + 1; j < N; j++) {
    const dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y, dz = pts[i].z - pts[j].z;
    const d = Math.sqrt(dx*dx + dy*dy + dz*dz);
    if (d < 0.36) pairs.push([i, j, d]);
  }
}

const orange = new Set();
while (orange.size < 12) orange.add(Math.floor(Math.random() * N));
pts.forEach((p, i) => { p.o = orange.has(i); p.ph = Math.random() * 6.283; p.rate = 0.002 + Math.random() * 0.004; });

let mx = -1, my = -1, hover = false, tiltTarget = 0.32, spin = 0.0025, spinTarget = 0.0025;
cv.addEventListener('mousemove', e => {
  const r = cv.getBoundingClientRect();
  mx = e.clientX - r.left; my = e.clientY - r.top; hover = true;
  spinTarget = ((mx - CX) / W) * 0.035;
  tiltTarget = 0.32 + ((my - CY) / H) * 0.9;
});
cv.addEventListener('mouseleave', () => { hover = false; spinTarget = 0.0025; tiltTarget = 0.32; });
cv.addEventListener('touchmove', e => {
  const r = cv.getBoundingClientRect(), t = e.touches[0];
  mx = t.clientX - r.left; my = t.clientY - r.top; hover = true;
  spinTarget = ((mx - CX) / W) * 0.035; tiltTarget = 0.32 + ((my - CY) / H) * 0.9;
}, { passive: true });
cv.addEventListener('touchend', () => { hover = false; spinTarget = 0.0025; tiltTarget = 0.32; });

const stars = [];
for (let i = 0; i < 70; i++) stars.push({ x: Math.random(), y: Math.random(), r: Math.random() * 1.1 + 0.3, p: Math.random() * 6.28 });

const rings = [
  { rx: 1.55, ry: 0.30, rot: -0.22, speed: 0.0007, t: 0.4 },
  { rx: 1.30, ry: 0.22, rot:  0.12, speed: -0.0010, t: 2.2 },
  { rx: 1.85, ry: 0.55, rot: -0.35, speed: 0.0004, t: 4.0 },
];

let rot = 0, tilt = 0.32, T = 0;

function project(p) {
  const cy = Math.cos(rot), sy = Math.sin(rot);
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  let x = p.x * cy - p.z * sy;
  let z = p.x * sy + p.z * cy;
  let y = p.y * ct - z * st;
  z = p.y * st + z * ct;
  const persp = 3 / (3 + z * 0.55);
  return { x: CX + x * R * persp, y: CY + y * R * persp, z: z, k: persp };
}

function drawStars(t) {
  stars.forEach(s => {
    const a = 0.12 + 0.2 * Math.sin(t * 0.0008 + s.p);
    ctx.beginPath();
    ctx.arc(s.x * W, s.y * H, s.r, 0, 6.283);
    ctx.fillStyle = 'rgba(40,120,85,' + Math.max(0.04, a) + ')';
    ctx.fill();
  });
}

function drawRipples() {
  const cy = CY + R * 1.1;
  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    ctx.ellipse(CX, cy + i * 3, R * (1.0 + i * 0.24), R * (0.13 + i * 0.03), 0, 0, 6.283);
    ctx.strokeStyle = 'rgba(30,140,90,' + (0.16 - i * 0.035) + ')';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function drawSphereBody() {
  // soft white halo (top-left light source)
  let g = ctx.createRadialGradient(CX - R * 0.25, CY - R * 0.3, R * 0.6, CX, CY, R * 1.5);
  g.addColorStop(0, 'rgba(255,255,255,0.85)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(CX, CY, R * 1.5, 0, 6.283); ctx.fill();

  // raised body with soft drop shadow
  ctx.save();
  ctx.shadowColor = 'rgba(70,110,90,0.38)';
  ctx.shadowBlur = 46; ctx.shadowOffsetX = 20; ctx.shadowOffsetY = 26;
  g = ctx.createRadialGradient(CX - R * 0.35, CY - R * 0.4, R * 0.1, CX, CY, R);
  g.addColorStop(0, 'rgba(250,254,252,0.97)');
  g.addColorStop(1, 'rgba(206,224,214,0.97)');
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(CX, CY, R, 0, 6.283); ctx.fill();
  ctx.restore();

  // inner dish for depth
  g = ctx.createRadialGradient(CX + R * 0.1, CY + R * 0.1, R * 0.2, CX, CY, R * 0.86);
  g.addColorStop(0, 'rgba(255,255,255,0.0)');
  g.addColorStop(1, 'rgba(160,195,177,0.28)');
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(CX + R * 0.04, CY + R * 0.04, R * 0.86, 0, 6.283); ctx.fill();

  ctx.beginPath(); ctx.arc(CX, CY, R, 0, 6.283);
  ctx.strokeStyle = 'rgba(255,255,255,0.9)';
  ctx.lineWidth = 1.5; ctx.stroke();
}

function ringPoint(rg, t) {
  const x0 = Math.cos(t) * rg.rx * R, y0 = Math.sin(t) * rg.ry * R;
  const c = Math.cos(rg.rot), s = Math.sin(rg.rot);
  return { x: CX + x0 * c - y0 * s, y: CY + x0 * s + y0 * c, back: Math.sin(t) < 0 };
}

function drawRings(t, part) {
  rings.forEach(rg => {
    if (part === 'path') {
      ctx.beginPath();
      for (let a = 0; a <= 6.30; a += 0.05) {
        const p = ringPoint(rg, a);
        a === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = 'rgba(30,150,95,0.20)';
      ctx.lineWidth = 1;
      ctx.stroke();
    } else {
      for (let k = 0; k < 14; k++) {
        const p = ringPoint(rg, rg.t - k * 0.035 * Math.sign(rg.speed || 1));
        ctx.beginPath();
        ctx.arc(p.x, p.y, Math.max(0.4, 2.6 - k * 0.18), 0, 6.283);
        ctx.fillStyle = 'rgba(20,140,85,' + (0.9 - k * 0.06) + ')';
        ctx.shadowColor = '#2ea36a'; ctx.shadowBlur = k === 0 ? 10 : 0;
        ctx.fill();
      }
      ctx.shadowBlur = 0;
      if (rg === rings[0]) {
        const q = ringPoint(rg, rg.t + 3.3), bl = 0.5 + 0.5 * Math.sin(T * 0.006);
        ctx.beginPath(); ctx.arc(q.x, q.y, 2 + 2 * bl, 0, 6.283);
        ctx.fillStyle = 'rgba(255,138,50,' + (0.5 + 0.5 * bl) + ')';
        ctx.shadowColor = '#ff9a1f'; ctx.shadowBlur = 12; ctx.fill(); ctx.shadowBlur = 0;
      }
    }
  });
}

function drawNetwork() {
  const proj = pts.map(project);
  for (const [i, j, d] of pairs) {
    const a = proj[i], b = proj[j];
    const depth = (a.z + b.z) / 2;
    const al = (0.08 + 0.40 * (depth + 1) / 2) * (1 - d / 0.40);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = 'rgba(25,125,80,' + al + ')';
    ctx.lineWidth = 0.7;
    ctx.stroke();
  }
  if (hover) {
    for (let i = 0; i < N; i++) {
      const p = proj[i];
      if (p.z < -0.2) continue;
      const d = Math.hypot(p.x - mx, p.y - my);
      if (d < 110) {
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(mx, my);
        ctx.strokeStyle = 'rgba(15,122,67,' + (0.6 * (1 - d / 110)) + ')';
        ctx.lineWidth = 0.9; ctx.stroke();
      }
    }
  }
  const order = proj.map((p, i) => i).sort((a, b) => proj[a].z - proj[b].z);
  for (const i of order) {
    const p = proj[i], f = (p.z + 1) / 2;
    const near = hover ? Math.max(0, 1 - Math.hypot(p.x - mx, p.y - my) / 110) : 0;
    if (pts[i].o) {
      const b = 0.5 + 0.5 * Math.sin(T * pts[i].rate + pts[i].ph);
      const a = (0.3 + 0.7 * f) * (0.3 + 0.7 * b);
      ctx.beginPath();
      ctx.arc(p.x, p.y, (2 + 2 * b) * (0.6 + f) * p.k, 0, 6.283);
      ctx.fillStyle = 'rgba(255,138,50,' + a + ')';
      ctx.shadowColor = '#ff9a1f'; ctx.shadowBlur = 5 + 12 * b;
      ctx.fill(); ctx.shadowBlur = 0;
      continue;
    }
    ctx.beginPath();
    ctx.arc(p.x, p.y, pts[i].s * (0.6 + f + near * 1.2) * p.k, 0, 6.283);
    ctx.fillStyle = 'rgba(18,128,74,' + Math.min(1, 0.22 + 0.78 * f + near * 0.5) + ')';
    ctx.fill();
  }
}

function animate(t) {
  T = t;
  ctx.clearRect(0, 0, W, H);
  drawStars(t);
  drawRipples();
  drawRings(t, 'path');
  drawSphereBody();
  drawNetwork();
  drawRings(t, 'dots');
  if (!reduced) {
    spin += (spinTarget - spin) * 0.06;
    tilt += (tiltTarget - tilt) * 0.06;
    rot += spin;
    rings.forEach(rg => rg.t += rg.speed * 16 * (hover ? 2.2 : 1));
  }
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
</script>
</body>
</html>
"""

# ============================================================================
# THEME CSS  (soft neumorphic light UI, Pakistan-flag green)
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  color-scheme: light;
  --bg: #e3ece7;
  --sl: rgba(255, 255, 255, .95);          /* light shadow */
  --sd: rgba(98, 132, 115, .38);           /* dark shadow  */
  --green-deep: #01411c;                   /* Pakistan flag green */
  --green: #0f7a43;
  --green-lite: #2ea36a;
  --text: #17372a;
  --muted: #6b8577;
  --raise: 8px 8px 18px var(--sd), -8px -8px 18px var(--sl);
  --raise-sm: 5px 5px 11px var(--sd), -5px -5px 11px var(--sl);
  --inset: inset 4px 4px 9px var(--sd), inset -4px -4px 9px var(--sl);
}

/* Base */
.stApp {
  background:
    radial-gradient(ellipse 55% 40% at 50% 8%, rgba(255,255,255,.75), transparent 70%),
    var(--bg) !important;
  color: var(--text);
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
.stApp p, .stApp label, .stApp li, .stApp span, .stMarkdown { color: var(--text); }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
.block-container { background: transparent; padding: 1rem 2.5rem 3rem 2.5rem !important; max-width: 100% !important; }

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {
  background: #dde8e2 !important;
  box-shadow: 8px 0 22px var(--sd);
  border-right: none !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: .5rem 1.25rem 1.5rem 1.25rem; }
.side-title {
  display: flex; align-items: center; gap: .7rem;
  font-size: 1.25rem; font-weight: 700; color: var(--green-deep);
  margin: .5rem 0 1.1rem 0;
}
.side-label { color: var(--muted); font-size: .92rem; margin-bottom: .4rem; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted) !important; font-size: .88rem; }
section[data-testid="stSidebar"] hr { border-color: rgba(98,132,115,.25) !important; }

.stSelectbox [data-baseweb="select"] > div {
  background: var(--bg) !important; border: none !important; border-radius: 14px !important;
  box-shadow: var(--inset); min-height: 3rem; color: var(--text) !important;
}
.stSelectbox [data-baseweb="select"] * { color: var(--text) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"] {
  background: #eef4f0 !important; border: 1px solid rgba(98,132,115,.25);
}
div[data-baseweb="popover"] li:hover { background: rgba(46,163,106,.18) !important; }

.status-box {
  display: flex; align-items: center; justify-content: space-between; gap: .75rem;
  background: var(--bg); border-radius: 14px; box-shadow: var(--inset);
  padding: .9rem 1rem; margin: .75rem 0 1rem 0; font-size: .92rem; color: var(--green-deep);
}
.status-box .status-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
.status-box .endpoint { color: var(--green); font-size: .85rem; margin-top: .3rem; word-break: break-all; }

/* ---------------- Buttons: base = raised green ---------------- */
.stButton > button {
  width: 100%;
  background: linear-gradient(145deg, #138a4e, var(--green-deep));
  border: none; color: #fff; border-radius: 14px;
  padding: .75rem 1.2rem; font-weight: 600; font-size: .95rem; letter-spacing: .3px;
  box-shadow: var(--raise-sm);
  transition: box-shadow .2s, transform .2s;
}
.stButton > button:hover { color: #fff; transform: translateY(-1px); box-shadow: 7px 7px 15px var(--sd), -6px -6px 13px var(--sl); }
.stButton > button:active { box-shadow: inset 3px 3px 7px rgba(0,0,0,.35); transform: none; }
.stButton > button:focus-visible { outline: 2px solid var(--green-lite); outline-offset: 2px; }

/* Outline-style (neutral raised) buttons */
.st-key-sidebar_save button, [class*="st-key-chip_"] button {
  background: var(--bg); color: var(--green-deep); box-shadow: var(--raise-sm);
}
.st-key-sidebar_save button:hover, [class*="st-key-chip_"] button:hover { color: var(--green); }
.st-key-sidebar_save button:active, [class*="st-key-chip_"] button:active { box-shadow: var(--inset); }

/* ---------------- Floating nav pill ---------------- */
.st-key-nav_bar {
  max-width: 980px; margin: 0 auto;
  background: var(--bg); border-radius: 999px; box-shadow: var(--raise);
  padding: .35rem 1.4rem;
}
.st-key-nav_bar [data-testid="stHorizontalBlock"] { align-items: center; gap: .25rem; }
.brand { display: flex; align-items: center; gap: .6rem; font-family: 'Cinzel', Georgia, serif; font-weight: 700; color: var(--green-deep); letter-spacing: 3px; font-size: 1rem; white-space: nowrap; }
.st-key-nav_home button, .st-key-nav_ai button, .st-key-nav_sections button, .st-key-nav_about button {
  background: transparent !important; border: none !important; border-radius: 0 !important;
  border-bottom: 2px solid transparent !important; box-shadow: none !important;
  color: var(--muted) !important; font-size: .78rem; font-weight: 600; letter-spacing: 2px; padding: .55rem .4rem;
}
.st-key-nav_home button:hover, .st-key-nav_ai button:hover, .st-key-nav_sections button:hover, .st-key-nav_about button:hover {
  color: var(--green) !important; transform: none;
}

/* ---------------- Stage: globe + input directly beneath, zero gap ---------------- */
.st-key-stage, .st-key-stage > [data-testid="stVerticalBlock"] { gap: 0 !important; }
iframe[title="st.iframe"], iframe[title="streamlit_app"], [data-testid="stIFrame"] {
  background: transparent !important; border: none !important; display: block;
}
.st-key-under_globe { max-width: 780px; margin: -26px auto 0 auto; position: relative; z-index: 5; }
.st-key-under_globe [data-testid="stVerticalBlock"] { gap: .8rem; }

/* Search pill */
.st-key-search_row [data-testid="stHorizontalBlock"] {
  position: relative; align-items: center; gap: 0 !important;
  background: var(--bg); border-radius: 999px; box-shadow: var(--inset);
  padding: 5px 7px 5px 0;
}
.st-key-search_row [data-testid="stHorizontalBlock"]::before {
  content: ""; position: absolute; left: 22px; top: 50%; width: 20px; height: 20px; transform: translateY(-50%);
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230f7a43' stroke-width='2.2' stroke-linecap='round'><circle cx='11' cy='11' r='7'/><path d='M21 21l-4.3-4.3'/></svg>") no-repeat center / contain;
  pointer-events: none; z-index: 2;
}
.st-key-search_row [data-baseweb="input"], .st-key-search_row [data-baseweb="base-input"] {
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.st-key-search_row input {
  background: transparent !important; border: none !important; box-shadow: none !important;
  color: var(--text) !important; padding: .85rem 1rem .85rem 3.4rem !important; font-size: 1rem;
}
.st-key-search_row input::placeholder { color: #8aa396 !important; }
.st-key-search_arrow button {
  width: 46px !important; height: 46px; min-height: 46px; padding: 0 !important;
  border-radius: 50% !important; font-size: 1.25rem; line-height: 1; margin-left: auto; display: block;
}

/* Other inputs */
.stTextInput [data-baseweb="input"], .stTextArea [data-baseweb="textarea"] {
  background: var(--bg) !important; border: none !important; border-radius: 16px !important; box-shadow: var(--inset);
}
.stTextInput input, .stTextArea textarea { background: transparent !important; color: var(--text) !important; }
.stTextArea textarea::placeholder, .stTextInput input::placeholder { color: #8aa396 !important; }
.stTextInput [data-baseweb="input"]:focus-within, .stTextArea [data-baseweb="textarea"]:focus-within {
  box-shadow: var(--inset), 0 0 0 2px rgba(46,163,106,.45) !important;
}

/* ---------------- Page title row ---------------- */
.section-head { display: flex; align-items: center; gap: 1rem; margin: 2rem 0 .9rem 0; }
.section-head .ring {
  width: 52px; height: 52px; border-radius: 50%; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  background: var(--bg); box-shadow: var(--raise-sm);
}
.section-head .ttl { color: var(--green-deep); font-size: 1.15rem; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; }
.section-head .sub { color: var(--muted); font-size: .92rem; margin-top: .2rem; }

/* ---------------- Result cards ---------------- */
.nm-card {
  background: var(--bg); border-radius: 20px; box-shadow: var(--raise);
  padding: 1.25rem 1.5rem; margin: 1rem 0; color: var(--text);
}
.nm-card h3 { margin: 0 0 .5rem 0; color: var(--green-deep); font-size: 1.25rem; }
.nm-card .lbl { color: var(--green); font-weight: 700; }
.punishment-box {
  background: var(--bg); border-radius: 20px; box-shadow: var(--raise);
  border-left: 5px solid #e8a317; padding: 1.1rem 1.4rem; margin: 1rem 0; color: #5a4300;
}
.punishment-box strong { color: #9a6a00; }
.crime-result {
  background: var(--bg); border-radius: 18px; box-shadow: var(--raise-sm);
  border-left: 5px solid var(--green-lite); padding: 1rem 1.3rem; margin: .9rem 0; color: var(--text);
}

/* Alerts, expanders, dataframe */
.stAlert { background: var(--bg) !important; border: none !important; border-radius: 14px !important; box-shadow: var(--raise-sm); color: var(--text) !important; }
.stAlert * { color: var(--text) !important; }
[data-testid="stExpander"] { background: var(--bg); border: none !important; border-radius: 16px; box-shadow: var(--raise-sm); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--green-deep) !important; }
.stDataFrame { border-radius: 16px !important; box-shadow: var(--raise-sm); overflow: hidden; }
hr { border-color: rgba(98,132,115,.25) !important; }
.stSpinner > div { border-top-color: var(--green) !important; }

.footer { text-align: center; color: var(--muted); font-size: .76rem; letter-spacing: 2.5px; text-transform: uppercase; margin-top: 3rem; padding-bottom: 2rem; }

@media (max-width: 900px) {
  .block-container { padding: 1rem 1rem 2rem 1rem !important; }
  .section-head .ttl { font-size: 1rem; letter-spacing: 1.5px; }
  .st-key-nav_bar { border-radius: 24px; }
}
@media (prefers-reduced-motion: reduce) { .stButton > button { transition: none; } }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE
# ============================================================================
defaults = {
    'model': None,
    'model_loaded': False,
    'using_lm_studio': False,
    'active_nav': 'HOME',
    'search_q': '',
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

NAV_KEYS = {'HOME': 'nav_home', 'AI': 'nav_ai', 'SECTIONS': 'nav_sections', 'ABOUT': 'nav_about'}
_active_key = NAV_KEYS[st.session_state.active_nav]
st.markdown(f"""
<style>
.st-key-{_active_key} button {{
  color: #0f7a43 !important;
  border-bottom: 2px solid #0f7a43 !important;
}}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# ICONS + HELPERS
# ============================================================================
ICON_SCALES = """<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#0f7a43" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M7 21h10M5 6h14"/><path d="M5 6l-3 7a3.5 3.5 0 0 0 6 0L5 6zM19 6l-3 7a3.5 3.5 0 0 0 6 0l-3-7z"/><circle cx="12" cy="4" r="1"/></svg>"""
ICON_CRESCENT = """<svg width="26" height="26" viewBox="0 0 24 24"><path d="M15.5 3.2a9 9 0 1 0 0 17.6A7.2 7.2 0 0 1 15.5 3.2z" fill="#01411c"/><path d="M18.2 8.2l.8 1.7 1.8.3-1.3 1.3.3 1.8-1.6-.9-1.6.9.3-1.8-1.3-1.3 1.8-.3z" fill="#0f7a43"/></svg>"""
ICON_LINK = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0f7a43" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 14a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-1 1"/><path d="M14 10a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l1-1"/></svg>"""
ICON_SEARCH = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0f7a43" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>"""
ICON_CHAT = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0f7a43" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-5.4A8 8 0 1 1 21 12z"/></svg>"""
ICON_LIST = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0f7a43" stroke-width="2" stroke-linecap="round"><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/></svg>"""


def section_head(icon_svg, title, sub=""):
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="section-head">
        <div class="ring">{icon_svg}</div>
        <div><div class="ttl">{title}</div>{sub_html}</div>
    </div>
    """, unsafe_allow_html=True)


def go(page):
    st.session_state.active_nav = page


def set_query(value):
    st.session_state.search_q = value


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown(f"""
    <div class="side-title">{ICON_SCALES} Configuration</div>
    <div class="side-label">Choose legal dataset:</div>
    """, unsafe_allow_html=True)

    dataset_selection = st.selectbox(
        "dataset",
        DATASET_OPTIONS,
        index=DATASET_OPTIONS.index(DEFAULT_DATASET),
        label_visibility="collapsed",
    )
    st.caption("Select the CSV dataset for search results and AI context.")

    status_color = "#1f9d5a" if USE_LM_STUDIO else "#e8a317"
    status_text = "LM Studio mode, connecting to:" if USE_LM_STUDIO else "Local model mode"
    endpoint_text = LM_STUDIO_API_URL if USE_LM_STUDIO else 'models/Qwen2.5-Coder-1.5B-Instruct-Q8_0.gguf'
    st.markdown(f"""
    <div class="status-box">
        <div>
            <div><span class="status-dot" style="background:{status_color}; box-shadow:0 0 8px {status_color};"></span>{status_text}</div>
            <div class="endpoint">{endpoint_text}</div>
        </div>
        {ICON_LINK}
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.model_loaded:
        if st.button("Load AI Model", key="sidebar_load_model", use_container_width=True):
            with st.spinner("Loading model..."):
                try:
                    st.session_state.model = load_model()
                    st.session_state.model_loaded = True
                    st.session_state.using_lm_studio = USE_LM_STUDIO
                    st.success("Model loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading model: {str(e)}")
    else:
        model_type = "LM Studio" if st.session_state.using_lm_studio else "Local model"
        st.success(f"{model_type} loaded")
        if st.button("Unload Model", key="sidebar_unload", use_container_width=True):
            st.session_state.model = None
            st.session_state.model_loaded = False
            st.rerun()

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

    if st.button("Save selected dataset for training", key="sidebar_save", use_container_width=True):
        try:
            output_paths = save_training_corpus(dataset_selection)
            st.success("Training corpus exported successfully!")
            for path in output_paths:
                st.write(f"- {path}")
        except Exception as e:
            st.error(f"Error saving training corpus: {str(e)}")

# ============================================================================
# TOP NAVIGATION (floating pill)
# ============================================================================
with st.container(key="nav_bar"):
    c = st.columns([3.2, 1, 1.5, 1.5, 1])
    c[0].markdown(f'<div class="brand">{ICON_CRESCENT} KNOW PAKISTAN</div>', unsafe_allow_html=True)
    for col, (label, key, page) in zip(
        c[1:],
        [("HOME", "nav_home", "HOME"),
         ("AI ASSISTANT", "nav_ai", "AI"),
         ("ALL SECTIONS", "nav_sections", "SECTIONS"),
         ("ABOUT", "nav_about", "ABOUT")],
    ):
        with col:
            st.button(label, key=key, use_container_width=True, on_click=go, args=(page,))

page = st.session_state.active_nav

# ============================================================================
# STAGE: globe stays on every page; the active input sits directly beneath it
# ============================================================================
ai_clicked = False
ai_query = ""

with st.container(key="stage"):
    st.components.v1.html(HERO_HTML, height=470, scrolling=False)

    with st.container(key="under_globe"):
        if page == "HOME":
            with st.container(key="search_row"):
                sc = st.columns([20, 1])
                with sc[0]:
                    st.text_input(
                        "search",
                        key="search_q",
                        placeholder="Section number (302) or crime name (theft)...",
                        label_visibility="collapsed",
                    )
                with sc[1]:
                    st.button("→", key="search_arrow", help="Search")

            chips = [("302 · Murder", "302"), ("379 · Theft", "379"),
                     ("420 · Cheating", "420"), ("Assault", "assault")]
            cc = st.columns([1.2, 1, 1, 1, 1, 1.2])
            for i, (label, value) in enumerate(chips):
                with cc[i + 1]:
                    st.button(label, key=f"chip_{i}", use_container_width=True,
                              on_click=set_query, args=(value,))

        elif page == "AI":
            if not st.session_state.model_loaded:
                st.error("Load the AI model from the Configuration panel to ask questions.")
            else:
                ai_query = st.text_area(
                    "ai_query",
                    placeholder="Ask any legal question about Pakistani law...",
                    height=110,
                    label_visibility="collapsed",
                )
                ai_clicked = st.button("Get AI Response", key="ai_query_btn", use_container_width=True)

# ============================================================================
# PAGE CONTENT (rendered below the globe, so the globe never goes away)
# ============================================================================
if page == "HOME":
    q = st.session_state.search_q.strip()

    if not q:
        section_head(ICON_SEARCH, "Search the Penal Code",
                     "Type a section number or a crime name. Press Enter to search.")
    elif re.fullmatch(r"\d+[\-A-Za-z]*", q):
        # ---------- Section number ----------
        section_data = search_by_section_number(q, dataset_selection)
        if section_data:
            section_head(ICON_SEARCH, f"Section {section_data['section_number']}")
            st.markdown(f"""
            <div class="nm-card">
                <h3>Section {section_data['section_number']}: {section_data['crime_name']}</h3>
                <p style="margin:0; color:#6b8577;"><strong>Category:</strong> {section_data['category']}</p>
            </div>
            <div class="punishment-box">
                <strong>Punishment:</strong><br>{section_data['punishment']}
            </div>
            <div class="nm-card">
                <span class="lbl">Description:</span><br>{section_data['description']}
            </div>
            <div class="nm-card">
                <span class="lbl">Key Elements:</span><br>{section_data['key_elements']}
            </div>
            """, unsafe_allow_html=True)

            if st.session_state.model_loaded:
                if st.button("Get AI Explanation", key=f"ai_explain_{q}", use_container_width=True):
                    with st.spinner("Generating AI explanation..."):
                        context = get_section_context(q, dataset_selection)
                        response = generate_response(
                            st.session_state.model,
                            "Explain this section in detail and its implications in Pakistani law.",
                            context,
                        )
                        st.markdown('<div class="nm-card"><span class="lbl">AI Legal Explanation:</span></div>',
                                    unsafe_allow_html=True)
                        st.write(response)
        else:
            st.warning(f"Section {q} was not found. Try another section number.")
    else:
        # ---------- Crime name / keyword ----------
        results = search_by_crime_name(q, dataset_selection)
        section_head(ICON_SEARCH, "Search Results", f"Matches for “{q}”")

        if results:
            st.info(f"Found {len(results)} matching section(s)")
            for idx, result in enumerate(results, 1):
                st.markdown(f"""
                <div class="crime-result">
                    <strong>Section {result['section_number']}: {result['crime_name']}</strong><br>
                    <em>Category: {result['category']}</em><br>
                    <strong>Punishment:</strong> {result['punishment']}
                </div>
                """, unsafe_allow_html=True)

                with st.expander(f"View full details for Section {result['section_number']}"):
                    sd = search_by_section_number(result['section_number'], dataset_selection)
                    st.markdown(f"<strong style='color:#0f7a43;'>Description:</strong><br>{sd['description']}",
                                unsafe_allow_html=True)
                    st.markdown(f"<strong style='color:#0f7a43;'>Key Elements:</strong><br>{sd['key_elements']}",
                                unsafe_allow_html=True)

                    if st.session_state.model_loaded:
                        if st.button("AI Explanation", key=f"ai_crime_{idx}"):
                            with st.spinner("Generating explanation..."):
                                context = get_section_context(result['section_number'], dataset_selection)
                                response = generate_response(
                                    st.session_state.model,
                                    "Explain this section and when it applies.",
                                    context,
                                )
                                st.markdown(response)
        else:
            st.warning(f"No results found for “{q}”. Try different keywords.")

elif page == "AI":
    section_head(ICON_CHAT, "AI Legal Assistant", "Answers are generated from the selected dataset. Not legal advice.")
    if ai_clicked:
        if ai_query.strip():
            with st.spinner("Analyzing your question..."):
                response = generate_response(st.session_state.model, ai_query)
            st.markdown('<div class="nm-card"><span class="lbl">Response:</span></div>', unsafe_allow_html=True)
            st.write(response)
        else:
            st.warning("Please enter a question.")

elif page == "SECTIONS":
    section_head(ICON_LIST, "All Available Sections", f"Dataset: {dataset_selection}")
    all_sections = get_all_sections(dataset_selection)
    st.dataframe(pd.DataFrame(all_sections), use_container_width=True, hide_index=True)

elif page == "ABOUT":
    section_head(ICON_SCALES, "About Know Pakistan")
    st.markdown("""
    <div class="nm-card">
        Know Pakistan is a legal assistant for the Pakistan Penal Code. Search any section by number,
        find offences by name, and ask the AI assistant to explain a section in plain language.<br><br>
        This tool is for information only and is not a substitute for advice from a qualified lawyer.
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">Know Pakistan | Pakistan Penal Code & Legal Assistant</div>
""", unsafe_allow_html=True)