#!/usr/bin/env python3
"""ONSO v4.1 Compiler: Merges modular phase files, runs Computational Intelligence & Epistemology Engine
(DST vs Bayes, Popperian ACH, Brandes/PageRank/Burt SNA, Percolation Simulation),
and builds a self-contained offline interactive Knowledge Graph viewer."""

import json
import os
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_engine  # noqa: E402

SCHEMA_PATH = BASE_DIR / "ontology" / "onso_schema.json"
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = BASE_DIR / "viewer" / "graph.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ONSO v4.1 算法与哲学情报知识图谱 — 2011 抓捕本·拉登完整复原</title>
<style>
  :root {
    --bg: #0b0f19;
    --panel: #111827;
    --panel-2: #1f2937;
    --border: #2b3548;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --accent: #38bdf8;
    --verified: #10b981;
    --inferred: #f59e0b;
    --disputed: #f43f5e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text);
    height: 100vh; overflow: hidden; display: flex; flex-direction: column;
  }
  header {
    min-height: 54px; background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 6px 16px; display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 9px; white-space: nowrap; }
  .brand .badge {
    background: rgba(139, 92, 246, 0.2); color: #c4b5fd;
    border: 1px solid rgba(139, 92, 246, 0.45);
    padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
  }
  .brand h1 { font-size: 14px; font-weight: 600; }
  .controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  select, input[type="text"], button {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-size: 11.5px; outline: none;
  }
  input[type="text"] { width: 145px; }
  input[type="text"]:focus, select:focus { border-color: var(--accent); }
  button { cursor: pointer; transition: 0.15s; white-space: nowrap; }
  button:hover { border-color: var(--accent); color: #fff; }
  button.active { background: rgba(56, 189, 248, 0.2); border-color: var(--accent); color: var(--accent); }

  .filter-bar {
    background: #0e1422; border-bottom: 1px solid var(--border);
    padding: 6px 16px; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; flex-shrink: 0;
  }
  .chip {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px;
    padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel); cursor: pointer; user-select: none;
  }
  .chip.off { opacity: 0.32; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  .workspace { flex: 1; display: flex; min-height: 0; position: relative; }
  #canvas-wrap {
    flex: 1; position: relative; overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #131c31 0%, #0b0f19 72%);
  }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .hud-stats {
    position: absolute; left: 14px; bottom: 14px;
    background: rgba(17, 24, 39, 0.86); backdrop-filter: blur(6px);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 12px; font-size: 11px; color: var(--muted);
    display: flex; gap: 14px; pointer-events: none;
  }
  .hud-stats strong { color: var(--text); }
  .legend-edge {
    position: absolute; left: 14px; top: 14px;
    background: rgba(17, 24, 39, 0.84); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 11px; color: var(--muted);
    display: flex; gap: 12px; pointer-events: none;
  }
  .legend-edge span { display: inline-flex; align-items: center; gap: 5px; }
  .line-solid { width: 16px; height: 2px; background: #64748b; display: inline-block; }
  .line-dashed { width: 16px; height: 0; border-top: 2px dashed var(--inferred); display: inline-block; }
  .line-disputed { width: 16px; height: 0; border-top: 2px dotted var(--disputed); display: inline-block; }

  aside {
    width: 410px; background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden; flex-shrink: 0;
  }
  .inspector-head {
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }
  .tab-group { display: flex; gap: 6px; }
  .tab-btn { padding: 4px 10px; font-size: 11.5px; border-radius: 5px; }
  .inspector-body { flex: 1; overflow-y: auto; padding: 14px 16px; font-size: 12.5px; line-height: 1.6; }
  .tag {
    display: inline-block; padding: 2px 7px; border-radius: 4px;
    font-size: 10.5px; font-weight: 600; margin-right: 5px; margin-bottom: 5px;
  }
  .card {
    background: #0e1525; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; margin-top: 11px;
  }
  .card h3 { font-size: 11.5px; color: var(--accent); margin-bottom: 6px; letter-spacing: 0.02em; }
  .kv { display: flex; justify-content: space-between; gap: 8px; font-size: 11.5px; padding: 3px 0; border-bottom: 1px dashed rgba(255,255,255,0.06); }
  .kv:last-child { border-bottom: none; }
  .kv .k { color: var(--muted); }
  .kv .v { color: var(--text); text-align: right; }
  .rel-item {
    padding: 6px 8px; border-radius: 6px; background: rgba(255,255,255,0.03);
    border: 1px solid transparent; margin-bottom: 5px; cursor: pointer; font-size: 11.5px;
  }
  .rel-item:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
  .rel-pred { color: var(--accent); font-weight: 600; }
  .bar-wrap { height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 4px; display: flex; }
  .phase-pill {
    display: flex; justify-content: space-between; font-size: 11.5px;
    padding: 4px 8px; border-radius: 5px; margin-bottom: 4px;
    background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.35);
  }
  .philo-quote {
    border-left: 3px solid #8b5cf6; padding: 6px 10px; background: rgba(139,92,246,0.08);
    font-size: 11.5px; color: #ddd6fe; border-radius: 0 6px 6px 0; margin-top: 8px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">ONSO v4.1</span>
    <h1>海神之矛 · 算法与对抗性认识论图谱</h1>
  </div>
  <div class="controls">
    <select id="lodFilter">
      <option value="ALL">LOD: 案卷全明细 (150节点)</option>
      <option value="macro">LOD: 仅宏观主线</option>
    </select>
    <select id="phaseFilter"></select>
    <select id="f3eadFilter"></select>
    <select id="intFilter"></select>
    <select id="statusFilter">
      <option value="ALL">全部证据状态</option>
      <option value="Verified">已证实</option>
      <option value="Inferred">本体推理</option>
      <option value="Disputed">争议/证伪</option>
    </select>
    <input type="text" id="searchInput" placeholder="搜索人物/化名/事件..." />
    <button id="btnToggleSim">暂停力学</button>
    <button id="btnReset">重置视角</button>
  </div>
</header>

<div class="filter-bar" id="classBar"></div>

<div class="workspace">
  <div id="canvas-wrap">
    <canvas id="graphCanvas"></canvas>
    <div class="legend-edge">
      <span><i class="line-solid"></i> 已证实事实</span>
      <span><i class="line-dashed"></i> 本体/SNA推导</span>
      <span><i class="line-disputed"></i> 争议/波普尔证伪</span>
    </div>
    <div class="hud-stats" id="hudStats"></div>
  </div>
  <aside>
    <div class="inspector-head">
      <div class="tab-group">
        <button id="tabOverview" class="tab-btn active">案卷概览</button>
        <button id="tabAlgoLab" class="tab-btn">算法与哲学实验室</button>
      </div>
      <span id="inspectorSub" style="font-size:11px;color:#6b7280;">ONSO v4.1</span>
    </div>
    <div class="inspector-body" id="inspectorBody"></div>
  </aside>
</div>

<script>
const SCHEMA = __SCHEMA_JSON__;
const KG_DATA = __DATA_JSON__;
const ALGO = __ALGO_JSON__;

const canvas = document.getElementById("graphCanvas");
const ctx = canvas.getContext("2d");

let width = 0, height = 0, dpr = window.devicePixelRatio || 1;
let transform = { x: 0, y: 0, k: 1 };
let simRunning = true;
let activeClasses = new Set(Object.keys(SCHEMA.classes));
let selectedLOD = "ALL", selectedPhase = "ALL", selectedF3EAD = "ALL", selectedINT = "ALL", selectedStatus = "ALL";
let searchQuery = "";
let hoveredNode = null, selectedNode = null, selectedEdge = null, draggingNode = null;
let isPanning = false, panStart = { x: 0, y: 0 };

const nodeMap = new Map();
const nodes = KG_DATA.nodes.map((n, idx) => {
  const angle = (idx / KG_DATA.nodes.length) * Math.PI * 2;
  const radius = 240 + (idx % 5) * 65;
  const bc = n.sna ? n.sna.betweenness : 0;
  const baseR = n.granularity === "micro" ? 10 : 14;
  const obj = { ...n, x: Math.cos(angle) * radius, y: Math.sin(angle) * radius, vx: 0, vy: 0, r: Math.min(24, baseR + Math.round(bc * 36)) };
  nodeMap.set(obj.id, obj);
  return obj;
});
const edges = KG_DATA.edges.map(e => ({ ...e, sNode: nodeMap.get(e.source), tNode: nodeMap.get(e.target) })).filter(e => e.sNode && e.tNode);

function setTab(which) {
  document.getElementById("tabOverview").classList.toggle("active", which === "overview");
  document.getElementById("tabAlgoLab").classList.toggle("active", which === "lab");
  selectedNode = null; selectedEdge = null;
  if (which === "lab") renderAlgoLab(); else renderOverview();
}

function initUI() {
  document.getElementById("lodFilter").onchange = e => { selectedLOD = e.target.value; updateStats(); };
  const pf = document.getElementById("phaseFilter");
  pf.innerHTML = `<option value="ALL">全部 6 卷 (案卷级)</option>` + KG_DATA.phases.map(p => `<option value="${p.id}">${p.name}</option>`).join("");
  pf.onchange = e => { selectedPhase = e.target.value; updateStats(); };

  const ff = document.getElementById("f3eadFilter");
  ff.innerHTML = `<option value="ALL">F3EAD: 全部环</option>` + Object.entries(SCHEMA.f3ead_stages).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("");
  ff.onchange = e => { selectedF3EAD = e.target.value; updateStats(); };

  const inf = document.getElementById("intFilter");
  inf.innerHTML = `<option value="ALL">Multi-INT: 全部</option>` + Object.entries(SCHEMA.intel_disciplines).map(([k]) => `<option value="${k}">${k}</option>`).join("");
  inf.onchange = e => { selectedINT = e.target.value; updateStats(); };

  document.getElementById("statusFilter").onchange = e => { selectedStatus = e.target.value; updateStats(); };
  document.getElementById("searchInput").oninput = e => {
    searchQuery = e.target.value.trim().toLowerCase();
    if (searchQuery) {
      const hit = getVisibleNodes().find(n => n.label.toLowerCase().includes(searchQuery) || n.id.toLowerCase().includes(searchQuery));
      if (hit) { selectedNode = hit; selectedEdge = null; centerOn(hit); renderInspectorNode(hit); }
    }
  };
  document.getElementById("btnToggleSim").onclick = e => {
    simRunning = !simRunning; e.target.textContent = simRunning ? "暂停力学" : "恢复力学"; e.target.classList.toggle("active", !simRunning);
  };
  document.getElementById("btnReset").onclick = () => { transform = { x: width / 2, y: height / 2, k: 0.72 }; };
  document.getElementById("tabOverview").onclick = () => setTab("overview");
  document.getElementById("tabAlgoLab").onclick = () => setTab("lab");

  const bar = document.getElementById("classBar");
  bar.innerHTML = Object.entries(SCHEMA.classes).map(([cls, info]) =>
    `<span class="chip" data-cls="${cls}"><span class="dot" style="background:${info.color}"></span>${info.label}</span>`
  ).join("");
  bar.querySelectorAll(".chip").forEach(chip => {
    chip.onclick = () => {
      const cls = chip.dataset.cls;
      if (activeClasses.has(cls)) { activeClasses.delete(cls); chip.classList.add("off"); }
      else { activeClasses.add(cls); chip.classList.remove("off"); }
      updateStats();
    };
  });
}

function getVisibleNodes() {
  return nodes.filter(n => {
    if (!activeClasses.has(n.class)) return false;
    if (selectedLOD === "macro" && n.granularity === "micro") return false;
    if (selectedPhase !== "ALL" && String(n.phase) !== String(selectedPhase)) return false;
    if (selectedF3EAD !== "ALL" && n.f3ead_stage !== selectedF3EAD) return false;
    return true;
  });
}
function getVisibleEdges(vSet) {
  return edges.filter(e => {
    if (!vSet.has(e.sNode) || !vSet.has(e.tNode)) return false;
    if (selectedLOD === "macro" && e.granularity === "micro") return false;
    if (selectedStatus !== "ALL" && e.status !== selectedStatus) return false;
    if (selectedINT !== "ALL" && e.intel_discipline !== selectedINT) return false;
    if (selectedPhase !== "ALL" && String(e.phase) !== String(selectedPhase)) return false;
    return true;
  });
}
function updateStats() {
  const vn = getVisibleNodes(), ve = getVisibleEdges(new Set(vn));
  document.getElementById("hudStats").innerHTML = `
    <span>节点: <strong>${vn.length}</strong> / ${nodes.length}</span>
    <span>三元组: <strong>${ve.length}</strong> / ${edges.length}</span>
    <span>案卷级完成: <strong>6 / 6 卷</strong></span>
    <span>算法: DST · 波普尔ACH · Brandes/PageRank/Burt · 渗流仿真</span>
  `;
}
function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  width = rect.width; height = rect.height;
  canvas.width = width * dpr; canvas.height = height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (transform.x === 0 && transform.y === 0) transform = { x: width / 2, y: height / 2, k: 0.72 };
}
function screenToWorld(sx, sy) { return { x: (sx - transform.x) / transform.k, y: (sy - transform.y) / transform.k }; }
function centerOn(node) { transform.x = width / 2 - node.x * transform.k; transform.y = height / 2 - node.y * transform.k; }

function stepPhysics() {
  if (!simRunning) return;
  const vn = getVisibleNodes(), ve = getVisibleEdges(new Set(vn));
  for (let i = 0; i < vn.length; i++) {
    for (let j = i + 1; j < vn.length; j++) {
      const a = vn[i], b = vn[j];
      let dx = b.x - a.x, dy = b.y - a.y, distSq = dx * dx + dy * dy + 0.01, dist = Math.sqrt(distSq);
      let f = 4600 / distSq, fx = (dx / dist) * f, fy = (dy / dist) * f;
      if (a !== draggingNode) { a.vx -= fx; a.vy -= fy; }
      if (b !== draggingNode) { b.vx += fx; b.vy += fy; }
    }
  }
  for (const e of ve) {
    const a = e.sNode, b = e.tNode;
    let dx = b.x - a.x, dy = b.y - a.y, dist = Math.sqrt(dx * dx + dy * dy) || 1;
    let f = (dist - 130) * 0.016, fx = (dx / dist) * f, fy = (dy / dist) * f;
    if (a !== draggingNode) { a.vx += fx; a.vy += fy; }
    if (b !== draggingNode) { b.vx -= fx; b.vy -= fy; }
  }
  for (const n of vn) {
    if (n === draggingNode) { n.vx = 0; n.vy = 0; continue; }
    n.vx = (n.vx - n.x * 0.002) * 0.84; n.vy = (n.vy - n.y * 0.002) * 0.84;
    n.x += n.vx; n.y += n.vy;
  }
}

function draw() {
  ctx.clearRect(0, 0, width, height);
  ctx.save(); ctx.translate(transform.x, transform.y); ctx.scale(transform.k, transform.k);
  const vn = getVisibleNodes(), ve = getVisibleEdges(new Set(vn));
  const focus = hoveredNode || selectedNode, nbrs = new Set();
  if (focus) {
    nbrs.add(focus.id);
    for (const e of ve) { if (e.sNode === focus) nbrs.add(e.tNode.id); if (e.tNode === focus) nbrs.add(e.sNode.id); }
  }
  for (const e of ve) {
    const a = e.sNode, b = e.tNode;
    const hi = (selectedEdge === e) || (focus && (a === focus || b === focus)), dim = focus && !hi;
    ctx.save(); ctx.beginPath();
    if (e.status === "Inferred") ctx.setLineDash([6, 4]);
    else if (e.status === "Disputed") ctx.setLineDash([2, 4]);
    let stroke = e.status === "Inferred" ? "#f59e0b" : (e.status === "Disputed" ? "#f43f5e" : "#475569");
    if (hi) stroke = "#38bdf8";
    ctx.strokeStyle = stroke; ctx.globalAlpha = dim ? 0.11 : (hi ? 0.95 : 0.55); ctx.lineWidth = hi ? 2.3 : 1.15;
    ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    const ang = Math.atan2(b.y - a.y, b.x - a.x), ax = b.x - Math.cos(ang) * (b.r + 5), ay = b.y - Math.sin(ang) * (b.r + 5);
    ctx.setLineDash([]); ctx.beginPath(); ctx.fillStyle = stroke;
    ctx.moveTo(ax, ay); ctx.lineTo(ax - 7 * Math.cos(ang - 0.35), ay - 7 * Math.sin(ang - 0.35));
    ctx.lineTo(ax - 7 * Math.cos(ang + 0.35), ay - 7 * Math.sin(ang + 0.35)); ctx.closePath(); ctx.fill();
    if (transform.k > 0.88 || hi) {
      ctx.font = "10px -apple-system, PingFang SC, sans-serif"; ctx.fillStyle = hi ? "#e0f2fe" : "#94a3b8"; ctx.textAlign = "center";
      ctx.fillText(e.label || e.predicate, (a.x + b.x) / 2, (a.y + b.y) / 2 - 4);
    }
    ctx.restore();
  }
  for (const n of vn) {
    const color = SCHEMA.classes[n.class]?.color || "#94a3b8";
    const sel = selectedNode === n, hov = hoveredNode === n;
    const hit = searchQuery && (n.label.toLowerCase().includes(searchQuery) || n.id.toLowerCase().includes(searchQuery));
    const dim = focus && !nbrs.has(n.id);
    ctx.save(); ctx.globalAlpha = dim ? 0.15 : 1;
    if (sel || hov || hit) {
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r + 7, 0, Math.PI * 2);
      ctx.fillStyle = color; ctx.globalAlpha = 0.24; ctx.fill(); ctx.globalAlpha = dim ? 0.15 : 1;
    }
    ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
    ctx.lineWidth = sel ? 3 : (n.granularity === "micro" ? 1 : 1.8); ctx.strokeStyle = sel ? "#fff" : "#0b0f19"; ctx.stroke();
    if (transform.k > 0.55 || n.r >= 17 || sel || hov || hit) {
      ctx.font = `${n.r >= 17 ? "600 12px" : "500 10.5px"} -apple-system, PingFang SC, sans-serif`;
      ctx.fillStyle = "#f3f4f6"; ctx.textAlign = "center"; ctx.fillText(n.label, n.x, n.y + n.r + 13);
    }
    ctx.restore();
  }
  ctx.restore();
}
function loop() { stepPhysics(); draw(); requestAnimationFrame(loop); }
function hitNode(wx, wy) {
  const vn = getVisibleNodes();
  for (let i = vn.length - 1; i >= 0; i--) { const n = vn[i]; if ((wx - n.x) ** 2 + (wy - n.y) ** 2 <= (n.r + 5) ** 2) return n; }
  return null;
}
function hitEdge(wx, wy) {
  const vn = getVisibleNodes();
  for (const e of getVisibleEdges(new Set(vn))) {
    const a = e.sNode, b = e.tNode, dx = b.x - a.x, dy = b.y - a.y, lsq = dx * dx + dy * dy;
    if (!lsq) continue;
    let t = Math.max(0.08, Math.min(0.92, ((wx - a.x) * dx + (wy - a.y) * dy) / lsq));
    if (Math.hypot(wx - (a.x + t * dx), wy - (a.y + t * dy)) < 7) return e;
  }
  return null;
}
canvas.addEventListener("mousedown", e => {
  const rect = canvas.getBoundingClientRect(), w = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
  const n = hitNode(w.x, w.y);
  if (n) { draggingNode = n; selectedNode = n; selectedEdge = null; renderInspectorNode(n); }
  else {
    const ed = hitEdge(w.x, w.y);
    if (ed) { selectedEdge = ed; selectedNode = null; renderInspectorEdge(ed); }
    else { isPanning = true; panStart = { x: e.clientX - transform.x, y: e.clientY - transform.y }; }
  }
});
canvas.addEventListener("mousemove", e => {
  const rect = canvas.getBoundingClientRect(), w = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
  if (draggingNode) { draggingNode.x = w.x; draggingNode.y = w.y; return; }
  if (isPanning) { transform.x = e.clientX - panStart.x; transform.y = e.clientY - panStart.y; return; }
  hoveredNode = hitNode(w.x, w.y); canvas.style.cursor = hoveredNode ? "pointer" : "grab";
});
window.addEventListener("mouseup", () => { draggingNode = null; isPanning = false; });
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const nk = Math.max(0.22, Math.min(3.5, transform.k * (e.deltaY < 0 ? 1.12 : 0.89)));
  transform.x = mx - (mx - transform.x) * (nk / transform.k); transform.y = my - (my - transform.y) * (nk / transform.k); transform.k = nk;
}, { passive: false });

function renderOverview() {
  const topSNA = [...nodes].sort((a, b) => (b.sna?.betweenness || 0) - (a.sna?.betweenness || 0)).slice(0, 6);
  const snaHtml = topSNA.map((n, i) => `
    <div class="rel-item" onclick="jumpToNode('${n.id}')">
      <div style="display:flex;justify-content:space-between;">
        <span><strong>#${i + 1} ${n.label}</strong></span>
        <span style="color:#f59e0b;font-weight:700;">BC: ${n.sna.betweenness.toFixed(3)}</span>
      </div>
      <div style="font-size:10.5px;color:#9ca3af;">PR: ${n.sna.pagerank.toFixed(4)} · Burt约束: ${n.sna.constraint.toFixed(2)} · 度: ${n.sna.degree}</div>
    </div>
  `).join("");
  const phasesHtml = KG_DATA.phases.map(p => `
    <div class="phase-pill"><span>${p.name}</span><span style="color:#38bdf8;">案卷级已完结</span></div>
  `).join("");
  document.getElementById("inspectorBody").innerHTML = `
    <div style="font-size:13.5px;font-weight:600;margin-bottom:5px;">ONSO v4.1 全六卷案卷级情报图谱</div>
    <p style="font-size:11.5px;color:#9ca3af;">点击顶部<strong>「算法与哲学实验室」</strong>查看 Dempster-Shafer 奈特不确定性演化、计算型波普尔 ACH 证伪榜与网络渗流斩首仿真。</p>
    <div class="card"><h3>SNA 结构洞桥梁 Top-6 (Brandes + PageRank + Burt)</h3>${snaHtml}</div>
    <div class="card"><h3>六卷案卷级复原全闭环</h3>${phasesHtml}</div>
  `;
}

function renderAlgoLab() {
  const dstHtml = ALGO.dst_trajectory.map(d => {
    const yBel = Math.round(d.yager_bel * 100);
    const yIgn = Math.round(d.yager_ign * 100);
    const yDis = Math.max(0, 100 - yBel - yIgn);
    return `
      <div style="margin-bottom:9px;padding-bottom:8px;border-bottom:1px dashed rgba(255,255,255,0.08);">
        <div style="font-weight:600;font-size:11.5px;color:#e5e7eb;">${d.step}</div>
        <div style="font-size:10.5px;color:#9ca3af;margin-top:2px;">
          Yager(抗Zadeh): <strong style="color:#10b981;">[${yBel}%, ${Math.round(d.yager_pl*100)}%]</strong> · 无知 <strong style="color:#f59e0b;">${yIgn}%</strong> · 冲突K=${d.conflict_K}<br/>
          Dempster: [${Math.round(d.dempster_bel*100)}%, ${Math.round(d.dempster_pl*100)}%] · 贝叶斯: <strong style="color:#38bdf8;">${Math.round(d.bayes_posterior*100)}%</strong>
        </div>
        <div class="bar-wrap" title="Yager分布：绿=支持 | 橙=无知(含冲突K) | 红=反证">
          <div style="width:${yBel}%;background:#10b981;"></div>
          <div style="width:${yIgn}%;background:#f59e0b;"></div>
          <div style="width:${yDis}%;background:#f43f5e;"></div>
        </div>
      </div>
    `;
  }).join("");

  const achHtml = ALGO.popperian_ach.map(c => {
    const col = c.survival_score >= 70 ? "#10b981" : (c.survival_score >= 25 ? "#f59e0b" : "#f43f5e");
    return `
      <div class="rel-item" onclick="jumpToNode('${c.claim_id}')">
        <div style="display:flex;justify-content:space-between;gap:6px;">
          <strong style="font-size:11.5px;">${c.label}</strong>
          <span style="color:${col};font-weight:700;white-space:nowrap;">${c.survival_score}%</span>
        </div>
        <div style="font-size:10.5px;color:#9ca3af;margin-top:2px;">
          图灵分贝: <strong>${c.decibans > 0 ? "+" : ""}${c.decibans} dB</strong> · 支${c.supports_count}/反${c.contradicts_count} · <span style="color:${col}">${c.verdict}</span>
        </div>
      </div>
    `;
  }).join("");

  const dn = ALGO.dark_network;
  const cut = dn.comm_cut_test;
  const dnBridgesHtml = dn.top_darknet_bridges.map((b, i) => `
    <div class="rel-item" onclick="jumpToNode('${b.node_id}')">
      <div style="display:flex;justify-content:space-between;">
        <span><strong>#${i + 1} ${b.label}</strong></span>
        <span style="color:#f59e0b;font-weight:700;">BC: ${b.betweenness.toFixed(3)}</span>
      </div>
      <div style="font-size:10.5px;color:#9ca3af;">Burt约束: ${b.constraint.toFixed(2)} · PR: ${b.pagerank.toFixed(3)} · 度: ${b.degree}</div>
    </div>
  `).join("");

  document.getElementById("inspectorBody").innerHTML = `
    <div class="philo-quote">
      <strong>ONSO v4.1 认识论总纲：</strong>拉卡托斯硬核解释了十年坚持，Yager 规则解决了高冲突 Zadeh 悖论，对抗性暗网投影用数学证明了易卜拉欣的唯一断链桥梁地位。
    </div>
    <div class="card">
      <h3>1. 图谱耦合 Yager vs Dempster vs 贝叶斯 (CLM_PACER_IS_OBL)</h3>
      <div style="font-size:10.5px;color:#9ca3af;margin-bottom:7px;">动态读取图谱真边：绿=支持 · 橙=无知(含冲突K) · 红=反证</div>
      ${dstHtml}
    </div>
    <div class="card">
      <h3>2. 图灵-古德分贝(dB) × 波普尔 ACH 证伪存活榜</h3>
      ${achHtml}
    </div>
    <div class="card">
      <h3>3. 敌方暗网子图投影 (${dn.subgraph_nodes}节点/${dn.subgraph_edges}边) & 斩首断链证明</h3>
      <div style="font-size:11px;padding:6px 8px;border-radius:6px;background:rgba(244,63,94,0.12);border:1px solid rgba(244,63,94,0.35);margin-bottom:8px;">
        <strong>精确物理断链验证：</strong>移除 <strong>${cut.removed_bridge}</strong><br/>
        本·拉登 ↔ 基地运营总管阿提亚 通信跳数：<strong style="color:#38bdf8;">${cut.path_len_before} 跳</strong> → <strong style="color:#f43f5e;">${cut.severed ? "∞ (彻底断链!)" : cut.path_len_after + " 跳"}</strong>
      </div>
      ${dnBridgesHtml}
    </div>
  `;
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function renderInspectorNode(n) {
  const color = SCHEMA.classes[n.class]?.color || "#94a3b8";
  const attrsHtml = Object.entries(n.attributes || {}).map(([k, v]) => `<div class="kv"><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`).join("");
  const rels = edges.filter(e => e.sNode === n || e.tNode === n);
  const relsHtml = rels.map(e => {
    const out = e.sNode === n, other = out ? e.tNode : e.sNode;
    return `
      <div class="rel-item" onclick="jumpToNode('${esc(other.id)}')">
        <div>${out ? "→" : "←"} <span class="rel-pred">${esc(e.label || e.predicate)}</span> · <strong>${esc(other.label)}</strong></div>
        <div style="font-size:10.5px;color:#9ca3af;margin-top:2px;">[${esc(e.intel_discipline || "OSINT")}] ${esc(e.time_window)} · ${esc(e.status)}</div>
      </div>
    `;
  }).join("");
  document.getElementById("inspectorBody").innerHTML = `
    <div style="margin-bottom:6px;">
      <span class="tag" style="background:${color}22;color:${color};border:1px solid ${color}66;">${esc(n.class)} · ${esc(n.subtype || "")}</span>
      <span class="tag" style="background:#1f2937;color:#38bdf8;">${esc(n.f3ead_stage || "")}</span>
      <span class="tag" style="background:#1f2937;color:#9ca3af;">${n.granularity === "micro" ? "案卷明细" : "宏观主线"} · P${esc(n.phase)}</span>
    </div>
    <div style="font-size:16px;font-weight:700;margin-bottom:4px;">${esc(n.label)}</div>
    <div style="font-size:11px;color:#6b7280;margin-bottom:8px;">ID: ${esc(n.id)}</div>
    <p style="font-size:12px;color:#d1d5db;">${esc(n.summary || "")}</p>
    <div class="card">
      <h3>SNA 三维图论中心性</h3>
      <div class="kv"><span class="k">Brandes 介数中心性 (桥梁度)</span><span class="v" style="color:#f59e0b;font-weight:700;">${(n.sna?.betweenness || 0).toFixed(4)}</span></div>
      <div class="kv"><span class="k">PageRank 权威传播值</span><span class="v" style="color:#38bdf8;">${(n.sna?.pagerank || 0).toFixed(4)}</span></div>
      <div class="kv"><span class="k">Burt 结构洞约束度 (越低越跨界)</span><span class="v">${(n.sna?.constraint || 0).toFixed(4)}</span></div>
      <div class="kv"><span class="k">度中心性 (Degree)</span><span class="v">${n.sna?.degree || 0} 条直接关联</span></div>
    </div>
    <div class="card"><h3>结构化属性</h3>${attrsHtml || '<div style="color:#6b7280">无</div>'}</div>
    <div class="card"><h3>关联情报链路 (${rels.length})</h3>${relsHtml}</div>
  `;
}

function renderInspectorEdge(e) {
  const sc = e.status === "Verified" ? "#10b981" : (e.status === "Inferred" ? "#f59e0b" : "#f43f5e");
  const pct = Math.round((e.confidence || 0) * 100);
  document.getElementById("inspectorBody").innerHTML = `
    <span class="tag" style="background:${sc}22;color:${sc};border:1px solid ${sc}66;">${esc(e.status)}</span>
    <span class="tag" style="background:rgba(245,158,11,0.18);color:#fbbf24;border:1px solid rgba(245,158,11,0.45);">Admiralty ${esc(e.admiralty || "F6")}</span>
    <span class="tag" style="background:#1f2937;color:#38bdf8;">${esc(e.intel_discipline || "OSINT")}</span>
    <span class="tag" style="background:#1f2937;color:#9ca3af;">${esc(e.f3ead_stage || "")} · P${esc(e.phase)}</span>
    <div class="card" style="margin-top:8px;">
      <h3>RDF-Star 知识三元组</h3>
      <div style="font-size:12.5px;line-height:1.8;">
        <div style="cursor:pointer;color:#38bdf8;" onclick="jumpToNode('${e.sNode.id}')"><strong>[S]</strong> ${e.sNode.label}</div>
        <div style="padding-left:12px;color:#f59e0b;"><strong>[P]</strong> ${e.predicate} (${e.label})</div>
        <div style="cursor:pointer;color:#38bdf8;" onclick="jumpToNode('${e.tNode.id}')"><strong>[O]</strong> ${e.tNode.label}</div>
      </div>
    </div>
    <div class="card">
      <h3>证据溯源与置信度</h3>
      <div class="kv"><span class="k">有效时间窗</span><span class="v">${e.time_window}</span></div>
      <div class="kv"><span class="k">情报学科</span><span class="v">${SCHEMA.intel_disciplines[e.intel_discipline] || e.intel_discipline}</span></div>
      <div class="kv"><span class="k">信源编号</span><span class="v">${e.provenance}</span></div>
      <div style="font-size:11.5px;color:#d1d5db;margin-top:6px;">${KG_DATA.sources[e.provenance] || e.provenance}</div>
      <div style="margin-top:9px;font-size:11.5px;display:flex;justify-content:space-between;">
        <span style="color:#9ca3af;">置信度评估</span><strong>${pct}%</strong>
      </div>
      <div class="bar-wrap"><div style="width:${pct}%;background:${sc};"></div></div>
    </div>
  `;
}

window.jumpToNode = function(id) {
  const n = nodeMap.get(id); if (!n) return;
  selectedNode = n; selectedEdge = null; centerOn(n); renderInspectorNode(n);
};

window.addEventListener("resize", resize);
initUI(); resize(); updateStats(); renderAlgoLab();
document.getElementById("tabOverview").classList.remove("active");
document.getElementById("tabAlgoLab").classList.add("active");
loop();
</script>
</body>
</html>
"""


def safe_json_for_script(obj):
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


# Enums not defined in the schema but observed across the corpus (audit 2026-12-25:
# the validator previously checked only class/predicate/confidence and let these
# fields through unvalidated).
VALID_STATUSES = {"Verified", "Disputed", "Inferred"}
VALID_GRANULARITIES = {"macro", "micro"}
VALID_NETWORK_SIDES = {"adversary"}
ADMIRALTY_RE = re.compile(r"^[A-F][1-6]$")


def validate_kg_boundary(schema, nodes, edges):
    """Boundary Discipline: Validate all external JSON data once at system entry."""
    valid_classes = set(schema["classes"].keys())
    valid_preds = set(schema["predicates"].keys())
    valid_stages = set(schema.get("f3ead_stages", {}).keys())
    valid_disciplines = set(schema.get("intel_disciplines", {}).keys())
    seen_nodes, seen_edges = set(), set()

    for n in nodes:
        nid = n.get("id")
        if not nid or nid in seen_nodes:
            raise ValueError(f"Invalid or duplicate node id: {nid}")
        if n.get("class") not in valid_classes:
            raise ValueError(f"Invalid class '{n.get('class')}' on node {nid}")
        cls_def = schema["classes"].get(n.get("class"), {})
        subtypes = cls_def.get("subtypes")
        if subtypes and n.get("subtype") is not None and n.get("subtype") not in subtypes:
            raise ValueError(f"Invalid subtype '{n.get('subtype')}' for class '{n.get('class')}' on node {nid}")
        if n.get("granularity") is not None and n.get("granularity") not in VALID_GRANULARITIES:
            raise ValueError(f"Invalid granularity '{n.get('granularity')}' on node {nid}")
        if n.get("f3ead_stage") is not None and n.get("f3ead_stage") not in valid_stages:
            raise ValueError(f"Invalid f3ead_stage '{n.get('f3ead_stage')}' on node {nid}")
        if n.get("network_side") is not None and n.get("network_side") not in VALID_NETWORK_SIDES:
            raise ValueError(f"Invalid network_side '{n.get('network_side')}' on node {nid}")
        seen_nodes.add(nid)

    for e in edges:
        eid = e.get("id")
        if not eid or eid in seen_edges:
            raise ValueError(f"Invalid or duplicate edge id: {eid}")
        if e.get("source") not in seen_nodes or e.get("target") not in seen_nodes:
            raise ValueError(f"Dangling edge detected: {eid}")
        if e.get("predicate") not in valid_preds:
            raise ValueError(f"Invalid predicate '{e.get('predicate')}' on edge {eid}")
        conf = e.get("confidence")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"Confidence out of [0, 1] on edge {eid}: {conf}")
        if e.get("status") is not None and e.get("status") not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{e.get('status')}' on edge {eid}")
        if e.get("granularity") is not None and e.get("granularity") not in VALID_GRANULARITIES:
            raise ValueError(f"Invalid granularity '{e.get('granularity')}' on edge {eid}")
        if e.get("intel_discipline") is not None and e.get("intel_discipline") not in valid_disciplines:
            raise ValueError(f"Invalid intel_discipline '{e.get('intel_discipline')}' on edge {eid}")
        if e.get("f3ead_stage") is not None and e.get("f3ead_stage") not in valid_stages:
            raise ValueError(f"Invalid f3ead_stage '{e.get('f3ead_stage')}' on edge {eid}")
        adm = e.get("admiralty")
        # GOV-R01: strict type + fullmatch ("C1\n" must NOT pass; $ alone allows it)
        if adm is not None and not (isinstance(adm, str) and ADMIRALTY_RE.fullmatch(adm)):
            raise ValueError(f"Invalid admiralty code on edge {eid}: {adm!r}")
        seen_edges.add(eid)


def main():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    meta_doc = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))

    all_nodes, all_edges = [], []
    for p in range(1, 7):
        p_file = DATA_DIR / f"phase{p}.json"
        if not p_file.exists():
            continue
        p_doc = json.loads(p_file.read_text(encoding="utf-8"))
        all_nodes.extend(p_doc.get("nodes", []))
        all_edges.extend(p_doc.get("edges", []))

    validate_kg_boundary(schema, all_nodes, all_edges)

    algo_engine.assign_admiralty_ratings(all_edges)
    algo_engine.compute_advanced_sna(all_nodes, all_edges)
    dst_result = algo_engine.run_graph_coupled_dst_vs_yager_bayes(all_nodes, all_edges, "CLM_PACER_IS_OBL")
    dst_trajectory = dst_result["trajectory"]
    popperian_ach = algo_engine.compute_turing_good_popperian_ach(all_nodes, all_edges)
    dark_network = algo_engine.analyze_dark_network_projection(all_nodes, all_edges)

    algo_payload = {
        "dst_trajectory": dst_trajectory,
        "excluded_double_count_edges": dst_result["excluded_double_count_edges"],
        "popperian_ach": popperian_ach,
        "dark_network": dark_network,
    }

    merged = {
        "meta": meta_doc["meta"],
        "phases": meta_doc["phases"],
        "sources": meta_doc["sources"],
        "nodes": all_nodes,
        "edges": all_edges,
    }

    html = (
        HTML_TEMPLATE
        .replace("__SCHEMA_JSON__", safe_json_for_script(schema))
        .replace("__DATA_JSON__", safe_json_for_script(merged))
        .replace("__ALGO_JSON__", safe_json_for_script(algo_payload))
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".tmp")
    tmp_html.write_text(html, encoding="utf-8", newline="\n")
    os.replace(tmp_html, OUTPUT_PATH)

    # Publish exports and the consistency manifest in the same build; any failure
    # raises before success is printed (stale manifest => verify_build_consistency fails).
    from export_standards import generate_exports, write_build_manifest  # noqa: E402
    exports = generate_exports(all_nodes, all_edges)
    write_build_manifest()

    print(f"[OK] Built ONSO v4.1 {OUTPUT_PATH} ({len(all_nodes)} nodes, {len(all_edges)} edges)")
    print(f"[OK] Synced exports ({exports['counts']['stix21']} STIX objects, {exports['counts']['turtle']} TTL lines, {exports['counts']['cypher']} Cypher MERGE ops)")
    pre_raid = [d for d in dst_trajectory if d["phase"] <= 3][-1]
    print(f"[Pre-Raid DST/Yager] excluded_meta={dst_result['excluded_double_count_edges']} | Yager=[{pre_raid['yager_bel']*100:.1f}%, {pre_raid['yager_pl']*100:.1f}%] Ign={pre_raid['yager_ign']*100:.1f}% K={pre_raid['conflict_K']} | Dempster=[{pre_raid['dempster_bel']*100:.1f}%, {pre_raid['dempster_pl']*100:.1f}%] | Bayes={pre_raid['bayes_posterior']*100:.1f}%")
    print("[Turing-Good Popperian ACH]")
    for c in popperian_ach[:2] + popperian_ach[-2:]:
        print(f"  - {c['label']}: {c['survival_score']}% ({c['decibans']:+.2f} dB, {c['verdict']})")
    cut = dark_network["comm_cut_test"]
    print(f"[Dark-Net Projection] {dark_network['subgraph_nodes']} nodes/{dark_network['subgraph_edges']} edges | Remove {cut['removed_bridge']}: OBL<->Atiyah path {cut['path_len_before']} -> {cut['path_len_after']} (severed={cut['severed']})")


if __name__ == "__main__":
    main()
