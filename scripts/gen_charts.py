#!/usr/bin/env python3
"""Generate publication-grade Distill.pub / Goodfire-style SVG figures from verified receipts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "docs" / "receipts" / "zako_dual_model_bench_20261211.json"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

data = json.loads(RECEIPT.read_text())
srv = data["openai_server_131k_hybrid"]

def get_tps(cfg_key, wl_name):
    for w in srv[cfg_key]["workloads"]:
        if w["workload"] == wl_name:
            return w["decode_tps"], w["ttft_s"]
    raise KeyError((cfg_key, wl_name))

# ---------------------------------------------------------------------------
# 1. hero-throughput.svg — Dual-Model Throughput Comparison (Cyber vs LAMQ)
# ---------------------------------------------------------------------------
workloads = [
    ("VERBATIM_EDIT", "Verbatim Code Edit"),
    ("TOOL_CALLING", "JSON SQL Tool Call"),
    ("RUST_1K", "Rust Lock-Free SPSC"),
]
series = [
    ("cyber_q4km", "Cyber-Q4_K_M (4-bit GGUF)", "#64748b"),
    ("lamq_sweetspot", "LAMQ sweetspot (rtr3/rtr4)", "#38bdf8"),
    ("lamq_turbo", "LAMQ turbo (rtr3/rtr4)", "#f43f5e"),
]

W, H = 880, 390
ml, mr, mt, mb = 175, 40, 86, 62
pw = W - ml - mr
max_tps = 45.0

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="zako dual-model throughput benchmark">',
    '<defs>',
    '  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
    '    <stop offset="0%" stop-color="#0b1020"/><stop offset="100%" stop-color="#111827"/>',
    '  </linearGradient>',
    '  <linearGradient id="turboGrad" x1="0" y1="0" x2="1" y2="0">',
    '    <stop offset="0%" stop-color="#f43f5e"/><stop offset="100%" stop-color="#fb7185"/>',
    '  </linearGradient>',
    '  <linearGradient id="sweetGrad" x1="0" y1="0" x2="1" y2="0">',
    '    <stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#38bdf8"/>',
    '  </linearGradient>',
    '</defs>',
    f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg)" stroke="#1f2937" stroke-width="1.5"/>',
    '<text x="32" y="38" fill="#f8fafc" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="18" font-weight="700">zako Dual-Model Decode Throughput — RTX 3050 6GB Laptop</text>',
    '<text x="32" y="59" fill="#94a3b8" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="12">131K INT4 KV · Hybrid DFlash2 · Strict Caps: &lt; 5 GiB VRAM · &lt; 10 GiB Combined RAM · 8/8 Pinned Cores</text>',
]

# Legend
lx = 32
for idx, (_, label, col) in enumerate(series):
    lines.append(f'<rect x="{lx}" y="70" width="11" height="11" rx="2.5" fill="{col}"/>')
    lines.append(f'<text x="{lx+17}" y="80" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" font-weight="500">{label}</text>')
    lx += 215 if idx == 0 else 210

# Gridlines
for tick in [0, 10, 20, 30, 40]:
    gx = ml + (tick / max_tps) * pw
    lines.append(f'<line x1="{gx:.1f}" y1="{mt+14}" x2="{gx:.1f}" y2="{H-mb}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>')
    lines.append(f'<text x="{gx:.1f}" y="{H-mb+18}" fill="#64748b" font-family="ui-monospace, monospace" font-size="11" text-anchor="middle">{tick} tok/s</text>')

group_h = 80
bar_h = 19
bar_gap = 5
y0 = mt + 24

for wi, (wkey, wlabel) in enumerate(workloads):
    gy = y0 + wi * group_h
    lines.append(f'<text x="{ml-14}" y="{gy+34}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="600" text-anchor="end">{wlabel}</text>')
    c_tps, _ = get_tps("cyber_q4km", wkey)
    for si, (skey, _, col) in enumerate(series):
        tps, ttft = get_tps(skey, wkey)
        bw = (tps / max_tps) * pw
        by = gy + si * (bar_h + bar_gap)
        fill = "url(#turboGrad)" if skey == "lamq_turbo" else ("url(#sweetGrad)" if skey == "lamq_sweetspot" else col)
        lines.append(f'<rect x="{ml}" y="{by}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{fill}"/>')
        mult = f" ({tps/c_tps:.2f}x)" if skey != "cyber_q4km" else ""
        lines.append(f'<text x="{ml + bw + 8:.1f}" y="{by + 13.5}" fill="#f1f5f9" font-family="ui-monospace, monospace" font-size="11.5" font-weight="600">{tps:.2f} tok/s{mult}</text>')

lines.append(f'<text x="32" y="{H-14}" fill="#64748b" font-family="ui-monospace, monospace" font-size="10.5">Source: docs/receipts/zako_dual_model_bench_20261211.json · Peak VRAM 4.85–4.90 GiB · Peak Total RSS 9.51–9.54 GiB</text>')
lines.append('</svg>')
(ASSETS / "hero-throughput.svg").write_text("\n".join(lines))

# ---------------------------------------------------------------------------
# 2. journey-timeline.svg — 180-Commit Throughput Evolution
# ---------------------------------------------------------------------------
milestones = [
    ("Commit #1\nDec 5", "llama.cpp\nbaseline", 5.7, "#64748b"),
    ("Era II\nDec 7", "Centurion\nDFlash2", 14.4, "#818cf8"),
    ("Era IV\nDec 11", "Hard-Cap\nCyber v2", 20.1, "#38bdf8"),
    ("Era V-a\nDec 11", "LAMQ GPU\nMapped NVMe", 31.8, "#f59e0b"),
    ("Era V-b\nDec 11", "zako LAMQ\nturbo + Grp", 41.1, "#f43f5e"),
]

W2, H2 = 880, 320
ml2, mr2, mt2, mb2 = 64, 48, 76, 72
pw2 = W2 - ml2 - mr2
ph2 = H2 - mt2 - mb2
max_y = 46.0

pts = []
for i, (_, _, val, _) in enumerate(milestones):
    px = ml2 + (i / (len(milestones) - 1)) * pw2
    py = mt2 + ph2 - (val / max_y) * ph2
    pts.append((px, py))

path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
area_d = path_d + f" L {pts[-1][0]:.1f},{mt2+ph2:.1f} L {pts[0][0]:.1f},{mt2+ph2:.1f} Z"

jlines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}" width="{W2}" height="{H2}" role="img" aria-label="180-commit throughput progression">',
    '<defs>',
    '  <linearGradient id="bg2" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0b1020"/><stop offset="100%" stop-color="#111827"/></linearGradient>',
    '  <linearGradient id="area2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f43f5e" stop-opacity="0.32"/><stop offset="100%" stop-color="#f43f5e" stop-opacity="0.02"/></linearGradient>',
    '  <linearGradient id="line2" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#64748b"/><stop offset="50%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#f43f5e"/></linearGradient>',
    '</defs>',
    f'<rect width="{W2}" height="{H2}" rx="14" fill="url(#bg2)" stroke="#1f2937" stroke-width="1.5"/>',
    '<text x="32" y="36" fill="#f8fafc" font-family="ui-sans-serif, system-ui, sans-serif" font-size="17" font-weight="700">180 Commits: From 5.7 tok/s to 41.1 tok/s on 6 GB VRAM</text>',
    '<text x="32" y="56" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">Seven-day systems engineering arc across 5 architectural eras (all Era IV–V points verified under &lt;5 GiB VRAM &amp; &lt;10 GiB RAM)</text>',
]

for tick in [0, 10, 20, 30, 40]:
    gy = mt2 + ph2 - (tick / max_y) * ph2
    jlines.append(f'<line x1="{ml2}" y1="{gy:.1f}" x2="{W2-mr2}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>')
    jlines.append(f'<text x="{ml2-10}" y="{gy+4:.1f}" fill="#64748b" font-family="ui-monospace, monospace" font-size="10.5" text-anchor="end">{tick}</text>')

jlines.append(f'<path d="{area_d}" fill="url(#area2)"/>')
jlines.append(f'<path d="{path_d}" fill="none" stroke="url(#line2)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

for (px, py), (date_lbl, era_lbl, val, col) in zip(pts, milestones):
    jlines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" stroke="#0b1020" stroke-width="2.5"/>')
    jlines.append(f'<text x="{px:.1f}" y="{py-14:.1f}" fill="#f8fafc" font-family="ui-monospace, monospace" font-size="12" font-weight="700" text-anchor="middle">{val:.1f} tok/s</text>')
    d0, d1 = date_lbl.split("\n")
    e0, e1 = era_lbl.split("\n")
    jlines.append(f'<text x="{px:.1f}" y="{mt2+ph2+18:.1f}" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11" font-weight="600" text-anchor="middle">{e0} {e1}</text>')
    jlines.append(f'<text x="{px:.1f}" y="{mt2+ph2+34:.1f}" fill="#64748b" font-family="ui-monospace, monospace" font-size="10" text-anchor="middle">{d0} · {d1}</text>')

jlines.append('</svg>')
(ASSETS / "journey-timeline.svg").write_text("\n".join(jlines))

# ---------------------------------------------------------------------------
# 3. memory-hierarchy.svg — 4-Tier Memory & GPU-Mapped NVMe Architecture
# ---------------------------------------------------------------------------
W3, H3 = 880, 350
mlines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W3} {H3}" width="{W3}" height="{H3}" role="img" aria-label="zako 4-tier memory hierarchy">',
    '<defs>',
    '  <linearGradient id="bg3" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0b1020"/><stop offset="100%" stop-color="#111827"/></linearGradient>',
    '  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/></marker>',
    '</defs>',
    f'<rect width="{W3}" height="{H3}" rx="14" fill="url(#bg3)" stroke="#1f2937" stroke-width="1.5"/>',
    '<text x="32" y="36" fill="#f8fafc" font-family="ui-sans-serif, system-ui, sans-serif" font-size="17" font-weight="700">zako 4-Tier Expert Memory &amp; Execution Architecture</text>',
    '<text x="32" y="56" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">10,240 MoE Experts (11.85 GiB LAMQ / 20 GiB Cyber) compressed into &lt;5 GiB VRAM + &lt;10 GiB Combined Host RAM</text>',
]

tiers = [
    ("TIER 1 · GDDR6 VRAM", "192 GB/s · Zero-Copy GPU", "1,426 Hot LAMQ Experts (1.62 GiB)\nDense s8tc + INT4 KV + QSA (3.22 GiB)\nPeak: 4,963 MiB (&lt; 5 GiB cap)", "#f43f5e", 32),
    ("TIER 2 · DDR5 UVA", "PCIe 4.0 x8 · GPU Direct Read", "~6,423 Warm Experts (7.30 GiB)\nPinned cudaHostAllocMapped\nZero CPU copy on GPU dispatch", "#38bdf8", 242),
    ("TIER 3 · 8-WAY CLOCK", "O_DIRECT NVMe -&gt; Mapped RAM", "772 MiB 4K-Aligned Clock Cache\nBatch-pinned hits + 8-thread pread()\nGPU reads mapped slots directly!", "#f59e0b", 452),
    ("TIER 4 · NVMe SSD", "Samsung PM9A1 · O_DIRECT", "2,391 Cold Experts (11.85 GiB file)\nBypasses Linux OS page cache\nZero swap · Zero RAM bloat", "#64748b", 662),
]

for title, bw_lbl, desc, col, x in tiers:
    mlines.append(f'<rect x="{x}" y="82" width="186" height="152" rx="10" fill="#131c31" stroke="{col}" stroke-width="1.8"/>')
    mlines.append(f'<rect x="{x}" y="82" width="186" height="28" rx="10" fill="{col}" fill-opacity="0.18"/>')
    mlines.append(f'<text x="{x+93}" y="100" fill="{col}" font-family="ui-monospace, monospace" font-size="11" font-weight="700" text-anchor="middle">{title}</text>')
    mlines.append(f'<text x="{x+93}" y="126" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11" font-weight="600" text-anchor="middle">{bw_lbl}</text>')
    for li, dl in enumerate(desc.split("\n")):
        mlines.append(f'<text x="{x+93}" y="{152 + li*20}" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="10.5" text-anchor="middle">{dl}</text>')

# Arrows between tiers
for ax in [218, 428, 638]:
    mlines.append(f'<line x1="{ax+22}" y1="158" x2="{ax+2}" y2="158" stroke="#38bdf8" stroke-width="2" marker-end="url(#arr)"/>')

# Bottom execution bar
mlines.append('<rect x="32" y="256" width="816" height="68" rx="10" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>')
mlines.append('<text x="50" y="280" fill="#38bdf8" font-family="ui-monospace, monospace" font-size="12" font-weight="700">SM_86 EXECUTION ENGINE (zako)</text>')
mlines.append('<text x="50" y="302" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">LAMQ Mode: 100% GPU Rotated Trellis (rtr3/rtr4 + FWHT) + Grouped B&gt;1 Kernels (1x PCIe read per unique eid) · Cyber Mode: Hybrid GPU + 8-Core AVX-VNNI Pool</text>')
mlines.append('</svg>')
(ASSETS / "memory-hierarchy.svg").write_text("\n".join(mlines))

print("Generated 3 SVGs in docs/assets/")
