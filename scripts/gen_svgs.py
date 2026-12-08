#!/usr/bin/env python3
"""Render the archived occupied-context sweep, preserving failed recall."""
import json
from pathlib import Path
from xml.etree import ElementTree

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "benchmarks/occupied_context_sweep.json").read_text())["depths"]
lines = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="326" viewBox="0 0 760 326" role="img" aria-labelledby="title desc">',
    '<title id="title">Archived occupied-context decode sweep</title>',
    '<desc id="desc">512 committed tokens per depth; 256K allocated. Needle failure at 192K; 128K flag lacks confirming excerpt.</desc>',
    '<rect x="0" y="0" width="760" height="326" rx="12" fill="#f7f8fa"/>',
    '<g font-family="system-ui, sans-serif" fill="#172334">',
    '<text x="28" y="32" font-size="19" font-weight="700">Decode rate at genuinely occupied context</text>',
    '<text x="28" y="53" font-size="12" fill="#526171">Pre-fix sweep · 512 generated tokens per point · 256K allocated</text>',
]
for i, row in enumerate(rows):
    y = 76 + i * 43
    tps = row["tg_tok_s"]
    verified = row["needle_pass"] and row["needle_expected"] in row["recalled_snippet"]
    if verified:
        status, color = "recall pass", "#286b8a"
    elif row["needle_pass"]:
        status, color = "flag only", "#9a6c28"
    else:
        status, color = "recall fail", "#ae4141"
    lines.extend([
        f'<text x="28" y="{y+16}" font-size="13">{row["target_depth"]}</text>',
        f'<rect x="91" y="{y}" width="{tps*10:.2f}" height="22" rx="3" fill="{color}"/>',
        f'<text x="{103+tps*10:.2f}" y="{y+16}" font-size="13" font-weight="600">{tps:.2f} TPS</text>',
        f'<text x="650" y="{y+16}" font-size="12" fill="{color}">{status}</text>',
    ])
lines.extend([
    '<text x="28" y="306" font-size="12" fill="#526171">Source: benchmarks/occupied_context_sweep.json · no archived 256K occupied point.</text>',
    '</g></svg>',
])
svg = "\n".join(lines) + "\n"
ElementTree.fromstring(svg)
(root / "docs/assets/occupied-context.svg").write_text(svg, encoding="utf-8")
