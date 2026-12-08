#!/usr/bin/env python3
"""Generate GitHub-native light + dark SVGs for Qwen4 documentation."""

from __future__ import annotations

from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
BADGES_DIR = ASSETS_DIR / "badges"

BADGES = [
    ("decode-128k.svg", "128K Decode", "63.64 / 85.18 tok/s", "#16A34A"),
    ("decode-256k.svg", "256K Tiered", "71.69 / 36.42@96K", "#2563EB"),
    ("vram.svg", "VRAM", "6 GB SM86", "#76B900"),
    ("quick-start.svg", "Quick Start", "3 Steps", "#0891B2"),
    ("quality.svg", "Quality", "6/6 PASS", "#7C3AED"),
]

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, monospace'

THEMES = {
    "dark": {
        "bg": "#0D1117",
        "surface": "#161B22",
        "border": "#30363D",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "hero": "#3FB950",
        "secondary": "#58A6FF",
        "baseline": "#484F58",
    },
    "light": {
        "bg": "#FFFFFF",
        "surface": "#F6F8FA",
        "border": "#D0D7DE",
        "text": "#1F2328",
        "muted": "#656D76",
        "hero": "#1A7F37",
        "secondary": "#0969DA",
        "baseline": "#8C959F",
    },
}

BENCHMARKS = [
    ("Baseline (UD-IQ3_XXS + MTP)", 6.42, "1.0×", "256K", "baseline"),
    ("Strata 0.1.75.1 Compact + MTP (rust_2k)", 16.60, "2.6×", "128K", "baseline"),
    ("256K Tiered KV @ 96K occ (Slim2 + DF2)", 36.42, "5.7×", "256K", "secondary"),
    ("256K Tiered KV @ 35K occ (Slim2 + DF2)", 39.52, "6.2×", "256K", "secondary"),
    ("128K DEV_MODE (Slim2, 14.4 GiB free)", 50.94, "7.9×", "128K", "hero"),
    ("128K Heretic-v2 cal + DF2 (rust_2k, 1.843)", 56.37, "8.8×", "128K", "hero"),
    ("128K Slim2 + MTP Q4_0 (rust_2k record)", 62.65, "9.8×", "128K", "hero"),
    ("128K Heretic-v2 cal + DF2 (code_edit, +5.35)", 70.54, "11.0×", "128K", "hero"),
    ("256K Tiered 16K KV + DF2 (code_edit)", 71.69, "11.2×", "256K", "secondary"),
    ("128K Slim2 + DF2 (VOCAB=32K peak)", 85.18, "13.3×", "128K", "hero"),
]


def render_benchmarks_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    header_y = 90
    top_rule_y = 100
    row_start_y = 112
    row_h = 36
    footer_y = row_start_y + len(BENCHMARKS) * row_h + 24
    w, h = 920, footer_y + 18

    # Geometry: dedicated fixed-x columns outside bar plot area (max_bar_x + 24px)
    label_x = 28
    bar_x = 356
    bar_max_w = 340
    scale_max = 100.0

    col_tps_x = 782      # left edge >= 746 (> 696 + 24 = 720)
    col_speed_x = 846    # left edge >= 810
    col_ctx_x = 894      # left edge >= 865

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="128K and 256K Decode Throughput on RTX 3050 Laptop 6 GB">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'  <text x="{label_x}" y="38" fill="{t["text"]}" font-family="{escape(SANS)}" font-size="16" font-weight="600">128K &amp; 256K Decode Throughput (tok/s)</text>',
        f'  <text x="{label_x}" y="58" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="12">RTX 3050 Laptop 6 GB · Qwen4-35B-A3B (Phase 3A/3B) · 62.65 rust_2k · 70.54 Heretic-v2 · 71.69 256K · 85.18 peak</text>',
        # Legend (top-right, zero overlap)
        f'  <rect x="616" y="28" width="10" height="10" rx="2" fill="{t["baseline"]}"/>',
        f'  <text x="631" y="37" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">Control / Base</text>',
        f'  <rect x="720" y="28" width="10" height="10" rx="2" fill="{t["secondary"]}"/>',
        f'  <text x="735" y="37" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">256K Tiered</text>',
        f'  <rect x="812" y="28" width="10" height="10" rx="2" fill="{t["hero"]}"/>',
        f'  <text x="827" y="37" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">128K</text>',
        # Column headers
        f'  <text x="{label_x}" y="{header_y}" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10" font-weight="600" letter-spacing="0.06em">CONFIGURATION</text>',
        f'  <text x="{col_tps_x}" y="{header_y}" text-anchor="end" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10" font-weight="600" letter-spacing="0.06em">TOK/S</text>',
        f'  <text x="{col_speed_x}" y="{header_y}" text-anchor="end" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10" font-weight="600" letter-spacing="0.06em">SPEEDUP</text>',
        f'  <text x="{col_ctx_x}" y="{header_y}" text-anchor="end" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10" font-weight="600" letter-spacing="0.06em">CTX</text>',
        f'  <line x1="{label_x}" y1="{top_rule_y}" x2="{col_ctx_x}" y2="{top_rule_y}" stroke="{t["border"]}" stroke-width="1"/>',
    ]

    # Subtle vertical gridlines in bar plot area
    for tick in (0, 20, 40, 60, 80, 100):
        gx = bar_x + (tick / scale_max) * bar_max_w
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{top_rule_y}" x2="{gx:.1f}" y2="{row_start_y + len(BENCHMARKS) * row_h}" stroke="{t["border"]}" stroke-width="1" stroke-opacity="0.55"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{header_y}" text-anchor="middle" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10">{tick}</text>'
        )

    for idx, (label, tps, speedup, ctx, color_key) in enumerate(BENCHMARKS):
        ry = row_start_y + idx * row_h
        is_peak = idx == len(BENCHMARKS) - 1
        bar_w = max(4.0, (tps / scale_max) * bar_max_w)
        bar_y = ry + 8
        text_y = ry + 22
        bar_color = t[color_key]

        if idx % 2 == 1:
            lines.append(
                f'  <rect x="{label_x - 4}" y="{ry}" width="{col_ctx_x - label_x + 8}" height="{row_h}" rx="4" fill="{t["surface"]}" fill-opacity="0.7"/>'
            )

        # Plot track background
        lines.append(
            f'  <rect x="{bar_x}" y="{bar_y}" width="{bar_max_w}" height="20" rx="4" fill="{t["surface"]}" stroke="{t["border"]}" stroke-width="1"/>'
        )
        # Value bar
        lines.append(
            f'  <rect x="{bar_x}" y="{bar_y}" width="{bar_w:.1f}" height="20" rx="4" fill="{bar_color}"/>'
        )

        label_weight = "600" if is_peak else "400"
        val_color = t["hero"] if is_peak else t["text"]
        val_weight = "700" if is_peak else "600"
        speed_color = t["hero"] if is_peak else t["muted"]

        lines.append(
            f'  <text x="{label_x}" y="{text_y}" fill="{t["text"]}" font-family="{escape(SANS)}" font-size="12" font-weight="{label_weight}">{escape(label)}</text>'
        )
        lines.append(
            f'  <text x="{col_tps_x}" y="{text_y}" text-anchor="end" fill="{val_color}" font-family="{escape(MONO)}" font-size="12" font-weight="{val_weight}" font-variant-numeric="tabular-nums">{tps:.2f}</text>'
        )
        lines.append(
            f'  <text x="{col_speed_x}" y="{text_y}" text-anchor="end" fill="{speed_color}" font-family="{escape(MONO)}" font-size="12" font-weight="{val_weight}" font-variant-numeric="tabular-nums">{escape(speedup)}</text>'
        )
        lines.append(
            f'  <text x="{col_ctx_x}" y="{text_y}" text-anchor="end" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="11">{escape(ctx)}</text>'
        )

    lines.append(
        f'  <text x="{label_x}" y="{footer_y}" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">Measured on NVIDIA RTX 3050 Laptop (6 GB VRAM) · 20 GB DDR5 · NVMe Gen4 · Committed output tokens only (commit 050ce5f)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_architecture_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 960, 340

    card_y = 74
    card_h = 242
    card_w = 248
    gap = 84
    x1 = 24
    x2 = x1 + card_w + gap  # 356
    x3 = x2 + card_w + gap  # 688

    # VRAM allocation segments (total 5826 MiB; Phase 3A/3B Slim2 mc2816 @ 256K tiered 16K QSA KV)
    vram_total = 5826
    vram_segments = [
        ("MoE Cache", "2,816 MiB", 2816, t["hero"], "1.0"),
        ("Dense + GDN", "1,079 MiB", 1079, t["secondary"], "1.0"),
        ("Output Q5_K", "333 MiB", 333, t["secondary"], "0.6"),
        ("DF2 / MTP Q4", "223 MiB", 223, t["hero"], "0.55"),
        ("Tiered KV 16K", "113 MiB", 113, t["text"], "0.45"),
        ("Stage + Free", "~1,262 MiB", 1262, t["baseline"], "0.45"),
    ]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="3-Tier Heterogeneous Memory Architecture">',
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'  <text x="24" y="36" fill="{t["text"]}" font-family="{escape(SANS)}" font-size="16" font-weight="600">3-Tier Heterogeneous Memory Architecture</text>',
        f'  <text x="24" y="54" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="12">Qwen4-35B-A3B (Phase 3A/3B) · 6 GB VRAM → 20 GB DDR5 → NVMe SSD (256K KV Spill + Engram)</text>',
    ]

    # Helper for tier card shell
    def add_card_shell(cx: int, eyebrow: str, title: str, accent: str) -> None:
        lines.append(
            f'  <rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="6" fill="{t["surface"]}" stroke="{t["border"]}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{cx + 14}" y="{card_y + 20}" fill="{accent}" font-family="{escape(MONO)}" font-size="10" font-weight="600" letter-spacing="0.06em">{escape(eyebrow)}</text>'
        )
        lines.append(
            f'  <text x="{cx + 14}" y="{card_y + 38}" fill="{t["text"]}" font-family="{escape(SANS)}" font-size="14" font-weight="600">{escape(title)}</text>'
        )
        lines.append(
            f'  <line x1="{cx + 14}" y1="{card_y + 47}" x2="{cx + card_w - 14}" y2="{card_y + 47}" stroke="{t["border"]}" stroke-width="1"/>'
        )

    # Card 1: 6 GB VRAM
    add_card_shell(x1, "TIER 1 · 6 GB VRAM", "VRAM · 5,826 MiB", t["hero"])
    bar_x = x1 + 14
    bar_y = card_y + 56
    bar_w = card_w - 28  # 220
    lines.append(
        f'  <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="12" rx="3" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
    )
    cur_x = float(bar_x)
    for idx, (seg_name, seg_val, seg_mib, seg_color, seg_op) in enumerate(vram_segments):
        seg_w = (seg_mib / vram_total) * bar_w
        if idx == len(vram_segments) - 1:
            seg_w = (bar_x + bar_w) - cur_x
        lines.append(
            f'  <rect x="{cur_x:.1f}" y="{bar_y}" width="{seg_w:.1f}" height="12" fill="{seg_color}" fill-opacity="{seg_op}"/>'
        )
        cur_x += seg_w

    # 6 breakdown rows
    row_y = card_y + 82
    for seg_name, seg_val, seg_mib, seg_color, seg_op in vram_segments:
        pct = (seg_mib / vram_total) * 100.0
        pct_str = f"({pct:.1f}%)" if seg_name != "Stage + Free" else ""
        lines.append(
            f'  <rect x="{bar_x}" y="{row_y - 8}" width="8" height="8" rx="2" fill="{seg_color}" fill-opacity="{seg_op}"/>'
        )
        lines.append(
            f'  <text x="{bar_x + 14}" y="{row_y}" fill="{t["text"]}" font-family="{escape(SANS)}" font-size="11">{escape(seg_name)}</text>'
        )
        right_label = f"{seg_val} {pct_str}".strip()
        lines.append(
            f'  <text x="{x1 + card_w - 14}" y="{row_y}" text-anchor="end" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10.5" font-variant-numeric="tabular-nums">{escape(right_label)}</text>'
        )
        row_y += 14

    lines.append(
        f'  <line x1="{bar_x}" y1="{card_y + 166}" x2="{x1 + card_w - 14}" y2="{card_y + 166}" stroke="{t["border"]}" stroke-width="1"/>'
    )
    bullets = [
        "• 41L Weighted ClassLRU + S3-FIFO",
        "• 90.93% MoE hit · up to 284.6 GB/s BW",
        "• Native MTP Q4_0 (62.65) / DF2 (71.69)",
        "• GPU k_stage/v_stage (36.4–39.5 t/s)",
    ]
    by = card_y + 182
    for b in bullets:
        lines.append(
            f'  <text x="{bar_x}" y="{by}" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">{escape(b)}</text>'
        )
        by += 15

    # Card 2: 20 GB DDR5
    add_card_shell(x2, "TIER 2 · 20 GB DDR5", "Host RAM · 20 GB", t["secondary"])
    c2_boxes = [
        ("9.61 GiB", "Routed experts (Slim2 / Heretic-v2)"),
        ("32 MiB ring", "Pinned staging + 4 MiB KV rows_host"),
        ("DEV_MODE=1", "14.4 GiB free · 1,152 MiB RssAnon"),
    ]
    box_y = card_y + 58
    for title_txt, desc_txt in c2_boxes:
        lines.append(
            f'  <rect x="{x2 + 14}" y="{box_y}" width="{card_w - 28}" height="50" rx="5" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x2 + 24}" y="{box_y + 20}" fill="{t["text"]}" font-family="{escape(MONO)}" font-size="12" font-weight="600">{escape(title_txt)}</text>'
        )
        lines.append(
            f'  <text x="{x2 + 24}" y="{box_y + 38}" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">{escape(desc_txt)}</text>'
        )
        box_y += 58

    # Card 3: NVMe SSD
    add_card_shell(x3, "TIER 3 · NVME SSD", "Cold Storage · Spill + Paging", t["muted"])
    c3_boxes = [
        ("38.15 GiB", "BF16 Engram (--lazy-mode on)"),
        ("256K KV Spill", "1.5 GiB @ 96K occ (36.42 tok/s)"),
        ("Zero RAM bloat", "16K resident + NVMe QSA spill"),
    ]
    box_y = card_y + 58
    for title_txt, desc_txt in c3_boxes:
        lines.append(
            f'  <rect x="{x3 + 14}" y="{box_y}" width="{card_w - 28}" height="50" rx="5" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x3 + 24}" y="{box_y + 20}" fill="{t["text"]}" font-family="{escape(MONO)}" font-size="12" font-weight="600">{escape(title_txt)}</text>'
        )
        lines.append(
            f'  <text x="{x3 + 24}" y="{box_y + 38}" fill="{t["muted"]}" font-family="{escape(SANS)}" font-size="11">{escape(desc_txt)}</text>'
        )
        box_y += 58

    # Connectors between tiers
    def add_connector(gx_start: int, top_lbl: str, bot_lbl: str) -> None:
        mid_x = gx_start + gap / 2
        ay = card_y + card_h / 2
        ax1 = gx_start + 12
        ax2 = gx_start + gap - 14
        lines.append(
            f'  <text x="{mid_x:.1f}" y="{ay - 12:.1f}" text-anchor="middle" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10">{escape(top_lbl)}</text>'
        )
        lines.append(
            f'  <line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" stroke="{t["secondary"]}" stroke-width="1.5"/>'
        )
        lines.append(
            f'  <polygon points="{ax2},{ay - 4:.1f} {ax2 + 7},{ay:.1f} {ax2},{ay + 4:.1f}" fill="{t["secondary"]}"/>'
        )
        lines.append(
            f'  <text x="{mid_x:.1f}" y="{ay + 20:.1f}" text-anchor="middle" fill="{t["muted"]}" font-family="{escape(MONO)}" font-size="10">{escape(bot_lbl)}</text>'
        )

    add_connector(x1 + card_w, "PCIe Gen4 x8", "H2D (-10.5%)")
    add_connector(x2 + card_w, "NVMe", "Page-In")

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _estimate_badge_text_width(text: str) -> int:
    """Estimate Verdana/sans 11px text width in px for flat-square badges."""
    w = 0.0
    for ch in text:
        if ch in " ilI.,:;!'|":
            w += 4.2
        elif ch in "fjrt/":
            w += 4.8
        elif ch in "mwMW@":
            w += 9.8
        elif ch.isupper():
            w += 7.8
        elif ch.isdigit():
            w += 7.0
        else:
            w += 6.5
    return int(round(w))


def render_badge_svg(label: str, value: str, color: str) -> str:
    """Render a Shields.io-style flat-square SVG badge (height 20px)."""
    pad = 14
    lw = _estimate_badge_text_width(label) + pad
    rw = _estimate_badge_text_width(value) + pad
    total_w = lw + rw
    h = 20
    lx = lw / 2.0
    rx = lw + rw / 2.0
    aria = escape(f"{label}: {value}")
    lbl_esc = escape(label)
    val_esc = escape(value)
    font = "Verdana,Geneva,DejaVu Sans,sans-serif"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{h}" '
        f'viewBox="0 0 {total_w} {h}" role="img" aria-label="{aria}">\n'
        f'  <title>{aria}</title>\n'
        f'  <g shape-rendering="crispEdges">\n'
        f'    <rect width="{lw}" height="{h}" fill="#555555"/>\n'
        f'    <rect x="{lw}" width="{rw}" height="{h}" fill="{escape(color)}"/>\n'
        f'  </g>\n'
        f'  <g fill="#ffffff" text-anchor="middle" font-family="{font}" '
        f'text-rendering="geometricPrecision" font-size="11">\n'
        f'    <text x="{lx:.1f}" y="14.5" fill="#010101" fill-opacity="0.3">{lbl_esc}</text>\n'
        f'    <text x="{lx:.1f}" y="13.5" fill="#ffffff">{lbl_esc}</text>\n'
        f'    <text x="{rx:.1f}" y="14.5" fill="#010101" fill-opacity="0.3">{val_esc}</text>\n'
        f'    <text x="{rx:.1f}" y="13.5" fill="#ffffff">{val_esc}</text>\n'
        f'  </g>\n'
        f'</svg>\n'
    )


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    BADGES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "benchmarks-dark.svg": render_benchmarks_svg("dark"),
        "benchmarks-light.svg": render_benchmarks_svg("light"),
        "architecture-dark.svg": render_architecture_svg("dark"),
        "architecture-light.svg": render_architecture_svg("light"),
    }
    for name, content in outputs.items():
        ET.fromstring(content)
        out_path = ASSETS_DIR / name
        out_path.write_text(content, encoding="utf-8")
        print(f"wrote {out_path.relative_to(ROOT)} ({len(content)} bytes)")

    for filename, label, value, color in BADGES:
        content = render_badge_svg(label, value, color)
        ET.fromstring(content)
        out_path = BADGES_DIR / filename
        out_path.write_text(content, encoding="utf-8")
        print(f"wrote {out_path.relative_to(ROOT)} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
