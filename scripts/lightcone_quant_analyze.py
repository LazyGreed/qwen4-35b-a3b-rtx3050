#!/usr/bin/env python3
"""L4 Lightcone-Quant: 40-Layer Perturbation-Amplification & PCIe-Traffic Mixed-Bit Analyzer.

Inspects Qwen4-35B-A3B GGUF MoE expert tensors (L00..L39), extracts scale-invariant
superblock scale distributions (excess kurtosis, P99/median outlier ratio, within-quant
normalized RMS), combines them with live per-layer MoE cache miss telemetry
(LLAMA_CENTURION_MOE_LAYERS=1), computes per-layer perturbation-amplification sensitivity
S[0..39], and outputs exact byte savings, projected PCIe mb/cyc reductions, extra cached
experts in 2,560-2,816 MiB VRAM, and llama-quantize --tensor-type recipes.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import gguf
import numpy as np

MODEL_PATH = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf"
PROFILE_LOG = "/tmp/l4_moe_profile_8091.log"
OUT_JSON = "/home/k/Projects/Qwen4/benchmarks/l4_lightcone_quant_plan.json"
OUT_TYPES_BAL = "/home/k/Projects/Qwen4/scripts/l4_balanced_tensor_types.txt"
OUT_TYPES_FAST = "/home/k/Projects/Qwen4/scripts/l4_fast_tensor_types.txt"

QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

TYPE_BYTES = {
    "IQ1_S": 50,
    "IQ1_M": 56,
    "IQ2_XXS": 66,
    "IQ2_XS": 74,
    "IQ2_S": 82,
    "IQ3_XXS": 98,
    "IQ3_S": 110,
    "Q4_K": 144,
}
BLOCKS_PER_TENSOR = (512 * 2048 * 256) // 256  # 1,048,576
N_EXPERTS = 256

# Empirical LLAMA_CENTURION_MOE_LAYERS=1 fallback (captured on Slim2, 291 cycles, 2528 MiB cache)
FALLBACK_TELEMETRY = {
    "cycles": 291,
    "total_mb_per_cyc": 86.65,
    "eff_bw_gbs": 6.03,
    "hit_pct": 84.99,
    "layers": {
        0: (98.13, 102, 74.11, 240), 1: (90.21, 449, 291.15, 155), 2: (92.51, 340, 236.41, 163),
        3: (82.39, 756, 714.66, 66), 4: (92.16, 359, 255.23, 129), 5: (90.63, 405, 262.62, 120),
        6: (84.37, 614, 532.45, 44), 7: (87.52, 501, 403.15, 70), 8: (81.70, 797, 753.41, 68),
        9: (84.25, 677, 544.77, 86), 10: (85.78, 596, 600.66, 56), 11: (85.67, 657, 528.68, 89),
        12: (86.59, 616, 514.94, 96), 13: (83.09, 789, 634.90, 99), 14: (80.22, 981, 820.05, 143),
        15: (85.72, 606, 610.73, 62), 16: (86.86, 570, 654.61, 70), 17: (80.98, 883, 889.90, 75),
        18: (95.44, 219, 165.96, 209), 19: (88.59, 431, 461.30, 33), 20: (86.95, 503, 648.40, 47),
        21: (81.61, 811, 817.34, 78), 22: (80.97, 863, 694.45, 113), 23: (83.01, 771, 644.51, 119),
        24: (87.29, 479, 452.80, 54), 25: (82.95, 703, 708.49, 74), 26: (87.03, 598, 574.64, 114),
        27: (83.25, 661, 573.21, 62), 28: (84.64, 618, 593.86, 71), 29: (81.78, 774, 731.67, 76),
        30: (82.86, 724, 684.41, 64), 31: (88.28, 444, 371.16, 63), 32: (83.43, 593, 736.62, 50),
        33: (82.51, 706, 910.08, 57), 34: (85.57, 597, 499.05, 90), 35: (75.50, 1092, 1168.78, 67),
        36: (80.95, 804, 923.34, 93), 37: (77.89, 946, 953.39, 72), 38: (86.24, 658, 776.23, 120),
        39: (74.48, 1343, 1731.21, 102),
    },
}


def parse_telemetry(log_path: str) -> dict:
    if not os.path.exists(log_path):
        return FALLBACK_TELEMETRY
    txt = Path(log_path).read_text(errors="ignore")
    cycles = FALLBACK_TELEMETRY["cycles"]
    mb_cyc = FALLBACK_TELEMETRY["total_mb_per_cyc"]
    eff_bw = FALLBACK_TELEMETRY["eff_bw_gbs"]
    hit_pct = FALLBACK_TELEMETRY["hit_pct"]
    for m in re.finditer(
        r"\[CENTURION_MOE\]\s+cycles=(\d+)\s+hit=([0-9.]+)%\s+miss/lyr=[0-9.]+\s+mb/cyc=([0-9.]+).*?eff_bw=([0-9.]+)GB/s",
        txt,
    ):
        cycles, hit_pct, mb_cyc, eff_bw = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
    layers = {}
    for m in re.finditer(
        r"\[CENTURION_MOE_LYR\]\s+il=(\d+)\s+hit=([0-9.]+)%\s+miss=(\d+)\s+mb=([0-9.]+)\s+slots=(\d+)",
        txt,
    ):
        layers[int(m.group(1))] = (float(m.group(2)), int(m.group(3)), float(m.group(4)), int(m.group(5)))
    if len(layers) < 40:
        return FALLBACK_TELEMETRY
    m_cyc = re.findall(r"\[CENTURION_MOE_LYR\]\s+===\s+cycle=(\d+)\s+===", txt)
    if m_cyc:
        cycles = int(m_cyc[-1])
    return {"cycles": cycles, "total_mb_per_cyc": mb_cyc, "eff_bw_gbs": eff_bw, "hit_pct": hit_pct, "layers": layers}


def extract_superblock_scales(tensor) -> np.ndarray:
    qname = tensor.tensor_type.name
    ts = TYPE_BYTES[qname]
    raw = np.asarray(tensor.data, dtype=np.uint8)
    n_blocks = raw.size // ts
    blocks = raw[: n_blocks * ts].reshape(n_blocks, ts)[::4]
    if qname == "IQ1_M":
        sc = blocks[:, 48:52].astype(np.uint16)
        u16 = (
            ((sc[:, 0] >> 4) & 0xF)
            | (((sc[:, 1] >> 4) & 0xF) << 4)
            | (((sc[:, 2] >> 4) & 0xF) << 8)
            | (((sc[:, 3] >> 4) & 0xF) << 12)
        )
        d = u16.view(np.float16).astype(np.float32)
    else:
        d = blocks[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    return np.abs(d[np.isfinite(d)])


def scale_stats(d: np.ndarray) -> tuple[float, float, float]:
    rms = float(np.sqrt(np.mean(d * d))) if d.size else 0.0
    mu = float(np.mean(d)) if d.size else 0.0
    sd = float(np.std(d)) if d.size else 1e-12
    kurt = float(np.mean(((d - mu) / max(sd, 1e-12)) ** 4) - 3.0) if d.size else 0.0
    med = float(np.median(d)) if d.size else 1e-12
    p99 = float(np.percentile(d, 99)) if d.size else 0.0
    return rms, kurt, p99 / max(med, 1e-12)


def layer_bytes(g_t: str, u_t: str, d_t: str) -> int:
    return (TYPE_BYTES[g_t] + TYPE_BYTES[u_t] + TYPE_BYTES[d_t]) * BLOCKS_PER_TENSOR


def main() -> None:
    telem = parse_telemetry(PROFILE_LOG)
    reader = gguf.GGUFReader(MODEL_PATH)

    tensors_by_layer: dict[int, dict[str, object]] = {}
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", t.name)
        if m:
            l, kind = int(m.group(1)), m.group(2)
            if l < 40:
                tensors_by_layer.setdefault(l, {})[kind] = t

    rows = []
    for l in range(40):
        td = tensors_by_layer[l]
        g_t, u_t, d_t = td["gate"].tensor_type.name, td["up"].tensor_type.name, td["down"].tensor_type.name
        cur_bytes = td["gate"].n_bytes + td["up"].n_bytes + td["down"].n_bytes

        d_rms, d_kurt, d_p99m = scale_stats(extract_superblock_scales(td["down"]))
        _, g_kurt, g_p99m = scale_stats(extract_superblock_scales(td["gate"]))
        _, u_kurt, u_p99m = scale_stats(extract_superblock_scales(td["up"]))

        hit_pct, misses, miss_mb, slots = telem["layers"][l]
        is_qsa = l in QSA_LAYERS

        # Scale-invariant perturbation-amplification components:
        # 1) Downstream residual lightcone depth: early layers propagate through (39-l) layers;
        #    L39 gets a +0.35 terminal-logit boost (feeds directly into output.weight).
        depth_factor = 1.0 + 0.55 * (((39 - l) / 39.0) ** 1.5) + (0.35 if l == 39 else 0.0)
        # 2) Architectural role: QSA full-attention blocks have higher global context leverage.
        arch_factor = 1.20 if is_qsa else 1.00
        # 3) Scale-invariant outlier heaviness from GGUF superblock scales (kurtosis + P99/median ratio).
        outlier_raw = (1.0 + 0.22 * math.log1p(max(0.0, d_kurt))) * (0.7 + 0.3 * (d_p99m / 2.0)) * (1.0 + 0.08 * math.log1p(max(0.0, 0.5 * (g_kurt + u_kurt))))

        rows.append({
            "layer": l,
            "role": "QSA" if is_qsa else "GDN",
            "cur_gate": g_t,
            "cur_up": u_t,
            "cur_down": d_t,
            "cur_mib": cur_bytes / (1024 * 1024),
            "cur_exp_kib": cur_bytes / N_EXPERTS / 1024.0,
            "d_kurt": round(d_kurt, 1),
            "d_p99_med": round(d_p99m, 2),
            "gu_kurt": round(0.5 * (g_kurt + u_kurt), 1),
            "hit_pct": hit_pct,
            "misses": misses,
            "miss_mb": miss_mb,
            "miss_mb_cyc": miss_mb / telem["cycles"],
            "slots": slots,
            "depth_factor": depth_factor,
            "arch_factor": arch_factor,
            "outlier_raw": outlier_raw,
        })

    mean_o = sum(r["outlier_raw"] for r in rows) / 40.0
    for r in rows:
        r["outlier_factor"] = r["outlier_raw"] / max(mean_o, 1e-12)
        r["S_raw"] = r["depth_factor"] * r["arch_factor"] * (0.6 + 0.4 * r["outlier_factor"])
    mean_s = sum(r["S_raw"] for r in rows) / 40.0
    for r in rows:
        r["S"] = r["S_raw"] / mean_s
        r["roi"] = r["miss_mb_cyc"] / max(r["S"], 1e-6)

    plans = {"L4-Balanced": {}, "L4-Fast": {}, "L4-Turbo": {}}
    for r in rows:
        l, S, is_qsa, dk = r["layer"], r["S"], (r["role"] == "QSA"), r["d_kurt"]

        # Plan A: L4-Balanced (Quality-first: eliminate IQ3_S PCIe bloat, protect early + QSA + extreme outlier down)
        if l <= 2:
            plans["L4-Balanced"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_S")
        elif l == 39:
            plans["L4-Balanced"][l] = ("IQ2_XS", "IQ2_XS", "IQ2_S")
        elif is_qsa:
            gu = "IQ2_XS" if S >= 1.15 else "IQ2_XXS"
            plans["L4-Balanced"][l] = (gu, gu, "IQ2_S")
        elif dk >= 100.0 or S >= 1.15:
            # High-outlier or high-S GDN layers (e.g. L06, L24, L29, L30, L34, L36): keep down at IQ2_S/IQ2_XS
            plans["L4-Balanced"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_S" if dk >= 120.0 else "IQ2_XS")
        elif S >= 0.88:
            plans["L4-Balanced"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_XS")
        else:
            # Low-S, low-outlier mid/late GDN layers: prime L4 compression targets
            plans["L4-Balanced"][l] = ("IQ1_M", "IQ1_M", "IQ2_XXS")

        # Plan B: L4-Fast (PCIe-first: target ~22-30% mb/cyc cut while protecting L00..02, QSA down, L39 down, extreme outlier down)
        if l <= 2:
            plans["L4-Fast"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_XS")
        elif l == 39:
            plans["L4-Fast"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_S")
        elif is_qsa:
            plans["L4-Fast"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_XS")
        elif dk >= 120.0:
            plans["L4-Fast"][l] = ("IQ1_M", "IQ1_M", "IQ2_XS")
        elif S >= 1.05:
            plans["L4-Fast"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_XXS")
        else:
            plans["L4-Fast"][l] = ("IQ1_M", "IQ1_M", "IQ2_XXS")

        # Plan C: L4-Turbo (Max VRAM cache + PCIe cut)
        if l <= 2 or l == 39:
            plans["L4-Turbo"][l] = ("IQ2_XXS", "IQ2_XXS", "IQ2_XS")
        elif is_qsa or dk >= 120.0:
            plans["L4-Turbo"][l] = ("IQ1_M", "IQ1_M", "IQ2_XXS")
        elif S >= 0.95:
            plans["L4-Turbo"][l] = ("IQ1_M", "IQ1_M", "IQ2_XXS")
        else:
            plans["L4-Turbo"][l] = ("IQ1_S", "IQ1_S", "IQ1_M")

    cur_total_mib = sum(r["cur_mib"] for r in rows)
    cur_avg_exp_mib = cur_total_mib / (40 * N_EXPERTS)
    cur_miss_mb_cyc = sum(r["miss_mb_cyc"] for r in rows)

    plan_summaries = {}
    for pname, alloc in plans.items():
        new_total_mib = 0.0
        new_miss_mb_cyc_1st = 0.0
        per_layer_delta = []
        for r in rows:
            l = r["layer"]
            g_t, u_t, d_t = alloc[l]
            nb = layer_bytes(g_t, u_t, d_t)
            n_mib = nb / (1024 * 1024)
            ratio = nb / (r["cur_mib"] * 1024 * 1024)
            n_miss_mb_cyc = r["miss_mb_cyc"] * ratio
            new_total_mib += n_mib
            new_miss_mb_cyc_1st += n_miss_mb_cyc
            per_layer_delta.append({
                "layer": l,
                "new_types": f"{g_t}/{u_t}/{d_t}",
                "new_mib": round(n_mib, 1),
                "save_mib": round(r["cur_mib"] - n_mib, 1),
                "save_miss_mb_cyc": round(r["miss_mb_cyc"] - n_miss_mb_cyc, 3),
            })

        new_avg_exp_mib = new_total_mib / (40 * N_EXPERTS)
        cur_exp_2560 = int(2560.0 / cur_avg_exp_mib)
        new_exp_2560 = int(2560.0 / new_avg_exp_mib)
        cur_exp_2816 = int(2816.0 / cur_avg_exp_mib)
        new_exp_2816 = int(2816.0 / new_avg_exp_mib)

        slot_gain_ratio = new_exp_2560 / cur_exp_2560
        second_order_miss_mult = (1.0 / slot_gain_ratio) ** 0.45
        new_miss_mb_cyc_2nd = new_miss_mb_cyc_1st * second_order_miss_mult

        delta_mb_1st = cur_miss_mb_cyc - new_miss_mb_cyc_1st
        delta_mb_2nd = cur_miss_mb_cyc - new_miss_mb_cyc_2nd
        saved_ms_cyc_1st = delta_mb_1st / telem["eff_bw_gbs"]
        saved_ms_cyc_2nd = delta_mb_2nd / telem["eff_bw_gbs"]

        base_cyc_ms = 45.0
        proj_tps_1st = 63.64 * (base_cyc_ms / (base_cyc_ms - saved_ms_cyc_1st))
        proj_tps_2nd = 63.64 * (base_cyc_ms / (base_cyc_ms - saved_ms_cyc_2nd))

        plan_summaries[pname] = {
            "total_moe_mib": round(new_total_mib, 1),
            "saved_moe_mib": round(cur_total_mib - new_total_mib, 1),
            "saved_moe_pct": round(100.0 * (cur_total_mib - new_total_mib) / cur_total_mib, 1),
            "avg_exp_kib": round(new_avg_exp_mib * 1024.0, 1),
            "cached_experts_2560": new_exp_2560,
            "extra_experts_2560": new_exp_2560 - cur_exp_2560,
            "cached_experts_2816": new_exp_2816,
            "extra_experts_2816": new_exp_2816 - cur_exp_2816,
            "miss_mb_cyc_1st": round(new_miss_mb_cyc_1st, 2),
            "miss_mb_cyc_1st_pct_cut": round(100.0 * delta_mb_1st / cur_miss_mb_cyc, 1),
            "miss_mb_cyc_2nd": round(new_miss_mb_cyc_2nd, 2),
            "miss_mb_cyc_2nd_pct_cut": round(100.0 * delta_mb_2nd / cur_miss_mb_cyc, 1),
            "saved_pcie_ms_cyc_1st": round(saved_ms_cyc_1st, 2),
            "saved_pcie_ms_cyc_2nd": round(saved_ms_cyc_2nd, 2),
            "proj_tps_1st": round(proj_tps_1st, 1),
            "proj_tps_2nd": round(proj_tps_2nd, 1),
            "per_layer": per_layer_delta,
        }

    for pname, fpath in [("L4-Balanced", OUT_TYPES_BAL), ("L4-Fast", OUT_TYPES_FAST)]:
        lines = []
        for l in range(40):
            g_t, u_t, d_t = plans[pname][l]
            lines.append(f"blk\\.{l}\\.ffn_gate_exps\\.weight={g_t.lower()}")
            lines.append(f"blk\\.{l}\\.ffn_up_exps\\.weight={u_t.lower()}")
            lines.append(f"blk\\.{l}\\.ffn_down_exps\\.weight={d_t.lower()}")
        Path(fpath).write_text("\n".join(lines) + "\n")

    out = {
        "model": MODEL_PATH,
        "telemetry": {
            "cycles": telem["cycles"],
            "total_mb_per_cyc": round(cur_miss_mb_cyc, 2),
            "eff_bw_gbs": telem["eff_bw_gbs"],
            "hit_pct": telem["hit_pct"],
            "cur_total_moe_mib": round(cur_total_mib, 1),
            "cur_avg_exp_kib": round(cur_avg_exp_mib * 1024.0, 1),
            "cur_cached_experts_2560": int(2560.0 / cur_avg_exp_mib),
            "cur_cached_experts_2816": int(2816.0 / cur_avg_exp_mib),
        },
        "layers": rows,
        "plans": plan_summaries,
    }
    Path(OUT_JSON).write_text(json.dumps(out, indent=2))

    print(f"=== BASELINE (Slim2, 40 MoE layers) ===")
    print(f"Total MoE weights: {cur_total_mib:.1f} MiB | Avg expert: {cur_avg_exp_mib*1024:.1f} KiB | "
          f"Experts in 2560/2816 MiB: {int(2560/cur_avg_exp_mib)} / {int(2816/cur_avg_exp_mib)}")
    print(f"Measured PCIe miss traffic ({telem['cycles']} cyc): {cur_miss_mb_cyc:.2f} MiB/cyc | Hit: {telem['hit_pct']:.2f}% | BW: {telem['eff_bw_gbs']:.2f} GB/s\n")

    print(f"{'Lyr':>3} {'Role':>4} {'Cur (g/u/d)':<23} {'MiB':>5} {'dKurt':>6} {'P99/M':>5} {'Hit%':>6} {'MB/c':>5} {'S[l]':>5} {'ROI':>5} | {'L4-Bal':<21} {'dMiB':>5} | {'L4-Fast':<21} {'dMiB':>5}")
    print("-" * 138)
    for i, r in enumerate(rows):
        b = plan_summaries["L4-Balanced"]["per_layer"][i]
        f = plan_summaries["L4-Fast"]["per_layer"][i]
        cur_s = f"{r['cur_gate']}/{r['cur_up']}/{r['cur_down']}"
        print(f"L{r['layer']:02d} {r['role']:>4} {cur_s:<23} {r['cur_mib']:5.0f} {r['d_kurt']:6.1f} {r['d_p99_med']:5.2f} "
              f"{r['hit_pct']:6.1f} {r['miss_mb_cyc']:5.2f} {r['S']:5.2f} {r['roi']:5.2f} | "
              f"{b['new_types']:<21} {-b['save_mib']:+5.0f} | {f['new_types']:<21} {-f['save_mib']:+5.0f}")

    print("\n=== PLAN PROJECTIONS ===")
    for pname, ps in plan_summaries.items():
        print(f"[{pname}] MoE={ps['total_moe_mib']} MiB (-{ps['saved_moe_mib']} MiB / -{ps['saved_moe_pct']}%) | "
              f"AvgExp={ps['avg_exp_kib']} KiB | +Experts(2560/2816): +{ps['extra_experts_2560']} / +{ps['extra_experts_2816']} | "
              f"PCIe: {ps['miss_mb_cyc_1st']} MiB/c (-{ps['miss_mb_cyc_1st_pct_cut']}% 1st) -> {ps['miss_mb_cyc_2nd']} MiB/c (-{ps['miss_mb_cyc_2nd_pct_cut']}% w/ cache) | "
              f"Proj TPS: {ps['proj_tps_1st']}–{ps['proj_tps_2nd']} tok/s (vs 63.64)")

if __name__ == "__main__":
    main()
