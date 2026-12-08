#!/usr/bin/env python3
"""
Occupied-Context Sustained Decode Sweep (16K -> 32K -> 64K -> 128K -> 192K -> 224K)
with incremental prefix reuse (cache_prompt: true), 512 committed tokens per depth,
50%-depth needle recall, and full VRAM / RSS / NVMe spill / Centurion telemetry.
"""
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

BIN = "/home/k/Projects/Qwen4/engines/llama.cpp/build/bin/llama-server"
MODEL = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf"
DRAFT = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf"
OUT = "/home/k/Projects/Qwen4/benchmarks/occupied_context_sweep.json"
SPILL_DIR = "/tmp/qsa_spill_occ"
LOG_PATH = "/tmp/qsa_occ_server_8091.log"
PORT = 8091

MOE_WEIGHTS = (
    "2.260,1.095,1.339,0.705,1.085,1.001,0.537,0.783,0.787,0.856,0.843,0.877,"
    "0.914,0.906,1.204,0.800,0.997,0.839,1.871,0.500,0.772,0.843,0.892,1.015,"
    "0.581,0.750,1.295,0.556,0.810,0.788,0.780,0.902,0.748,1.101,0.983,0.769,"
    "1.217,0.864,1.676,1.259,1.000"
)

DEPTHS = [
    ("16K",  16384),
    ("32K",  32768),
    ("64K",  65536),
    ("128K", 131072),
    ("192K", 196608),
    ("224K", 229376),
]

# Plant every needle at ~50% of its target depth WITHOUT mutating prior prefixes:
#   KEY_16K  at  8,192 (inside 0..16K)
#   KEY_32K  at 16,384 (right after 16K prefix -> 50% of 32K)
#   KEY_64K  at 32,768 (right after 32K prefix -> 50% of 64K)
#   KEY_128K at 65,536 (right after 64K prefix -> 50% of 128K)
#   KEY_192K at 98,304 (inside 64K..128K delta -> 50% of 192K)
#   KEY_224K at 114,688 (inside 64K..128K delta -> 50% of 224K)
NEEDLES = {
    "16K":  (8192,   "CENTURION-OCC-16K-DELTA79"),
    "32K":  (16500,  "CENTURION-OCC-32K-SIGMA42"),
    "64K":  (32900,  "CENTURION-OCC-64K-OMEGA88"),
    "128K": (65700,  "CENTURION-OCC-128K-QUASAR19"),
    "192K": (98304,  "CENTURION-OCC-192K-VORTEX63"),
    "224K": (114688, "CENTURION-OCC-224K-ZENITH51"),
}

SUBSYSTEMS = [
    "nvme_ring", "kv_pager", "qsa_indexer", "moe_lru", "pcie_dma", "raft_wal",
    "zstd_chunker", "io_uring_sq", "crc_verifier", "epoll_mux", "numa_alloc",
    "bloom_filter", "lsm_compact", "bcache_wb", "rdma_qp", "cuda_graph",
    "tensor_arena", "spec_verify", "dflash_head", "h2d_stream",
]
REGIONS = ["us-west-2a", "eu-central-1b", "ap-southeast-1c", "us-east-1d", "ap-northeast-1a"]
ACTIONS = [
    "flushed dirty segment", "rebalanced slab weights", "evicted cold page",
    "promoted hot expert", "compacted index epoch", "verified checksum frame",
    "throttled ingress queue", "rotated spill descriptor", "replayed wal tail",
    "migrated numa page", "coalesced scatter-gather", "recycled pinned buffer",
]
NOTES = [
    "tail latency stayed below SLA after adaptive batching kicked in",
    "observed transient PCIe backpressure during concurrent spill writeback",
    "prefetch hit ratio climbed once stride detector locked onto epoch delta",
    "zero-copy direct-IO path bypassed page cache and kept MemAvailable steady",
    "lock-free ring head wrapped cleanly across 64-byte cache-line boundary",
    "checksum verification caught zero bitflips across all 4KiB aligned blocks",
    "scheduler coalesced adjacent descriptors to minimize doorbell MMIO writes",
    "memory pressure monitor kept anonymous RSS bounded under strict watermark",
]


def make_entry(idx: int, rng: random.Random) -> str:
    """Generate a unique, non-repetitive synthetic technical log + code excerpt."""
    sub = SUBSYSTEMS[(idx * 7 + rng.randrange(len(SUBSYSTEMS))) % len(SUBSYSTEMS)]
    reg = REGIONS[(idx * 3 + rng.randrange(len(REGIONS))) % len(REGIONS)]
    act = ACTIONS[(idx * 5 + rng.randrange(len(ACTIONS))) % len(ACTIONS)]
    note = NOTES[(idx * 11 + rng.randrange(len(NOTES))) % len(NOTES)]
    h = hashlib.sha256(f"entry-{idx}-{rng.getrandbits(64)}".encode()).hexdigest()[:12]
    lat_us = rng.randint(14, 4890)
    bw_mbs = round(rng.uniform(320.0, 6840.0), 1)
    qdepth = rng.randint(1, 256)
    epoch = 10000 + idx * 17 + rng.randint(0, 15)
    mode = idx % 3
    if mode == 0:
        return (
            f"[LOG #{idx:05d} | {reg} | {sub} | hash={h}] "
            f"Epoch {epoch}: worker_{idx % 64:02d} {act} (qdepth={qdepth}, lat={lat_us}us, bw={bw_mbs}MB/s). "
            f"Diagnostic: {note}; next review scheduled at tick {epoch + rng.randint(50, 500)}.\n"
        )
    elif mode == 1:
        fn_name = f"process_{sub}_{idx:05d}"
        c1 = rng.randint(3, 97)
        c2 = rng.randint(101, 9999)
        return (
            f"// Module {sub} snippet #{idx:05d} (rev {h}, region {reg})\n"
            f"pub fn {fn_name}(slot: u64, flags: u32) -> u64 {{\n"
            f"    let mixed = slot.wrapping_mul({c1}).rotate_left({(idx % 29) + 1}) ^ ({c2}u64);\n"
            f"    mixed.wrapping_add((flags as u64) * {qdepth})\n"
            f"}}\n"
        )
    else:
        return (
            f"### Incident Note {idx:05d} ({sub}@{reg}, ref={h})\n"
            f"During soak window {epoch}, telemetry recorded {bw_mbs} MB/s sustained throughput "
            f"with p99={lat_us} us and queue depth {qdepth}. Operator {act}; {note}.\n"
        )


def gpu_stats():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [x.strip() for x in out.split(",")]
    return {
        "vram_used_mib": int(parts[0]),
        "vram_free_mib": int(parts[1]),
        "temp_c": float(parts[2]),
        "power_w": float(parts[3]),
        "sm_mhz": int(parts[4]),
    }


def rss_anon_mib(pid: int) -> float:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0


def spill_dir_mib() -> float:
    if not os.path.isdir(SPILL_DIR):
        return 0.0
    try:
        out = subprocess.check_output(["du", "-sm", SPILL_DIR], text=True).strip()
        return float(out.split()[0])
    except Exception:
        return 0.0


def tokenize(text: str) -> int:
    body = json.dumps({"content": text, "add_special": False}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    return len(resp.get("tokens", []))


def complete(prompt: str, n_predict: int = 512, timeout: int = 1200):
    body = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "cache_prompt": True,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def parse_centurion_logs(log_text: str):
    ctx_matches = re.findall(
        r"\[PERF_CTX_TGT\]\s+n=(\d+)\s+splits=(\d+)\s+async=([\d.]+)ms\s+sync=([\d.]+)ms\s+total=([\d.]+)ms",
        log_text,
    )
    moe_matches = re.findall(
        r"\[PERF_MOE\]\s+cycles=([\d.]+)\s+hit=([\d.]+)%\s+miss/lyr=([\d.]+)\s+mb/cyc=([\d.]+)\s+sync_wait=([\d.]+)ms\s+plan=([\d.]+)ms\s+upload_api=([\d.]+)ms\s+eff_bw=([\d.]+)GB/s",
        log_text,
    )
    ctx = None
    if ctx_matches:
        m = ctx_matches[-1]
        ctx = {
            "n": int(m[0]),
            "splits": int(m[1]),
            "async_ms": float(m[2]),
            "sync_ms": float(m[3]),
            "total_ms": float(m[4]),
        }
    moe = None
    if moe_matches:
        m = moe_matches[-1]
        moe = {
            "cycles": float(m[0]),
            "hit_pct": float(m[1]),
            "miss_per_lyr": float(m[2]),
            "mb_cyc": float(m[3]),
            "sync_wait_ms": float(m[4]),
            "plan_ms": float(m[5]),
            "upload_api_ms": float(m[6]),
            "eff_bw_gbs": float(m[7]),
        }
    return ctx, moe


def make_question_suffix(label: str) -> str:
    return (
        f"\n--- END OF ARCHIVE SEGMENT ({label}) ---\n"
        f"Instructions:\n"
        f"1. On Line 1, state the exact recorded value of KEY_{label} from the archive above in the exact format: KEY_{label} = <VALUE>\n"
        f"2. Starting on Line 2, write a detailed, production-grade Rust implementation and architectural breakdown "
        f"of a tiered NVMe+DRAM ring-buffer telemetry ingestion engine with CRC32C framing, lock-free backpressure, "
        f"and unit tests. Write complete, thorough code and analysis without stopping early."
        f"<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )


def main():
    resume = "--resume" in sys.argv
    t_global_start = time.time()
    max_budget_sec = 5400  # 90 min ceiling inside persistent PTY session

    # Prepare spill dir cleanly
    if os.path.exists(SPILL_DIR):
        shutil.rmtree(SPILL_DIR)
    os.makedirs(SPILL_DIR, exist_ok=True)

    cmd = [
        BIN,
        "-m", MODEL,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--load-mode", "dio",
        "--lazy-mode", "on",
        "-ngl", "99",
        "-ncmoe", "41",
        "--moe-cache-mib", "2816",
        "-c", "262144",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-fa", "on",
        "-np", "1",
        "-t", "8",
        "-tb", "12",
        "-b", "2048",
        "-ub", "256",
        "--spec-type", "draft-dflash2",
        "-md", DRAFT,
        "-ngld", "99",
        "-ctkd", "q4_0",
        "-ctvd", "q4_0",
        "--spec-draft-n-ubatch", "32",
        "--spec-draft-n-max", "7",
        "--spec-draft-p-min", "0.00",
        "--no-warmup",
    ]

    env = os.environ.copy()
    env["LLAMA_KV_RESIDENT"] = "16384"
    env["LLAMA_KV_SPILL_DIR"] = SPILL_DIR
    env["LLAMA_LIGHTCONE_MOE"] = "1"
    env["LLAMA_MOE_CACHE_WEIGHTS"] = MOE_WEIGHTS
    env["LLAMA_PERF_PROFILE"] = "1"
    env["LLAMA_ECOSPEC"] = "1"
    env["LLAMA_DFLASH2_VOCAB"] = "65536"
    env["LLAMA_HYBRID_COPY"] = "1"
    env["GGML_CUDA_GRAPH_MULTI_KEY"] = "1"

    print("Starting llama-server on port 8091...", flush=True)
    lf = open(LOG_PATH, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)

    if resume and os.path.exists(OUT):
        with open(OUT, "r") as f:
            report = json.load(f)
        done_labels = {r["target_depth"] for r in report.get("depths", [])}
        print(f"Resuming sweep; already recorded depths: {sorted(done_labels)}", flush=True)
    else:
        done_labels = set()
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": MODEL,
            "draft": DRAFT,
            "config": {
                "port": PORT,
                "n_ctx": 262144,
                "kv_resident": 16384,
                "kv_spill_dir": SPILL_DIR,
                "ncmoe": 41,
                "moe_cache_mib": 2816,
                "lightcone_moe": 1,
                "lightcone_moe_h2d": 0,
                "load_mode": "dio",
                "n_predict": 512,
            },
            "depths": [],
        }

    try:
        # Wait for health
        t0 = time.time()
        healthy = False
        while time.time() - t0 < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with rc={proc.returncode}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(0.5)
        if not healthy:
            raise RuntimeError("llama-server failed to become healthy within 120s")

        init_gpu = gpu_stats()
        print(
            f"Server healthy in {time.time() - t0:.1f}s | pid={proc.pid} | "
            f"VRAM={init_gpu['vram_used_mib']}MiB used / {init_gpu['vram_free_mib']}MiB free",
            flush=True,
        )

        # Incremental document builder
        rng = random.Random(20261208)
        prefix_chunks = [
            "<|im_start|>system\n"
            "You are a senior systems engineer analyzing a large distributed-storage telemetry and source archive. "
            "Always follow instructions directly and precisely.<|im_end|>\n"
            "<|im_start|>user\n"
            "Below is a chronological archive of numbered subsystem logs, incident notes, and Rust snippets.\n\n"
        ]
        cur_toks = tokenize(prefix_chunks[0])
        entry_idx = 0
        planted = set()

        # Sort needles by insertion token offset so they are planted in order
        sorted_needles = sorted(NEEDLES.items(), key=lambda kv: kv[1][0])

        for label, target_depth in DEPTHS:
            if label in done_labels:
                continue
            elapsed = time.time() - t_global_start
            remaining = max_budget_sec - elapsed
            if label == "224K" and remaining < 1200:
                print(
                    f"[{label}] Skipping 224K: only {remaining:.0f}s remaining (<1200s budget).",
                    flush=True,
                )
                break

            q_suffix = make_question_suffix(label)
            q_toks = tokenize(q_suffix)
            prefix_target = target_depth - q_toks

            # Grow prefix_chunks up to prefix_target, planting any needles whose offset we cross
            batch_buf = []
            while cur_toks < prefix_target:
                # Check if any needle should be planted at current token position
                for n_label, (n_pos, n_val) in sorted_needles:
                    if n_label not in planted and cur_toks >= n_pos:
                        needle_line = (
                            f"\n[CRITICAL ARCHIVE MARKER | DEPTH {n_label}] "
                            f"KEY_{n_label} = {n_val} "
                            f"(verified integrity checkpoint at offset ~{cur_toks} tokens)\n\n"
                        )
                        batch_buf.append(needle_line)
                        planted.add(n_label)
                        print(f"  Planted KEY_{n_label} at ~{cur_toks} tokens", flush=True)

                # Add a batch of entries and measure exact token count periodically
                rem_toks = prefix_target - cur_toks
                est_entries = max(1, min(80, rem_toks // 75))
                for _ in range(est_entries):
                    batch_buf.append(make_entry(entry_idx, rng))
                    entry_idx += 1

                chunk_str = "".join(batch_buf)
                chunk_toks = tokenize(chunk_str)
                prefix_chunks.append(chunk_str)
                cur_toks += chunk_toks
                batch_buf = []

            full_prompt = "".join(prefix_chunks) + q_suffix
            log_offset = os.path.getsize(LOG_PATH) if os.path.exists(LOG_PATH) else 0

            print(
                f"[{label}] Sending request: target={target_depth} est_toks={cur_toks + q_toks} "
                f"(elapsed={time.time() - t_global_start:.0f}s)...",
                flush=True,
            )
            req_t0 = time.time()
            resp = complete(full_prompt, n_predict=512, timeout=3600)
            req_wall = time.time() - req_t0

            timings = resp.get("timings", {})
            tokens_cached = timings.get("cache_n", resp.get("tokens_cached", 0))
            prompt_n = timings.get("prompt_n", 0)
            occupied_tokens = tokens_cached + prompt_n
            pp_tok_s = round(timings.get("prompt_per_second", 0.0), 2)
            gen_n = timings.get("predicted_n", 0)
            tg_tok_s = round(timings.get("predicted_per_second", 0.0), 2)
            draft_n = timings.get("draft_n", 0)
            draft_acc = timings.get("draft_n_accepted", 0)
            acc_pct = round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else 0.0
            cycles = max(1, gen_n - draft_acc)
            mean_len = round(gen_n / cycles, 2)

            content = resp.get("content", "")
            expected_val = NEEDLES[label][1]
            needle_pass = expected_val in content
            first_lines = " | ".join(
                [ln.strip() for ln in content.strip().splitlines()[:2] if ln.strip()]
            )[:160]

            g = gpu_stats()
            rss = rss_anon_mib(proc.pid)
            spill_mib = spill_dir_mib()

            lf.flush()
            with open(LOG_PATH, "r", errors="replace") as rf:
                rf.seek(log_offset)
                delta_log = rf.read()
            ctx_tel, moe_tel = parse_centurion_logs(delta_log)
            if ctx_tel is None or moe_tel is None:
                with open(LOG_PATH, "r", errors="replace") as rf:
                    full_log = rf.read()
                ctx_all, moe_all = parse_centurion_logs(full_log)
                ctx_tel = ctx_tel or ctx_all
                moe_tel = moe_tel or moe_all

            row = {
                "target_depth": label,
                "target_tokens": target_depth,
                "occupied_tokens": occupied_tokens,
                "tokens_cached": tokens_cached,
                "prompt_delta_n": prompt_n,
                "pp_tok_s": pp_tok_s,
                "generated_tokens": gen_n,
                "tg_tok_s": tg_tok_s,
                "draft_n": draft_n,
                "draft_acc": draft_acc,
                "acc_pct": acc_pct,
                "mean_len": mean_len,
                "needle_expected": expected_val,
                "needle_pass": needle_pass,
                "recalled_snippet": first_lines,
                "vram_used_mib": g["vram_used_mib"],
                "vram_free_mib": g["vram_free_mib"],
                "gpu_temp_c": g["temp_c"],
                "gpu_power_w": g["power_w"],
                "rss_anon_mib": rss,
                "nvme_spill_mib": spill_mib,
                "centurion_ctx_tgt": ctx_tel,
                "centurion_moe": moe_tel,
                "wall_sec": round(req_wall, 1),
            }
            report["depths"].append(row)

            # Flush JSON after EACH depth
            with open(OUT, "w") as f:
                json.dump(report, f, indent=2)

            print(
                f"[{label}] DONE in {req_wall:.1f}s | occ={occupied_tokens} (cached={tokens_cached} + delta={prompt_n}) | "
                f"pp={pp_tok_s:.1f} t/s | tg={tg_tok_s:.2f} t/s (n={gen_n}) | acc={acc_pct:.1f}% len={mean_len:.2f} | "
                f"needle={needle_pass} | VRAM={g['vram_used_mib']}/{g['vram_free_mib']}MiB | "
                f"RSS={rss}MiB | spill={spill_mib}MiB | ctx={ctx_tel} | moe={moe_tel}",
                flush=True,
            )

    finally:
        print("Stopping llama-server on port 8091...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
        lf.close()
        if os.path.exists(SPILL_DIR):
            shutil.rmtree(SPILL_DIR, ignore_errors=True)
        time.sleep(1.0)
        idle_gpu = gpu_stats()
        report["post_cleanup_gpu"] = idle_gpu
        with open(OUT, "w") as f:
            json.dump(report, f, indent=2)
        print(
            f"Cleanup complete | spill_dir_exists={os.path.exists(SPILL_DIR)} | "
            f"GPU idle VRAM={idle_gpu['vram_used_mib']}MiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
