#!/usr/bin/env python3
"""Phase 0 Cycle-Level Profiler for Project Centurion (occupied 0.2K / 8K / 32K / 64K @ 128K ctx)."""
import json, os, re, signal, subprocess, time, urllib.request

ROOT = "/home/k/Projects/Qwen4"
BIN = f"{ROOT}/engines/llama.cpp/build/bin/llama-server"
MODEL = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
DF2_Q4 = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf"
OUT = f"{ROOT}/benchmarks/centurion_phase0_profile.json"
PORT = 8087
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OTD = r"selector_(predecessor|successor)\.weight=CPU"

BLOCK = """
def dijkstra_{i}(graph: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:
    import heapq
    dist = {{src: 0}}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 10**18):
            continue
        for v, w in graph.get(u, ()):
            nd = d + w
            if nd < dist.get(v, 10**18):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
"""

def make_prompt(reps):
    code = "".join(BLOCK.format(i=i) for i in range(reps))
    return (
        "Given the module below, write a clean, complete Python implementation of "
        "`shortest_path_with_parent(graph, src, dst)` with negative-edge checks, early exit, "
        "path reconstruction, and 4 unit tests:\n```python\n" + code + "\n```"
    )

def gpu_telemetry():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw,clocks.gr,clocks_throttle_reasons.active", "--format=csv,noheader"],
        text=True,
    ).strip()
    return out

def kill_all():
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    time.sleep(0.8)

def wait_ready(proc, timeout=45):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False

def req(prompt, max_tokens=360, seed=42):
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with OPENER.open(r, timeout=240) as resp:
        data = json.loads(resp.read())
    t = data.get("timings", {})
    return {
        "prompt_n": t.get("prompt_n"),
        "pp_tps": round(t.get("prompt_per_second", 0.0), 2),
        "tg_n": t.get("predicted_n"),
        "tg_tps": round(t.get("predicted_per_second", 0.0), 2),
        "draft_acc": t.get("draft_n_accepted", 0),
        "draft_n": t.get("draft_n", 0),
        "acc_pct": round(100.0 * t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 0)), 1),
        "wall_s": round(time.time() - t0, 2),
    }

# Each entry: (label, block_reps, max_tokens) -> ~0.2K, ~8K, ~32K, ~64K tokens
WORKLOADS = [
    ("ctx_0.2k", 1, 360),
    ("ctx_8k",   52, 360),
    ("ctx_32k",  210, 360),
    ("ctx_64k",  420, 280),
]

results = {}
for label, reps, max_tok in WORKLOADS:
    kill_all()
    log_path = f"/tmp/prof_{label}.log"
    cmd = [
        BIN, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--load-mode", "mmap", "--lazy-mode", "on", "--flash-attn", "on",
        "-t", "8", "-tb", "12", "-np", "1", "-b", "2048", "-ub", "256",
        "--jinja", "--alias", "qwen4", "-ngl", "99", "-ncmoe", "40", "-c", "131072",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DF2_Q4, "-ngld", "99", "-otd", OTD,
        "-ctkd", "q4_0", "-ctvd", "q4_0", "--spec-draft-n-ubatch", "128",
        "--spec-draft-p-min", "0.80", "--moe-cache-mib", "1792", "--no-warmup",
    ]
    env = dict(os.environ, LLAMA_CENTURION_PROFILE="1")
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        if not wait_ready(p):
            print(f"[{label}] FAILED boot")
            continue
        prompt = make_prompt(reps)
        # Warmup + measured run (same occupied context!)
        r_warm = req(prompt, max_tokens=max_tok, seed=42)
        g_tel = gpu_telemetry()
        r_meas = req(prompt, max_tokens=max_tok, seed=43)
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(timeout=8)
        log_txt = open(log_path).read()
        moe_lines = [l.strip() for l in log_txt.splitlines() if "[CENTURION_MOE]" in l]
        df2_lines = [l.strip() for l in log_txt.splitlines() if "[CENTURION_DF2]" in l]
        ml = re.findall(r"mean len =\s*([0-9.]+)", log_txt)
        mean_len = float(ml[-1]) if ml else 0.0
        ms_per_tok = 1000.0 / max(r_meas["tg_tps"], 1e-6)
        ms_per_cyc = ms_per_tok * mean_len if mean_len > 0 else 0.0
        last_moe = moe_lines[-1] if moe_lines else ""
        last_df2 = df2_lines[-1] if df2_lines else ""
        print(f"[{label}] tok={r_warm['prompt_n']} | pp={r_warm['pp_tps']} | warm_tg={r_meas['tg_tps']} tok/s | mean_len={mean_len:.2f} | cyc={ms_per_cyc:.1f}ms | gpu=({g_tel})")
        if last_moe: print(f"  {last_moe}")
        if last_df2: print(f"  {last_df2}")
        results[label] = {
            "prompt_tokens": r_warm["prompt_n"],
            "cold_run": r_warm,
            "warm_run": r_meas,
            "mean_len": mean_len,
            "ms_per_cycle": round(ms_per_cyc, 2),
            "gpu_telemetry": g_tel,
            "moe_profile": last_moe,
            "df2_profile": last_df2,
        }
    except Exception as e:
        print(f"[{label}] ERROR: {e}")
        results[label] = {"error": str(e)}
    finally:
        kill_all()
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

print(f"=== SAVED {OUT} ===")
