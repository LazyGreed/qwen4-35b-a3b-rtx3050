#!/usr/bin/env python3
"""128K (131072) TPS optimization sweep on RTX 3050 6 GB (GSQ-RCO-IQ2_S + DFlash2 Q8_0)."""
import json, os, signal, subprocess, time, urllib.request

ROOT = "/home/k/Projects/Qwen4"
BIN = f"{ROOT}/engines/llama.cpp/build/bin/llama-server"
MODEL_IQ2S = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
MODEL_IQ3 = "/nixcord/data/qwen4/models/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
NGRAM = "/nixcord/data/qwen4/models/GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
DFLASH2 = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
OUT = f"{ROOT}/benchmarks/tps_128k_rtx3050.json"
PORT = 8087
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CODE_CHUNK = """
def dijkstra(graph: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:
    import heapq
    dist = {src: 0}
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
EDIT_PROMPT = (
    "Refactor this function to support early exit at `dst`, negative-weight validation "
    "raising ValueError, and return `(cost, path)`:\n```python\n"
    + CODE_CHUNK
    + "\n```\nOutput only the updated Python code."
)
LONG_PROMPT = (
    "Review the following Python code and implement `shortest_path_with_parent(graph, src, dst)` "
    "returning `(cost, path)` plus 2 unit tests:\n```python\n"
    + (CODE_CHUNK * 12)
    + "\n```"
)

def kill_all():
    for name in ("llama-server", "strata-q4-lite"):
        subprocess.run(["pkill", "-9", "-x", name], stderr=subprocess.DEVNULL)
    time.sleep(1.0)

def drop_ngram():
    for f in (NGRAM,):
        try:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception:
            pass

def vram():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()

def wait_ready(proc, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True, time.time() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.time() - t0

def req(prompt, max_tokens=220, seed=42):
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
    with OPENER.open(r, timeout=75) as resp:
        data = json.loads(resp.read())
    t = data.get("timings", {})
    return {
        "pp_n": t.get("prompt_n"),
        "pp_tps": round(t.get("prompt_per_second", 0.0), 2),
        "tg_tps": round(t.get("predicted_per_second", 0.0), 2),
        "tg_n": t.get("predicted_n"),
        "acc_pct": round(100.0 * t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 0)), 1),
        "draft": f"{t.get('draft_n_accepted',0)}/{t.get('draft_n',0)}",
        "wall_s": round(time.time() - t0, 2),
    }

def base_cmd(model):
    return [
        BIN, "-m", model, "--host", "127.0.0.1", "--port", str(PORT),
        "--load-mode", "mmap", "--lazy-mode", "on", "--flash-attn", "on",
        "-t", "8", "-tb", "12", "-np", "1",
        "--jinja", "--alias", "qwen4",
        "-ngl", "99", "-c", "131072",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DFLASH2, "-ngld", "99",
        "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--spec-draft-p-min", "0.80", "--no-warmup",
    ]

CONFIGS = [
    # 1. Dynamic MoE cache scaling (all experts in RAM, big GPU hot-cache)
    ("iq2s_128k_mc768_ub256", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "768"]),
    ("iq2s_128k_mc1024_ub256", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "1024"]),
    # 2. Big prefill ubatch (-ub 512) + big MoE cache (512 MiB)
    ("iq2s_128k_mc512_ub512", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "512", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "512"]),
    # 3. Hybrid CPU/GPU miss split (--moe-cache-cpu-share) with 768 MiB cache
    ("iq2s_128k_mc768_ub256_share50", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "768", "--moe-cache-cpu-share", "0.50"]),
    ("iq2s_128k_mc768_ub256_share85", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "768", "--moe-cache-cpu-share", "0.85"]),
    # 4. Static MoE layers pinned in VRAM (-ncmoe 37 = 3 full layers in VRAM + 256 MiB cache)
    ("iq2s_128k_ncmoe37_mc256_ub256", base_cmd(MODEL_IQ2S) + ["-ncmoe", "37", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "256"]),
    # 5. Wider DFlash2 block (n_max=5) with big 768 MiB cache
    ("iq2s_128k_mc768_ub256_nmax5", base_cmd(MODEL_IQ2S) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "768", "--spec-draft-n-max", "5"]),
    # 6. Higher-accuracy IQ3_XXS (99.6% recovery) at 128K with 768 MiB cache + ub256!
    ("iq3xxs_128k_mc768_ub256", base_cmd(MODEL_IQ3) + ["-ncmoe", "40", "-b", "2048", "-ub", "256", "--spec-draft-n-ubatch", "128", "--moe-cache-mib", "768"]),
]

results = {}
for name, cmd in CONFIGS:
    kill_all()
    drop_ngram()
    with open(f"/tmp/{name}.log", "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ok, boot_s = wait_ready(p)
        if not ok:
            print(f"[{name}] FAILED boot ({boot_s:.1f}s)")
            results[name] = {"error": "boot_failed"}
            continue
        v = vram()
        print(f"[{name}] READY {boot_s:.1f}s | VRAM: {v}")
        r1 = req(EDIT_PROMPT, 220, 42)
        print(f"  edit1 (cold): pp={r1['pp_tps']} tg={r1['tg_tps']} acc={r1['acc_pct']}% ({r1['draft']})")
        r2 = req(EDIT_PROMPT, 220, 43)
        print(f"  edit2 (warm): pp={r2['pp_tps']} tg={r2['tg_tps']} acc={r2['acc_pct']}% ({r2['draft']})")
        r3 = req(LONG_PROMPT, 180, 42)
        print(f"  long (1.8Kt): pp={r3['pp_tps']} tg={r3['tg_tps']} acc={r3['acc_pct']}% ({r3['draft']})")
        results[name] = {"boot_s": round(boot_s, 1), "vram": v, "edit1": r1, "edit2": r2, "long_code": r3}
    except Exception as e:
        print(f"[{name}] ERROR: {e}")
        results[name] = {"error": str(e)}
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            p.wait(timeout=6)
        except Exception:
            pass
        kill_all()
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

print(f"=== SAVED {OUT} ===")
