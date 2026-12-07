#!/usr/bin/env python3
"""Measure RAM footprint vs TPS under cgroup v2 caps (MemoryMax) & --load-mode dio on 128k-iq2s-dflash2."""
import json, os, signal, subprocess, time, urllib.request

ROOT = "/home/k/Projects/Qwen4"
BIN = f"{ROOT}/engines/llama.cpp/build/bin/llama-server"
MODEL = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
NGRAM = "/nixcord/data/qwen4/models/GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
DF2_Q4 = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf"
OUT = f"{ROOT}/benchmarks/ram_cap_128k_rtx3050.json"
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
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    time.sleep(1.0)

def drop_files():
    for f in (NGRAM,):
        try:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception:
            pass

def sys_mem():
    lines = subprocess.check_output(["free", "-m"], text=True).splitlines()
    m = lines[1].split()
    s = lines[2].split()
    # used, free, buff/cache, available, swap_used
    return {
        "sys_used_mib": int(m[2]),
        "sys_free_mib": int(m[3]),
        "sys_cache_mib": int(m[5]),
        "sys_avail_mib": int(m[6]),
        "swap_used_mib": int(s[2]),
    }

def proc_rss_mib():
    try:
        pid = subprocess.check_output(["pgrep", "-x", "llama-server"], text=True).splitlines()[0]
        out = {}
        for line in open(f"/proc/{pid}/status"):
            for k in ("VmRSS:", "RssAnon:", "RssFile:", "VmSwap:"):
                if line.startswith(k):
                    out[k[:-1]] = round(int(line.split()[1]) / 1024, 1)
        return out
    except Exception:
        return None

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
    with OPENER.open(r, timeout=90) as resp:
        data = json.loads(resp.read())
    t = data.get("timings", {})
    return {
        "pp_tps": round(t.get("prompt_per_second", 0.0), 2),
        "tg_tps": round(t.get("predicted_per_second", 0.0), 2),
        "acc_pct": round(100.0 * t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 0)), 1),
        "wall_s": round(time.time() - t0, 2),
    }

def llama_cmd(load_mode="mmap"):
    return [
        BIN, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--load-mode", load_mode, "--lazy-mode", "on", "--flash-attn", "on",
        "-t", "8", "-tb", "12", "-np", "1", "-b", "2048", "-ub", "256",
        "--jinja", "--alias", "qwen4",
        "-ngl", "99", "-ncmoe", "40", "-c", "131072",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DF2_Q4, "-ngld", "99",
        "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--spec-draft-n-ubatch", "128",
        "--spec-draft-p-min", "0.80",
        "--moe-cache-mib", "1792",
        "--no-warmup",
    ]

CONFIGS = [
    ("unbounded_mmap", llama_cmd("mmap")),
    ("cgroup_12g", ["systemd-run", "--user", "--scope", "-p", "MemoryHigh=11G", "-p", "MemoryMax=12G", "--"] + llama_cmd("mmap")),
    ("load_mode_dio", llama_cmd("dio")),
]

results = {}
for name, cmd in CONFIGS:
    kill_all()
    drop_files()
    mem_before = sys_mem()
    log_path = f"/tmp/ram_{name}.log"
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ok, boot_s = wait_ready(p)
        if not ok:
            print(f"[{name}] FAILED boot ({boot_s:.1f}s)")
            results[name] = {"error": "boot_failed"}
            continue
        # Check if O_DIRECT MoE streaming triggered in log
        log_txt = open(log_path).read()
        odirect_line = next((l for l in log_txt.splitlines() if "direct" in l.lower() or "dio" in l.lower() or "moe cache" in l.lower()), "")
        r1 = req(EDIT_PROMPT, 220, 42)
        r2 = req(EDIT_PROMPT, 220, 43)
        r3 = req(LONG_PROMPT, 180, 42)
        rss = proc_rss_mib()
        mem_after = sys_mem()
        print(f"[{name}] boot={boot_s:.1f}s | RSS={rss}M | sys_avail={mem_after['sys_avail_mib']}M (cache={mem_after['sys_cache_mib']}M, swap={mem_after['swap_used_mib']}M)")
        print(f"  edit1={r1['tg_tps']} edit2={r2['tg_tps']} long_tg={r3['tg_tps']} long_pp={r3['pp_tps']} acc={r2['acc_pct']}%")
        if odirect_line:
            print(f"  log: {odirect_line[:120]}")
        results[name] = {
            "boot_s": round(boot_s, 1),
            "rss_mib": rss,
            "mem_before": mem_before,
            "mem_after": mem_after,
            "edit1": r1, "edit2": r2, "long_code": r3,
            "odirect_log": odirect_line[:200],
        }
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
