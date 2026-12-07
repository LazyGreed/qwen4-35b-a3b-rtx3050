#!/usr/bin/env python3
"""Project Centurion Phase 1+2 occupied-context & sustained-generation benchmark."""
import json, os, subprocess, time, urllib.request

BIN   = "/home/k/Projects/Qwen4/engines/llama.cpp/build/bin/llama-server"
MODEL = "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf"
DRAFT = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf"
OUT   = "/home/k/Projects/Qwen4/benchmarks/centurion_phase12_occupied.json"

def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw,clocks.sm",
         "--format=csv,noheader,nounits"], text=True
    ).strip()
    parts = [x.strip() for x in out.split(",")]
    return {
        "vram_used_mib": int(parts[0]), "vram_free_mib": int(parts[1]),
        "temp_c": float(parts[2]), "power_w": float(parts[3]), "sm_mhz": int(parts[4]),
    }

def mem_stats(pid):
    st = open(f"/proc/{pid}/status").read()
    def grab(k):
        for l in st.splitlines():
            if l.startswith(k + ":"):
                return int(l.split()[1]) / 1024.0
        return 0.0
    mi = open("/proc/meminfo").read()
    avail = 0.0
    for l in mi.splitlines():
        if l.startswith("MemAvailable:"):
            avail = int(l.split()[1]) / 1024.0
    return {"rss_anon_mib": round(grab("RssAnon"), 1), "rss_file_mib": round(grab("RssFile"), 1), "sys_avail_mib": round(avail, 1)}

def run_suite(name, load_mode, mc_base, port=8089):
    cmd = [
        BIN, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port),
        "--load-mode", load_mode, "--lazy-mode", "on", "--flash-attn", "on",
        "-t", "8", "-tb", "12", "-np", "1", "-b", "2048", "-ub", "256",
        "--jinja", "--alias", "qwen4", "-ngl", "99", "-ncmoe", "40",
        "-c", "131072", "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DRAFT, "-ngld", "99",
        "-otd", r"selector_(predecessor|successor)\.weight=CPU",
        "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--spec-draft-n-ubatch", "32", "--spec-draft-p-min", "0.00", "--spec-draft-n-max", "7",
        "--moe-cache-mib", str(mc_base), "--no-warmup"
    ]
    env = os.environ.copy()
    env["LLAMA_KV_DYNAMIC"] = "1"
    env["LLAMA_ECOSPEC"] = "1"
    env["LLAMA_DFLASH2_VOCAB"] = "32768"
    env["LLAMA_HYBRID_COPY"] = "1"
    log_path = f"/tmp/cent_occ_{name}.log"
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    res = {"name": name, "load_mode": load_mode, "mc_base": mc_base, "cases": {}}
    try:
        t0 = time.time()
        while time.time() - t0 < 40:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    break
            except Exception:
                if p.poll() is not None:
                    raise RuntimeError(f"server crashed rc={p.returncode}")
                time.sleep(0.2)
        def ask(prompt, max_tok, think=True, timeout=240):
            body = json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tok, "temperature": 0.0, "seed": 42,
                "chat_template_kwargs": {"enable_thinking": think}
            }).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            t = r.get("timings", {})
            m = r["choices"][0]["message"]
            txt = (m.get("content") or "") + (m.get("reasoning_content") or "")
            return {
                "prompt_n": t.get("prompt_n", 0),
                "pp_tps": round(t.get("prompt_per_second", 0.0), 2),
                "pred_n": t.get("predicted_n", 0),
                "tg_tps": round(t.get("predicted_per_second", 0.0), 2),
                "draft_acc": t.get("draft_n_accepted", 0),
                "draft_n": t.get("draft_n", 0),
                "gpu": gpu_stats(),
                "mem": mem_stats(p.pid),
            }, txt

        # Warmup
        ask("Write a Python function to merge k sorted linked lists using heapq.", 256)

        # 1. Sustained 4,096-token Rust systems implementation (0.2K prompt)
        p_4k = ("Write a complete, standalone, production-grade Rust crate implementing an in-memory B+Tree "
                "with range scans, split/merge rebalancing, WAL serialization, iterator API, and 20 thorough unit tests. "
                "Output the complete Rust source without skipping any methods.")
        r_4k, _ = ask(p_4k, 4096, think=False, timeout=240)
        res["cases"]["sustained_4k_rust"] = r_4k
        print(f"[{name}] sustained_4k_rust: n={r_4k['pred_n']} tg={r_4k['tg_tps']:.2f} t/s | T={r_4k['gpu']['temp_c']}C | VRAM_free={r_4k['gpu']['vram_free_mib']}MiB | avail={r_4k['mem']['sys_avail_mib']}MiB", flush=True)

        # 2. Occupied 8K context (~8,000 tokens) + 512-tok code generation
        filler = "pub fn handle_frame(hdr: u32, payload: &[u8]) -> Result<u64, &'static str> { if payload.len() < 8 { return Err(\"short\"); } Ok((hdr as u64) ^ (payload.len() as u64)) }\n"
        p_8k = "Analyze this Rust codebase:\n" + (filler * 165) + "\nKEY_8K = CENTURION-8K-OK\nNow write a complete Rust async TCP proxy server using tokio with graceful shutdown and state the KEY_8K value."
        r_8k, txt_8k = ask(p_8k, 512, think=False, timeout=180)
        r_8k["needle_ok"] = ("CENTURION-8K-OK" in txt_8k)
        res["cases"]["occupied_8k"] = r_8k
        print(f"[{name}] occupied_8k: pp_n={r_8k['prompt_n']} pp={r_8k['pp_tps']:.1f} | tg={r_8k['tg_tps']:.2f} t/s (n={r_8k['pred_n']}) | needle={r_8k['needle_ok']} | VRAM_free={r_8k['gpu']['vram_free_mib']}MiB", flush=True)

        # 3. Occupied 32K context (~32,000 tokens -> triggers 16K->32K->64K live rebalance!) + 512-tok code gen
        p_32k = "Analyze this large Rust codebase:\n" + (filler * 620) + "\nKEY_32K = CENTURION-32K-OK\n" + (filler * 40) + "\nWrite a Rust lock-free work-stealing deque with tests and include KEY_32K in a doc comment."
        r_32k, txt_32k = ask(p_32k, 512, think=False, timeout=240)
        r_32k["needle_ok"] = ("CENTURION-32K-OK" in txt_32k)
        res["cases"]["occupied_32k"] = r_32k
        print(f"[{name}] occupied_32k: pp_n={r_32k['prompt_n']} pp={r_32k['pp_tps']:.1f} | tg={r_32k['tg_tps']:.2f} t/s (n={r_32k['pred_n']}) | needle={r_32k['needle_ok']} | VRAM_free={r_32k['gpu']['vram_free_mib']}MiB", flush=True)
    finally:
        p.terminate()
        try: p.wait(timeout=5)
        except Exception: p.kill()
    return res

all_res = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "model": MODEL,
    "draft": DRAFT,
    "suites": [
        run_suite("centurion_dio_mc2432", "dio", 2432),
        run_suite("centurion_mmap_mc2112", "mmap", 2112),
    ]
}
with open(OUT, "w") as f:
    json.dump(all_res, f, indent=2)
print("SAVED:", OUT, flush=True)
