#!/usr/bin/env python3
"""256K DFlash2 benchmark on RTX 3050 6 GB with GSQ-RCO-IQ3_XXS + BF16 n-gram."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "engines/llama.cpp/build/bin/llama-server")
GSQ = "/nixcord/data/qwen4/models/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
DF2 = "/nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stop_server():
    subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    for i in range(20):
        if subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode != 0:
            break
        if i == 8:
            subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)
        time.sleep(0.5)


def gpu_mem():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()


def run_cfg(tag, extra):
    stop_server()
    cmd = [
        BIN, "-m", GSQ,
        "--host", "127.0.0.1", "--port", "8080",
        "--load-mode", "mmap", "--lazy-mode", "on", "--flash-attn", "on", "--no-warmup",
        "-t", "8", "-tb", "8", "-np", "1", "-ub", "128",
        "-ngl", "99", "-ncmoe", "41",
        "-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DF2, "-ngld", "99", "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--jinja", "--alias", "qwen4",
    ] + extra
    logf = open(f"/tmp/df2_{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    ready = False
    for _ in range(45):
        if proc.poll() is not None:
            print(f"[{tag}] DIED rc={proc.returncode}", flush=True)
            return {"error": f"died rc={proc.returncode}"}
        try:
            with OPENER.open("http://127.0.0.1:8080/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(1)
    if not ready:
        stop_server()
        return {"error": "timeout"}

    boot_s = round(time.monotonic() - t0, 1)
    vram = gpu_mem()
    print(f"[{tag}] READY {boot_s}s | VRAM: {vram}", flush=True)

    payload = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists with docstring. No extra chatter."}],
        "max_tokens": 32768,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    runs = []
    for i in (1, 2):
        req = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with OPENER.open(req, timeout=180) as r:
                j = json.loads(r.read().decode())
        except Exception as e:
            print(f"[{tag}] run{i} ERR: {e}", flush=True)
            runs.append({"run": i, "error": str(e)})
            break
        t = j.get("timings") or {}
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        acc = round(100.0 * da / dn, 1) if dn else None
        row = {
            "run": i,
            "pp_tps": round(t.get("prompt_per_second") or 0, 2),
            "tg_tps": round(t.get("predicted_per_second") or 0, 2),
            "draft_n": dn,
            "draft_n_accepted": da,
            "accept_pct": acc,
            "out": (j.get("usage") or {}).get("completion_tokens"),
        }
        runs.append(row)
        print(f"[{tag}] run{i}: pp={row['pp_tps']} tg={row['tg_tps']} tok/s accept={da}/{dn} ({acc}%) out={row['out']}", flush=True)
    stop_server()
    return {"boot_s": boot_s, "vram": vram, "runs": runs}


def main():
    configs = [
        ("df2_base", []),
        ("df2_mc384", ["--moe-cache-mib", "384", "--moe-prefetch-depth", "2"]),
        ("df2_mc512", ["--moe-cache-mib", "512", "--moe-prefetch-depth", "2"]),
    ]
    out = {}
    for tag, extra in configs:
        out[tag] = run_cfg(tag, extra)
    out_path = os.path.join(ROOT, "benchmarks/dflash2_256k_rtx3050.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== SAVED {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
