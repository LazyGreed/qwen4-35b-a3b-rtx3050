#!/usr/bin/env python3
"""Sweep DFlash2 --spec-draft-n-max 5 vs 7 at 256K + thinking quality check."""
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


def start_df2(n_max):
    stop_server()
    cmd = [
        BIN, "-m", GSQ,
        "--host", "127.0.0.1", "--port", "8080",
        "--load-mode", "mmap", "--lazy-mode", "on", "--flash-attn", "on", "--no-warmup",
        "-t", "8", "-tb", "8", "-np", "1", "-ub", "128",
        "-ngl", "99", "-ncmoe", "41",
        "-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
        "--spec-type", "draft-dflash2", "-md", DF2, "-ngld", "99", "-ctkd", "q4_0", "-ctvd", "q4_0",
        "--spec-draft-n-max", str(n_max),
        "--moe-cache-mib", "512",
        "--jinja", "--alias", "qwen4",
    ]
    logf = open(f"/tmp/df2_nmax{n_max}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(45):
        if proc.poll() is not None:
            return None
        try:
            with OPENER.open("http://127.0.0.1:8080/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(1)
    stop_server()
    return None


def probe_speed(n_max):
    payload = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists with docstring. No extra chatter."}],
        "max_tokens": 32768,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    runs = []
    for i in (1, 2):
        req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        try:
            with OPENER.open(req, timeout=120) as r:
                j = json.loads(r.read().decode())
        except Exception as e:
            print(f"[n_max={n_max}] run{i} ERR: {e}", flush=True)
            runs.append({"run": i, "error": str(e)})
            break
        t = j.get("timings") or {}
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        acc = round(100.0 * da / dn, 1) if dn else None
        row = {"run": i, "pp_tps": round(t.get("prompt_per_second") or 0, 2), "tg_tps": round(t.get("predicted_per_second") or 0, 2), "accept_pct": acc, "out": (j.get("usage") or {}).get("completion_tokens")}
        runs.append(row)
        print(f"[n_max={n_max}] run{i}: pp={row['pp_tps']} tg={row['tg_tps']} tok/s accept={da}/{dn} ({acc}%)", flush=True)
    return runs


out = {}
for n_max in (5, 7):
    p = start_df2(n_max)
    if p is None:
        out[f"n_max_{n_max}"] = {"error": "failed"}
        continue
    try:
        out[f"n_max_{n_max}"] = {"runs": probe_speed(n_max)}
        if n_max == 5:
            subprocess.run([sys.executable, "-u", os.path.join(ROOT, "scripts/bench_suite.py"), "--thinking", "--suites", "bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k", "--out", os.path.join(ROOT, "benchmarks/suite_gsq_256k_df2_thinking.json")], check=False)
    finally:
        stop_server()

with open(os.path.join(ROOT, "benchmarks/dflash2_depths.json"), "w") as f:
    json.dump(out, f, indent=2)
print("=== SAVED benchmarks/dflash2_depths.json ===", flush=True)
