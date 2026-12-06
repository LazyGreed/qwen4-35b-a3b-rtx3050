#!/usr/bin/env python3
"""Clean uncontended 256K A/B speed + 6-suite quality runner for RTX 3050 6 GB."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "engines/llama.cpp/build/bin/llama-server")
GSQ = "/nixcord/data/qwen4/models/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
UD = "/nixcord/data/qwen4/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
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


def ram_avail_mb():
    for line in subprocess.check_output(["free", "-m"], text=True).splitlines():
        if line.startswith("Mem:"):
            return int(line.split()[6])
    return -1


def start_server(tag, model, extra_args):
    stop_server()
    cmd = [
        BIN, "-m", model,
        "--host", "127.0.0.1", "--port", "8080",
        "--load-mode", "mmap", "--lazy-mode", "on", "--flash-attn", "on", "--no-warmup",
        "-t", "8", "-tb", "8", "-np", "1", "-ub", "128",
        "-ngl", "99", "-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
        "--jinja", "--alias", "qwen4",
    ] + extra_args
    logf = open(f"/tmp/ab_{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    for _ in range(45):
        if proc.poll() is not None:
            print(f"[{tag}] DIED rc={proc.returncode}", flush=True)
            return None, None
        try:
            with OPENER.open("http://127.0.0.1:8080/health", timeout=2) as r:
                if r.status == 200:
                    dt = round(time.monotonic() - t0, 1)
                    vm, rm = gpu_mem(), ram_avail_mb()
                    print(f"[{tag}] READY in {dt}s | VRAM: {vm} | RAM_AVAIL: {rm} MiB", flush=True)
                    return proc, {"boot_s": dt, "vram": vm, "ram_avail_mb": rm}
        except Exception:
            pass
        time.sleep(1)
    proc.terminate()
    print(f"[{tag}] TIMEOUT", flush=True)
    return None, None


def speed_runs(tag, n=2):
    runs = []
    payload = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists with docstring. No extra chatter."}],
        "max_tokens": 32768,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    for i in range(1, n + 1):
        req = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with OPENER.open(req, timeout=180) as r:
                j = json.loads(r.read().decode())
        except Exception as e:
            print(f"[{tag}] run{i} FAILED: {e}", flush=True)
            runs.append({"run": i, "error": str(e)})
            break
        t = j.get("timings") or {}
        dn = t.get("draft_n") or 0
        da = t.get("draft_n_accepted") or 0
        acc = round(100.0 * da / dn, 1) if dn else None
        row = {
            "run": i,
            "pp_tps": round(t.get("prompt_per_second") or 0, 2),
            "tg_tps": round(t.get("predicted_per_second") or 0, 2),
            "draft_n": dn,
            "draft_n_accepted": da,
            "accept_pct": acc,
            "out_tokens": (j.get("usage") or {}).get("completion_tokens"),
        }
        runs.append(row)
        print(f"[{tag}] run{i}: pp={row['pp_tps']} tg={row['tg_tps']} tok/s accept={acc}% out={row['out_tokens']}", flush=True)
    return runs


def run_suite(tag, out_path):
    subprocess.run(
        [
            sys.executable, "-u", os.path.join(ROOT, "scripts/bench_suite.py"),
            "--suites", "bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k",
            "--out", out_path,
        ],
        check=False,
    )
    return json.load(open(out_path)) if os.path.exists(out_path) else None


def main():
    summary = {}
    mtp_base = ["-ncmoe", "41", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ctkd", "q4_0", "-ctvd", "q4_0"]
    configs = [
        ("gsq_256k_mtp_mc320", GSQ, mtp_base + ["--moe-cache-mib", "320", "--moe-prefetch-depth", "2"], True),
        ("gsq_256k_mtp_base", GSQ, mtp_base, False),
        ("ud_256k_mtp_base", UD, mtp_base, True),
    ]
    for tag, model, extra, do_suite in configs:
        proc, info = start_server(tag, model, extra)
        if proc is None:
            summary[tag] = {"error": "failed to boot"}
            continue
        try:
            runs = speed_runs(tag, n=2)
            suite_res = None
            if do_suite and runs and "error" not in runs[-1]:
                suite_res = run_suite(tag, os.path.join(ROOT, f"benchmarks/suite_{tag}.json"))
            summary[tag] = {"info": info, "speed": runs, "suite": suite_res}
        finally:
            stop_server()

    out_path = os.path.join(ROOT, "benchmarks/ab_gsq_vs_ud_256k.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== SAVED {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
