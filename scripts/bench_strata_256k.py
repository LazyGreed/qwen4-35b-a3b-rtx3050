#!/usr/bin/env python3
"""Head-to-head 256K (262144) benchmark of Strata Compact on RTX 3050 6 GB."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATA_DIR = "/nixcord/data/strata-share/strata/terminal/0.1.75.1"
STRATA_PY = os.path.join(STRATA_DIR, "python/bin/python3.12")
STRATA_SRV = os.path.join(STRATA_DIR, "serve/server.py")
BASE_CFG = "/nixcord/data/strata-share/strata/install/strata-qwen4-35b-a3b-compact.json"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stop_all():
    for name in ("llama-server", "strata-q4-lite"):
        subprocess.run(["pkill", "-9", "-x", name], stderr=subprocess.DEVNULL)
    time.sleep(1)


def gpu_mem():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()


def run_strata(kv):
    stop_all()
    cfg = json.load(open(BASE_CFG))
    cfg["exe"] = "/nixcord/data/strata-share/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-cuda-cuda13/strata-q4-lite"
    cfg["args"] = [
        "--model", "/nixcord/data/strata-models/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata",
        "--ple-gguf", "/nixcord/data/strata-models/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf",
        "--max-ctx", "262144",
        "--kv", kv,
    ]
    cfg["args_written"] = list(cfg["args"])
    cfg["log"] = f"/tmp/strata_256k_{kv}.log"
    cfg_path = f"/tmp/strata_256k_{kv}.json"
    json.dump(cfg, open(cfg_path, "w"), indent=2)

    logf = open(f"/tmp/strata_srv_{kv}.log", "w")
    proc = subprocess.Popen(
        [STRATA_PY, STRATA_SRV, "--engine", "strata", "--config", cfg_path, "--port", "8080"],
        cwd=STRATA_DIR, stdout=logf, stderr=subprocess.STDOUT,
    )
    t0 = time.monotonic()
    ready = False
    for _ in range(45):
        if proc.poll() is not None:
            print(f"[strata_{kv}] DIED rc={proc.returncode}", flush=True)
            return None
        for ep in ("/health", "/v1/models"):
            try:
                with OPENER.open(f"http://127.0.0.1:8080{ep}", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
        if ready:
            break
        time.sleep(1)
    if not ready:
        proc.terminate()
        stop_all()
        print(f"[strata_{kv}] TIMEOUT", flush=True)
        return None

    boot_s = round(time.monotonic() - t0, 1)
    vram = gpu_mem()
    print(f"[strata_{kv}] READY {boot_s}s | VRAM: {vram}", flush=True)

    payload = json.dumps({
        "model": "qwen4-35b-a3b-compact",
        "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists with docstring. No extra chatter."}],
        "max_tokens": 32768,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    runs = []
    for r in (1, 2):
        t_req = time.monotonic()
        req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        try:
            with OPENER.open(req, timeout=180) as resp:
                j = json.loads(resp.read().decode())
        except Exception as e:
            print(f"[strata_{kv}] run{r} ERR: {e}", flush=True)
            runs.append({"run": r, "error": str(e)})
            break
        dt = time.monotonic() - t_req
        t = j.get("timings") or {}
        u = j.get("usage") or {}
        out_tok = u.get("completion_tokens") or 0
        tg = round(t.get("predicted_per_second") or (out_tok / max(dt, 1e-6)), 2)
        pp = round(t.get("prompt_per_second") or 0, 2)
        row = {"run": r, "pp_tps": pp, "tg_tps": tg, "out": out_tok, "wall_s": round(dt, 2)}
        runs.append(row)
        print(f"[strata_{kv}] run{r}: pp={pp} tg={tg} tok/s out={out_tok} wall={dt:.2f}s", flush=True)

    suite_out = os.path.join(ROOT, f"benchmarks/suite_strata_compact_256k_{kv}.json")
    if runs and "error" not in runs[-1]:
        subprocess.run(
            [
                sys.executable, "-u", os.path.join(ROOT, "scripts/bench_suite.py"),
                "--thinking",
                "--suites", "bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k",
                "--out", suite_out,
            ],
            check=False,
        )
    proc.terminate()
    stop_all()
    return {"boot_s": boot_s, "vram": vram, "runs": runs}


def main():
    out = {}
    for kv in ("int4", "int8"):
        res = run_strata(kv)
        out[kv] = res
        if res and res.get("runs") and "error" not in res["runs"][-1]:
            break
    out_path = os.path.join(ROOT, "benchmarks/strata_256k_rtx3050.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"=== SAVED {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
