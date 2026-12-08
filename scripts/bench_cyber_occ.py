#!/usr/bin/env python3
"""
Frozen-contract benchmark suite for Qwen4-35B-A3B-Cyber-GGUF on RTX 3050 6GB (tintero).
- Context: 131,072 tokens; max generation: 16,384 tokens.
- Short edits (>=5 trials) + continuous generation
- Occupied context: 8K, 16K, 32K, 64K, 96K, and 112K+16K (=128K) with needle recall
- Telemetry: TPS, TTFT, VRAM, RssAnon/VmSwap/VmPin, SSD read_bytes, quality_check.py
"""
import argparse, hashlib, json, os, pathlib, re, signal, statistics, subprocess, sys, time, urllib.request

EDIT_PROMPT = (
    "Refactor the following Python async LRU cache + telemetry collector to fix race "
    "conditions on concurrent evictions, add bounded memory watermarks, expose Prometheus-"
    "compatible histogram buckets, and provide full pytest unit tests:\n\n"
    "```python\n"
    "import asyncio, time\n"
    "class AsyncCache:\n"
    "    def __init__(self, cap=128):\n"
    "        self.cap = cap\n"
    "        self.data = {}\n"
    "        self.ts = {}\n"
    "    async def get(self, k):\n"
    "        if k in self.data:\n"
    "            self.ts[k] = time.time()\n"
    "            return self.data[k]\n"
    "        return None\n"
    "    async def put(self, k, v):\n"
    "        if len(self.data) >= self.cap:\n"
    "            oldest = min(self.ts, key=self.ts.get)\n"
    "            del self.data[oldest]\n"
    "            del self.ts[oldest]\n"
    "        self.data[k] = v\n"
    "        self.ts[k] = time.time()\n"
    "```"
)

def find_tintero_pid():
    try:
        out = subprocess.check_output(["pgrep", "-x", "tintero"], text=True).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None

def read_telemetry(pid):
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    proc_mem = {}
    io_read = None
    if pid:
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                for k in ("RssAnon", "VmRSS", "VmSwap", "VmPin"):
                    if line.startswith(k + ":"):
                        proc_mem[k] = line.split(":", 1)[1].strip()
        except Exception:
            pass
        try:
            for line in pathlib.Path(f"/proc/{pid}/io").read_text().splitlines():
                if line.startswith("read_bytes:"):
                    io_read = int(line.split(":", 1)[1].strip())
        except Exception:
            pass
    return {"nvidia_smi": smi, "proc": proc_mem, "io_read_bytes": io_read}

def stream_chat(url, messages, max_tokens):
    payload = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(delta)
    dt = time.perf_counter() - t0
    txt = "".join(chunks)
    n_tok = usage.get("completion_tokens") or max(1, len(chunks))
    prompt_tok = usage.get("prompt_tokens")
    gen_dt = max(1e-6, dt - (ttft or 0.0))
    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": n_tok,
        "ttft_s": round(ttft or dt, 3),
        "total_s": round(dt, 3),
        "tps": round(n_tok / gen_dt, 2),
        "text": txt,
    }

def make_haystack(target_tokens, needle_key, needle_val):
    filler = "telemetry subsystem health nominal; pcie dma queue depth 4; qsa block index verified. "
    # ~16 tokens per sentence -> ~64 chars/sentence (~4 chars/tok)
    n_sents = max(10, (target_tokens * 4) // len(filler))
    mid = n_sents // 2
    parts = [filler] * mid + [f"\nCRITICAL_RECORD: {needle_key} = {needle_val}\n"] + [filler] * (n_sents - mid)
    return "".join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="benchmarks/cyber_q4km_verified.json")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--skip-occ", action="store_true")
    args = ap.parse_args()

    pid = find_tintero_pid()
    stream_chat(args.url, [{"role": "user", "content": "Say ok."}], 16)

    edits = []
    for i in range(args.trials):
        t_io0 = read_telemetry(pid).get("io_read_bytes") or 0
        r = stream_chat(args.url, [{"role": "user", "content": EDIT_PROMPT}], 512)
        t_io1 = read_telemetry(pid).get("io_read_bytes") or 0
        edits.append({
            "trial": i,
            "tps": r["tps"],
            "ttft_s": r["ttft_s"],
            "tokens": r["completion_tokens"],
            "ssd_read_mb": round((t_io1 - t_io0) / (1024 * 1024), 2),
            "ok": ("AsyncCache" in r["text"] and "asyncio" in r["text"]),
        })
        print(f"EDIT[{i}]: {r['tps']} tok/s, TTFT={r['ttft_s']}s, ok={edits[-1]['ok']}", flush=True)

    occ = []
    if not args.skip_occ:
        depths = [
            ("8K",   7600,   512,  "CYBER-8K-ALPHA"),
            ("16K",  15600,  512,  "CYBER-16K-BRAVO"),
            ("32K",  31800,  512,  "CYBER-32K-CHARLIE"),
            ("64K",  64200,  512,  "CYBER-64K-DELTA"),
            ("96K",  97000,  512,  "CYBER-96K-ECHO"),
            ("112K+16K", 113500, 16384, "CYBER-128K-FOXTROT"),
        ]
        for label, p_toks, gen_toks, val in depths:
            key = f"KEY_{label.replace('+', '_')}"
            hay = make_haystack(p_toks, key, val)
            prompt = f"{hay}\n\nReturn ONLY the exact value of {key}."
            t0_tel = read_telemetry(pid)
            r = stream_chat(args.url, [{"role": "user", "content": prompt}], gen_toks)
            t1_tel = read_telemetry(pid)
            io_mb = round(((t1_tel.get("io_read_bytes") or 0) - (t0_tel.get("io_read_bytes") or 0)) / (1024 * 1024), 2)
            rec = {
                "depth": label,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "ttft_s": r["ttft_s"],
                "tps": r["tps"],
                "needle_pass": (val in r["text"]),
                "ssd_read_mb": io_mb,
                "telemetry": t1_tel,
            }
            occ.append(rec)
            print(f"OCC[{label}]: prompt={r['prompt_tokens']} gen={r['completion_tokens']} tps={r['tps']} ttft={r['ttft_s']}s needle={rec['needle_pass']}", flush=True)

    qc = subprocess.run([sys.executable, "scripts/quality_check.py", "--url", args.url, "--no-thinking"], capture_output=True, text=True)
    qc_sum = {}
    for line in qc.stdout.splitlines():
        if line.strip().startswith("summary:"):
            qc_sum = json.loads(line.split("summary:", 1)[1].strip())

    out_obj = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "edit_trials": edits,
        "edit_tps_median": round(statistics.median([e["tps"] for e in edits]), 2),
        "occupied_sweep": occ,
        "quality_check": qc_sum,
        "telemetry": read_telemetry(pid),
    }
    pathlib.Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"SAVED {args.out}", flush=True)

if __name__ == "__main__":
    main()
