#!/usr/bin/env python3
"""Streaming benchmark for an OpenAI-compatible llama-server endpoint.

Measures TTFT, prompt processing and decode speed while sampling host
resources (VRAM, RSS, NVMe, swap, temperature) from /proc and nvidia-smi.
Stdlib only.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SAMPLE_INTERVAL = 0.5


def read_kv(path, sep=None):
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split(sep) if sep else line.split()
            if len(parts) >= 2:
                out[parts[0].rstrip(":")] = parts[1]
    return out


def diskstats():
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if p[2].startswith("nvme") and "p" not in p[2]:
                out[p[2]] = (int(p[5]) * 512, int(p[9]) * 512)  # sectors read/written
    return out


def nvidia():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            v = [x.strip() for x in r.stdout.strip().split(",")]
            return {"vram_mib": float(v[0]), "gpu_util": float(v[1]),
                    "gpu_temp": float(v[2]), "gpu_watt": float(v[3])}
    except Exception:
        pass
    return {}


def swap_devices():
    """Used MiB per swap device.

    With zram at a higher priority than the disk swapfile, this is what tells
    compressed RAM apart from pages that actually reached the NVMe.
    """
    out = {}
    try:
        with open("/proc/swaps") as f:
            next(f)
            for line in f:
                p = line.split()
                out[p[0]] = int(p[3]) / 1024
    except OSError:
        pass
    return out


def psi_memory():
    """Memory pressure stall information: avg10 of some/full, and totals."""
    out = {}
    try:
        with open("/proc/pressure/memory") as f:
            for line in f:
                p = line.split()
                fields = dict(x.split("=") for x in p[1:])
                out[p[0]] = {"avg10": float(fields["avg10"]),
                             "total": int(fields["total"])}
    except OSError:
        pass
    return out


class Sampler(threading.Thread):
    def __init__(self, server_pid):
        super().__init__(daemon=True)
        self.server_pid = server_pid
        self.stop = threading.Event()
        self.samples = []

    def run(self):
        t0 = time.time()
        while True:
            mem = read_kv("/proc/meminfo")
            vm = read_kv("/proc/vmstat")
            d = diskstats()
            s = {
                "t": time.time() - t0,
                "ram_avail_mib": int(mem["MemAvailable"]) / 1024,
                "ram_cached_mib": int(mem["Cached"]) / 1024,
                "swap_used_mib": (int(mem["SwapTotal"]) - int(mem["SwapFree"])) / 1024,
                "pswpin_pages": int(vm.get("pswpin", 0)),
                "pswpout_pages": int(vm.get("pswpout", 0)),
                "majflt": int(vm.get("pgmajfault", 0)),
                "nvme_read_mib": sum(v[0] for v in d.values()) / 2**20,
                "nvme_write_mib": sum(v[1] for v in d.values()) / 2**20,
            }
            sw = swap_devices()
            s["swap_zram_mib"] = sum(v for k, v in sw.items() if "zram" in k)
            s["swap_disk_mib"] = sum(v for k, v in sw.items() if "zram" not in k)
            psi = psi_memory()
            for lvl in ("some", "full"):
                if lvl in psi:
                    s[f"psi_{lvl}_avg10"] = psi[lvl]["avg10"]
                    s[f"psi_{lvl}_total_us"] = psi[lvl]["total"]
            if self.server_pid and os.path.exists(f"/proc/{self.server_pid}/status"):
                st = read_kv(f"/proc/{self.server_pid}/status")
                s["server_rss_mib"] = int(st.get("VmRSS", 0)) / 1024
                s["server_peak_rss_mib"] = int(st.get("VmHWM", 0)) / 1024
                s["server_swap_mib"] = int(st.get("VmSwap", 0)) / 1024
            s.update(nvidia())
            self.samples.append(s)
            if self.stop.wait(SAMPLE_INTERVAL):
                break

    def summary(self):
        if not self.samples:
            return {}
        keys = [k for k in self.samples[0] if k != "t"]
        out = {}
        for k in keys:
            vals = [s[k] for s in self.samples if k in s]
            if not vals:
                continue
            if k in ("vram_mib", "server_rss_mib", "server_peak_rss_mib", "ram_avail_mib",
                     "swap_used_mib", "swap_zram_mib", "swap_disk_mib", "server_swap_mib",
                     "psi_some_avg10", "psi_full_avg10", "gpu_temp", "gpu_watt", "gpu_util"):
                out[k + "_max"] = round(max(vals), 1)
                out[k + "_min"] = round(min(vals), 1)
            elif k in ("nvme_read_mib", "nvme_write_mib", "pswpin_pages", "pswpout_pages", "majflt",
                       "psi_some_total_us", "psi_full_total_us"):
                out[k] = round(vals[-1] - vals[0], 1)
        return out


def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def server_cmdline(pid):
    if not pid or not os.path.exists(f"/proc/{pid}/cmdline"):
        return ""
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return " ".join(a.decode() for a in f.read().split(b"\0") if a)


_tokenize_fallback_logged = False


def tokenize(base, text):
    """Exact tokens from /tokenize, or placeholder tokens if it is absent."""
    global _tokenize_fallback_logged
    try:
        return post_json(base + "/tokenize", {"content": text})["tokens"]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    except urllib.error.URLError:
        pass
    if not _tokenize_fallback_logged:
        print("[/tokenize unavailable] using approximate token count (chars/4)",
              file=sys.stderr, flush=True)
        _tokenize_fallback_logged = True
    return [0] * max(1, len(text) // 4)


def stream_chat(base, payload):
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    chunks = 0
    text = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
            for ch in j.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    chunks += 1
                    text.append(piece)
    total = time.time() - t0
    return {"ttft_s": ttft, "total_s": total, "chunks": chunks,
            "usage": usage, "timings": timings, "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--prompt", default="Write a short Python function that merges two sorted lists.")
    ap.add_argument("--context", type=int, default=0,
                    help="pad the prompt with filler until it is about this many tokens")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    prompt = args.prompt
    if args.context:
        filler = ("The quick brown fox jumps over the lazy dog while the county "
                  "clerk records every invoice in a ledger that nobody reads. ")
        target = int(args.context * 0.85) - args.max_tokens
        body = prompt + "\n\nReference material:\n"
        n = len(tokenize(base, body))
        filler_tokens = len(tokenize(base, filler))
        while n + filler_tokens < target:
            body += filler
            n += filler_tokens
        prompt = body
    n_prompt = len(tokenize(base, prompt))

    results = []
    for i in range(args.runs):
        sampler = Sampler(args.server_pid)
        sampler.start()
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if args.no_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        r = stream_chat(base, payload)
        time.sleep(1)
        sampler.stop.set()
        sampler.join()
        r.update(sampler.summary())
        r["prompt_tokens"] = n_prompt
        r["label"] = args.label
        r["max_tokens"] = args.max_tokens
        r["thinking"] = not args.no_thinking
        r["server_cmdline"] = server_cmdline(args.server_pid)
        if r["usage"]:
            gen = r["usage"].get("completion_tokens", r["chunks"])
        else:
            gen = r["chunks"]
        timings = r.get("timings") or {}
        # the first token arrives at ttft, so only gen-1 tokens took the rest
        if timings.get("predicted_per_second"):
            r["decode_tps"] = round(timings["predicted_per_second"], 2)
        elif r["ttft_s"] and gen > 1:
            r["decode_tps"] = round((gen - 1) / (r["total_s"] - r["ttft_s"]), 2)
        else:
            r["decode_tps"] = None
        # prefill speed must not count KV prefix cache hits
        cached = timings.get("cache_n") or 0
        mostly_cached = cached >= 0.5 * max(n_prompt, 1)
        if mostly_cached:
            r["pp_tps"] = None
            r["pp_cached_tokens"] = cached
        elif timings.get("prompt_per_second"):
            r["pp_tps"] = round(timings["prompt_per_second"], 1)
            r["pp_cached_tokens"] = timings.get("cache_n", 0)
        elif r["ttft_s"]:
            r["pp_tps"] = round(max(n_prompt - cached, 1) / r["ttft_s"], 1)
            r["pp_cached_tokens"] = cached
        else:
            r["pp_tps"] = None
        results.append(r)
        ttft = f"{r['ttft_s']:.2f}s" if r["ttft_s"] is not None else "n/a"
        print(f"[{args.label or 'run'}] ctx={n_prompt} tok  ttft={ttft}  "
              f"pp={r['pp_tps'] or 'cached'} t/s  decode={r['decode_tps']} t/s  total={r['total_s']:.1f}s  "
              f"vram_max={r.get('vram_mib_max', '-')} MiB  rss_peak={r.get('server_peak_rss_mib_max', '-')} MiB  "
              f"nvme_read={r.get('nvme_read_mib', '-')} MiB  swap_max={r.get('swap_used_mib_max', '-')} MiB",
              flush=True)
        if i == 0:
            print("--- sample output ---")
            print(r["text"][:600])
            print("---------------------")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
