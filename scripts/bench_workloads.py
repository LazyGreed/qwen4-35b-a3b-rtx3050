#!/usr/bin/env python3
"""
Standardized workload benchmark suite for Qwen4-35B-A3B-Cyber-GGUF on RTX 3050 6GB.
Frozen contract: 131,072 context, 16,384 max generation.
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import time
import urllib.request

RUST_1K_PROMPT = (
    "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer "
    "in Rust using std::sync::atomic (AtomicUsize, align(64) padding to prevent false "
    "sharing), MaybeUninit<T>, Send/Sync impls, try_push, try_pop, and unit tests. No external crates."
)

CODE_EDIT_1K_PROMPT = (
    "Refactor the following Python async LRU cache + telemetry collector to fix race "
    "conditions on concurrent evictions, add bounded memory watermarks, expose Prometheus-"
    "compatible histogram buckets, and provide full pytest unit tests:\n\n"
    "```python\nimport asyncio, time\nclass AsyncCache:\n"
    "    def __init__(self, cap=128):\n        self.cap = cap\n"
    "        self.data = {}\n        self.ts = {}\n"
    "    async def get(self, k):\n        if k in self.data:\n"
    "            self.ts[k] = time.time()\n            return self.data[k]\n"
    "        return None\n"
    "    async def put(self, k, v):\n        if len(self.data) >= self.cap:\n"
    "            oldest = min(self.ts, key=self.ts.get)\n"
    "            del self.data[oldest]\n            del self.ts[oldest]\n"
    "        self.data[k] = v\n        self.ts[k] = time.time()\n```"
)

VERBATIM_FILE = """\
import os, json, logging
from dataclasses import dataclass

@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    workers: int = 4
    timeout_s: int = 30
    enable_metrics: bool = False

def load_config(path: str) -> ServerConfig:
    if not os.path.exists(path):
        return ServerConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return ServerConfig(
        host=raw.get("host", "127.0.0.1"),
        port=int(raw.get("port", 8080)),
        workers=int(raw.get("workers", 4)),
        timeout_s=int(raw.get("timeout_s", 30)),
        enable_metrics=bool(raw.get("enable_metrics", False)),
    )

def validate_config(cfg: ServerConfig) -> None:
    if cfg.port < 1 or cfg.port > 65535:
        raise ValueError(f"invalid port: {cfg.port}")
    if cfg.workers < 1:
        raise ValueError("workers must be >= 1")
"""

VERBATIM_EDIT_PROMPT = (
    "Return the complete updated file verbatim with only these 3 changes:\n"
    "1) Change default `timeout_s` from `30` to `60`.\n"
    "2) Change default `enable_metrics` from `False` to `True`.\n"
    "3) In `validate_config`, also raise `ValueError` if `cfg.timeout_s <= 0`.\n\n"
    f"```python\n{VERBATIM_FILE}```"
)

SUSTAINED_2K_PROMPT = (
    "Write a comprehensive, production-grade technical design document and complete C++20 "
    "implementation of a zero-copy slab allocator with thread-local caches, size classes, "
    "epoch-based reclamation, and diagnostic memory counters."
)

SUSTAINED_16K_PROMPT = (
    "Write an exhaustive, complete textbook-length reference implementation and architectural "
    "walkthrough of a B+Tree storage engine in Rust with write-ahead logging (WAL), "
    "buffer pool manager (clock-sweep eviction), ARIES recovery, MVCC snapshot isolation, "
    "and full unit/property tests. Do not abbreviate or use placeholders."
)

REASONING_4K_PROMPT = (
    "A weighted DAG has 6 vertices (0..5) with directed edges: "
    "0->1 (4), 0->2 (2), 1->2 (1), 1->3 (5), 2->3 (8), 2->4 (10), 3->4 (2), 3->5 (6), 4->5 (3). "
    "Find: (a) the exact shortest path length from 0 to 5 and the path, and "
    "(b) the exact number of distinct simple paths from 0 to 5. Verify every path step by step."
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file slice from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute pytest on a test path.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
]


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


def chat_req(url, messages, max_tokens, thinking=False, tools=None):
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks, rchunks = [], []
    tool_calls = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta", {})
            c = delta.get("content")
            rc = delta.get("reasoning_content")
            if c or rc or delta.get("tool_calls"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
            if c:
                chunks.append(c)
            if rc:
                rchunks.append(rc)
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
    dt = time.perf_counter() - t0
    n_tok = usage.get("completion_tokens") or max(1, len(chunks) + len(rchunks))
    gen_dt = max(1e-6, dt - (ttft or 0.0))
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n_tok,
        "ttft_s": round(ttft or dt, 3),
        "total_s": round(dt, 3),
        "tps": round(n_tok / gen_dt, 2),
        "text": "".join(chunks),
        "reasoning": "".join(rchunks),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }


def run_single_workload(url, pid, name):
    t0_io = read_telemetry(pid).get("io_read_bytes") or 0
    ok = False
    if name == "RUST_1K":
        r = chat_req(url, [{"role": "user", "content": RUST_1K_PROMPT}], 1024)
        ok = ("AtomicUsize" in r["text"] and "MaybeUninit" in r["text"])
    elif name == "CODE_EDIT_1K":
        r = chat_req(url, [{"role": "user", "content": CODE_EDIT_1K_PROMPT}], 1024)
        ok = ("AsyncCache" in r["text"] and "asyncio" in r["text"])
    elif name == "VERBATIM_EDIT":
        r = chat_req(url, [{"role": "user", "content": VERBATIM_EDIT_PROMPT}], 1024)
        ok = ("timeout_s: int = 60" in r["text"] and "enable_metrics: bool = True" in r["text"] and "timeout_s <= 0" in r["text"])
    elif name == "SUSTAINED_2K":
        r = chat_req(url, [{"role": "user", "content": SUSTAINED_2K_PROMPT}], 2048)
        ok = (r["completion_tokens"] >= 512)
    elif name == "SUSTAINED_16K":
        r = chat_req(url, [{"role": "user", "content": SUSTAINED_16K_PROMPT}], 16384)
        ok = (r["completion_tokens"] >= 2048)
    elif name == "REASONING_4K":
        r = chat_req(url, [{"role": "user", "content": REASONING_4K_PROMPT}], 4096, thinking=True)
        ok = ("14" in r["text"])
    elif name == "TOOL_CALLING":
        r = chat_req(
            url,
            [{"role": "user", "content": "Read lines 10 to 40 of src/cache.py and then tell me what it does."}],
            512,
            tools=TOOLS_SCHEMA,
        )
        ok = any(tc["name"] == "read_file" and "cache.py" in tc["arguments"] for tc in r["tool_calls"])
    elif name == "AGENTIC_REAL":
        msgs = [
            {"role": "user", "content": "Tests fail in tests/test_lru.py (`AssertionError: evicted active key`). Call read_file on src/lru.py lines 1-60 once, then directly provide the fixed LRUCache class without further tool calls."},
        ]
        r1 = chat_req(url, msgs, 512, tools=TOOLS_SCHEMA)
        tcalls = r1["tool_calls"][:1] or [{"name": "read_file", "arguments": '{"path":"src/lru.py","start_line":1,"end_line":60}'}]
        msgs.append({
            "role": "assistant",
            "content": r1["text"] or None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": tcalls[0]}],
        })
        msgs.append({
            "role": "tool", "tool_call_id": "call_1",
            "content": (
                "class LRUCache:\n"
                "    def __init__(self, cap):\n"
                "        self.cap = cap\n"
                "        self.d = {}\n"
                "    def get(self, k):\n"
                "        return self.d.get(k)  # BUG: does not mark k as recently used\n"
                "    def put(self, k, v):\n"
                "        if k not in self.d and len(self.d) >= self.cap:\n"
                "            self.d.pop(next(iter(self.d)))\n"
                "        self.d[k] = v\n"
            ),
        })
        r2 = chat_req(url, msgs, 1024)
        dec_dt = max(1e-6, (r1["total_s"] - r1["ttft_s"]) + (r2["total_s"] - r2["ttft_s"]))
        tot_ct = r1["completion_tokens"] + r2["completion_tokens"]
        r = {
            "prompt_tokens": (r1["prompt_tokens"] or 0) + (r2["prompt_tokens"] or 0),
            "completion_tokens": tot_ct,
            "ttft_s": r1["ttft_s"],
            "turn2_ttft_s": r2["ttft_s"],
            "total_s": round(r1["total_s"] + r2["total_s"], 3),
            "tps": round(tot_ct / dec_dt, 2),
            "e2e_tps": round(tot_ct / max(1e-6, r1["total_s"] + r2["total_s"]), 2),
        }
        ok = bool(r1["tool_calls"]) and ("OrderedDict" in r2["text"] or "move_to_end" in r2["text"] or "pop(" in r2["text"])
    else:
        raise ValueError(f"Unknown workload: {name}")
    tel1 = read_telemetry(pid)
    t1_io = tel1.get("io_read_bytes") or 0
    e2e = r.get("e2e_tps", round(r["completion_tokens"] / max(1e-6, r["total_s"]), 2))
    out = {
        "workload": name,
        "tps": r["tps"],
        "e2e_tps": e2e,
        "ttft_s": r["ttft_s"],
        "total_s": r["total_s"],
        "prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "ssd_read_mb": round((t1_io - t0_io) / (1024 * 1024), 2),
        "vram_used_mib": tel1.get("vram_used_mib"),
        "rss_mib": tel1.get("rss_mib"),
        "ok": ok,
    }
    if "turn2_ttft_s" in r:
        out["turn2_ttft_s"] = r["turn2_ttft_s"]
    return out


ALL_WORKLOADS = [
    "RUST_1K", "CODE_EDIT_1K", "VERBATIM_EDIT", "SUSTAINED_2K",
    "AGENTIC_REAL", "REASONING_4K", "TOOL_CALLING",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--workloads", nargs="+", default=ALL_WORKLOADS)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup-trials", type=int, default=1)
    ap.add_argument("--out", default="benchmarks/cyber_workloads.json")
    args = ap.parse_args()

    pid = find_tintero_pid()
    chat_req(args.url, [{"role": "user", "content": "Say ok."}], 16)

    summary = {}
    traces = {}
    cold_traces = {}
    for w in args.workloads:
        for wt in range(args.warmup_trials):
            wrec = run_single_workload(args.url, pid, w)
            wrec["warmup_trial"] = wt
            cold_traces[w] = wrec
            print(f"{w}[warmup]: {wrec['tps']} tok/s (e2e {wrec['e2e_tps']}), TTFT={wrec['ttft_s']}s, ssd={wrec['ssd_read_mb']}MB, ok={wrec['ok']}", flush=True)
        runs = []
        for t in range(args.trials):
            rec = run_single_workload(args.url, pid, w)
            rec["trial"] = t
            runs.append(rec)
            print(f"{w}[{t}]: {rec['tps']} tok/s (e2e {rec['e2e_tps']}), TTFT={rec['ttft_s']}s, ssd={rec['ssd_read_mb']}MB, tok={rec['completion_tokens']}, ok={rec['ok']}", flush=True)
        traces[w] = runs
        summary[w] = {
            "tps_median": round(statistics.median([x["tps"] for x in runs]), 2),
            "ttft_median_s": round(statistics.median([x["ttft_s"] for x in runs]), 3),
            "pass_rate": f"{sum(1 for x in runs if x['ok'])}/{len(runs)}",
        }

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trials": args.trials,
        "summary": summary,
        "traces": traces,
        "telemetry": read_telemetry(pid),
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
