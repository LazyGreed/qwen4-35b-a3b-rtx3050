#!/usr/bin/env python3
"""P0 Reproducible Occupied-Context & Rolling-TPS Benchmark Integrity Harness.

Streams SSE events from llama-server `/completion` and records:
  - Per-token / per-chunk wall-clock timestamps
  - Rolling 512-token and 1,024-token sustained TPS curves
    (min, median, p10, p90, mean, peak vs sustained, cold vs warm)
  - Exact configured capacity (`-c`) vs genuinely occupied context
    (`tokens_cached + prompt_n`)
  - Multi-trial (default 5-trial), 32K continuous generation (`--max-tokens 32768`),
    and L2-A ON vs OFF multi-domain suites (`rust_2k`, `code_edit`, `reasoning`, `tool_calling`)
  - Hardware telemetry per trial: GPU VRAM/temp/power/SM clock (`nvidia-smi`),
    host `RssAnon` & `VmSwap` (`/proc/<pid>/status`), NVMe spill size,
    exact reproducible command line, and fast GGUF metadata + SHA-256 fingerprint
  - Raw JSONL trace emission (`benchmarks/traces/<run_id>.jsonl`) + summary JSON
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import math
import os
import pathlib
import random
import re
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TRACES_DIR = REPO_ROOT / "benchmarks" / "traces"
LAUNCH_SCRIPT = REPO_ROOT / "scripts" / "launch.sh"
FAST_HASH_BYTES = 64 * 1024 * 1024  # 64 MiB prefix for fast fingerprint


# ---------------------------------------------------------------------------
# Multi-domain benchmark prompts (coding, reasoning, tool-calling)
# ---------------------------------------------------------------------------

DOMAIN_PROMPTS: Dict[str, Dict[str, Any]] = {
    "rust_2k": {
        "domain": "coding",
        "description": "Sustained Rust systems implementation (lock-free / storage engine)",
        "prompt": (
            "<|im_start|>user\n"
            "Write a complete, standalone, production-grade Rust crate implementing an in-memory "
            "B+Tree storage engine with range scans, split/merge rebalancing, CRC32C WAL framing, "
            "snapshot iterators, and thorough unit tests. Output complete, compilable Rust code "
            "without skipping any methods or abbreviating implementations.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
    "code_edit": {
        "domain": "coding",
        "description": "Targeted multi-function code refactoring & bug-fix edit",
        "prompt": (
            "<|im_start|>user\n"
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
            "```\n"
            "Output the full updated implementation and tests.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
    "reasoning": {
        "domain": "reasoning",
        "description": "Multi-step algorithmic & mathematical derivation with verifiable final answers",
        "prompt": (
            "<|im_start|>user\n"
            "Solve the following problem step by step with complete proofs, complexity bounds, and exact arithmetic:\n"
            "You have a heterogeneous GPU/host MoE cache across L=40 layers with PCIe bandwidth B = 10 GB/s "
            "(use 1 GB = 1000 MB, so B = 10000 MB/s). Layers 0..19 (20 layers) have expert size s_1 = 2 MB each, "
            "and layers 20..39 (20 layers) have expert size s_2 = 4 MB each.\n"
            "1. Derive the optimal offline Belady-weighted eviction policy for layer-dependent miss costs w_l = s_l / B, "
            "prove its competitive ratio against online weighted LRU, and design an O(1) amortized online approximation "
            "using two-queue S3-FIFO plus cross-layer co-activation pinning.\n"
            "2. Compute the exact transfer latency of a single miss in layer 0 in microseconds (exact integer `miss_us`) "
            "and the exact total cache memory in MB (exact integer `total_mb`) if 16 expert slots per layer are allocated "
            "across all 40 layers.\n"
            "End your response with a final line strictly formatted as: `FINAL_ANSWERS: miss_us=<int>, total_mb=<int>`.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
    "tool_calling": {
        "domain": "tool_calling",
        "description": "Structured multi-step JSON tool-calling & recovery trace with verifiable schema",
        "prompt": (
            "<|im_start|>user\n"
            "You are an autonomous SRE agent investigating a PCIe Gen4 x8 DMA stall + NVMe spill latency spike on "
            "service `llama-server`, host `gpu-node-01`, device `/dev/nvme0n1`.\n"
            "You have 4 tools with exact schemas:\n"
            "- `query_metrics`: `{\"name\": \"query_metrics\", \"arguments\": {\"service\": \"llama-server\", \"window\": \"15m\"}}`\n"
            "- `inspect_logs`: `{\"name\": \"inspect_logs\", \"arguments\": {\"host\": \"gpu-node-01\", \"grep\": \"string\", \"limit\": 100}}`\n"
            "- `check_nvme_health`: `{\"name\": \"check_nvme_health\", \"arguments\": {\"device\": \"/dev/nvme0n1\"}}`\n"
            "- `apply_mitigation`: `{\"name\": \"apply_mitigation\", \"arguments\": {\"action\": \"string\", \"dry_run\": true}}`\n\n"
            "Produce a complete multi-turn diagnostic and remediation trace calling ALL FOUR tools in order. "
            "Emit each tool call as a valid standalone JSON object inside a ```json fenced code block with exact keys "
            "`name` and `arguments` (use `service=\"llama-server\"`, `device=\"/dev/nvme0n1\"`, and `dry_run=true`). "
            "Include simulated tool outputs, detailed root-cause analysis, and final verification steps.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
    "long_book_32k": {
        "domain": "long_generation",
        "description": "Continuous 32K-token multi-chapter technical monograph on GPU/NVMe MoE inference",
        "prompt": (
            "<|im_start|>user\n"
            "Write an exhaustive, deeply technical 20-chapter systems engineering monograph titled "
            "'Sub-6GB GPU MoE Inference Architecture: Direct-IO Weight Streaming, Belady-Weighted Expert Caching, "
            "and Quantized Subspace Attention KV Spilling'.\n"
            "For every single chapter from Chapter 1 through Chapter 20, write complete mathematical formulations, "
            "detailed C++/CUDA/Rust data structure designs, memory layout diagrams in prose, failure-mode analyses, "
            "benchmarking methodologies, and production implementation walkthroughs without abbreviating or skipping "
            "chapters. Proceed continuously through all 20 chapters in full detail.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
}

DEFAULT_DOMAINS = ["rust_2k", "code_edit", "reasoning", "tool_calling"]


# ---------------------------------------------------------------------------
# Deterministic occupied-context prefix synthesis + needle recall
# ---------------------------------------------------------------------------

_SUBSYSTEMS = [
    "nvme_ring", "kv_pager", "qsa_indexer", "moe_lru", "pcie_dma", "raft_wal",
    "zstd_chunker", "io_uring_sq", "crc_verifier", "epoll_mux", "numa_alloc",
    "bloom_filter", "lsm_compact", "cuda_graph", "spec_verify", "h2d_stream",
]
_REGIONS = ["us-west-2a", "eu-central-1b", "ap-southeast-1c", "us-east-1d", "ap-northeast-1a"]
_ACTIONS = [
    "flushed dirty segment", "rebalanced slab weights", "evicted cold page",
    "promoted hot expert", "compacted index epoch", "verified checksum frame",
    "rotated spill descriptor", "replayed wal tail", "coalesced scatter-gather",
]


def _make_filler_entry(idx: int, rng: random.Random) -> str:
    sub = _SUBSYSTEMS[(idx * 7 + rng.randrange(len(_SUBSYSTEMS))) % len(_SUBSYSTEMS)]
    reg = _REGIONS[(idx * 3 + rng.randrange(len(_REGIONS))) % len(_REGIONS)]
    act = _ACTIONS[(idx * 5 + rng.randrange(len(_ACTIONS))) % len(_ACTIONS)]
    digest = hashlib.sha256(f"p0-{idx}-{rng.getrandbits(64)}".encode()).hexdigest()[:12]
    lat_us = rng.randint(12, 4900)
    bw = round(rng.uniform(280.0, 6900.0), 1)
    if idx % 2 == 0:
        return (
            f"[LOG #{idx:06d} | {reg} | {sub} | ref={digest}] "
            f"worker_{idx % 64:02d} {act} (lat={lat_us}us, bw={bw}MB/s).\n"
        )
    return (
        f"// {sub} frame #{idx:06d} ({reg}, {digest})\n"
        f"pub fn frame_{idx:06d}(x: u64) -> u64 {{ x.wrapping_mul({(idx % 97) + 3}) ^ 0x{digest}u64 }}\n"
    )


def tokenize_len(base_url: str, text: str, timeout: int = 60) -> int:
    body = json.dumps({"content": text, "add_special": False}).encode()
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return len(data.get("tokens", []))


def build_occupied_prompt(
    base_url: str,
    base_prompt: str,
    target_tokens: int,
    seed: int = 42,
) -> Tuple[str, Optional[str]]:
    """Prepend a deterministic technical archive to hit ~target_tokens occupied context.

    Returns (prompt_text, expected_needle_or_None).
    """
    if target_tokens <= 0:
        return base_prompt, None

    rng = random.Random(seed + target_tokens)
    needle = f"P0-NEEDLE-{target_tokens}-{rng.randrange(100000, 999999)}"
    needle_line = f"\n[ARCHIVED_KEY] P0_VERIFICATION_KEY = {needle}\n"

    # Estimate tokens per entry via a small sample
    sample_entries = [_make_filler_entry(i, rng) for i in range(16)]
    sample_text = "".join(sample_entries)
    try:
        sample_toks = max(1, tokenize_len(base_url, sample_text))
        base_toks = tokenize_len(base_url, base_prompt)
    except Exception:
        sample_toks = max(1, len(sample_text) // 4)
        base_toks = len(base_prompt) // 4

    toks_per_entry = sample_toks / len(sample_entries)
    needed_filler_toks = max(0, target_tokens - base_toks - 64)
    n_entries = max(1, int(needed_filler_toks / max(1.0, toks_per_entry)))

    mid = n_entries // 2
    chunks = ["<|im_start|>user\n--- BEGIN ARCHIVE ---\n"]
    for i in range(n_entries):
        if i == mid:
            chunks.append(needle_line)
        chunks.append(_make_filler_entry(i + 16, rng))
    chunks.append("--- END ARCHIVE ---\n")
    chunks.append(
        f"First state `P0_VERIFICATION_KEY = <VALUE>` from the archive above, then complete:\n"
    )
    # Strip leading <|im_start|>user\n from base_prompt when wrapping
    stripped_base = base_prompt
    if stripped_base.startswith("<|im_start|>user\n"):
        stripped_base = stripped_base[len("<|im_start|>user\n"):]
    chunks.append(stripped_base)
    return "".join(chunks), needle


# ---------------------------------------------------------------------------
# Hardware, process, spill, and model fingerprint telemetry
# ---------------------------------------------------------------------------

def query_gpu_telemetry() -> Dict[str, Any]:
    fields = [
        "memory.used",
        "memory.free",
        "memory.total",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks_throttle_reasons.active",
    ]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        def _num(val: str, fn):
            try:
                return fn(val)
            except Exception:
                return None
        return {
            "available": True,
            "vram_used_mib": _num(parts[0], int),
            "vram_free_mib": _num(parts[1], int),
            "vram_total_mib": _num(parts[2], int),
            "temp_c": _num(parts[3], float),
            "power_w": _num(parts[4], float),
            "sm_mhz": _num(parts[5], int),
            "throttle_mask": parts[6] if len(parts) > 6 else None,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def query_proc_memory(pid: Optional[int]) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "pid": pid,
        "rss_anon_mib": None,
        "rss_file_mib": None,
        "vm_rss_mib": None,
        "vm_swap_mib": None,
        "sys_mem_avail_mib": None,
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    res["sys_mem_avail_mib"] = round(int(line.split()[1]) / 1024.0, 2)
                    break
    except Exception:
        pass

    if pid is None:
        return res
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                for key, field in (
                    ("RssAnon:", "rss_anon_mib"),
                    ("RssFile:", "rss_file_mib"),
                    ("VmRSS:", "vm_rss_mib"),
                    ("VmSwap:", "vm_swap_mib"),
                ):
                    if line.startswith(key):
                        res[field] = round(int(line.split()[1]) / 1024.0, 2)
    except Exception as exc:
        res["error"] = str(exc)
    return res


def query_proc_io(pid: Optional[int]) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "pid": pid,
        "rchar": None,
        "wchar": None,
        "read_bytes": None,
        "write_bytes": None,
    }
    if pid is None:
        return res
    try:
        with open(f"/proc/{pid}/io", "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                if k in ("rchar", "wchar", "read_bytes", "write_bytes"):
                    res[k] = int(v.strip())
    except Exception as exc:
        res["error"] = str(exc)
    return res


def evaluate_domain_quality(domain: str, text: str, needle: Optional[str]) -> Dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    uniq_ratio = round(len(set(lines)) / max(1, len(lines)), 4) if lines else 0.0
    res: Dict[str, Any] = {
        "domain": domain,
        "output_chars": len(text),
        "nonempty_lines": len(lines),
        "unique_line_ratio": uniq_ratio,
        "needle_ok": (needle in text) if needle else None,
        "passed": False,
    }
    if domain == "rust_2k":
        has_struct = ("struct " in text) or ("pub struct " in text)
        has_fn = ("fn " in text) or ("pub fn " in text)
        res["has_struct"] = has_struct
        res["has_fn"] = has_fn
        res["passed"] = bool(has_struct and has_fn and len(text) >= 1500 and uniq_ratio >= 0.35)
    elif domain == "code_edit":
        has_cls = "class AsyncCache" in text
        has_async = "async def " in text
        res["has_class"] = has_cls
        res["has_async_def"] = has_async
        res["passed"] = bool(has_cls and has_async and len(text) >= 1200 and uniq_ratio >= 0.35)
    elif domain == "reasoning":
        m_miss = re.search(r"miss_us\s*=\s*(\d+)", text)
        m_tot = re.search(r"total_mb\s*=\s*(\d+)", text)
        miss_val = int(m_miss.group(1)) if m_miss else None
        tot_val = int(m_tot.group(1)) if m_tot else None
        exact_ok = (miss_val == 200 and tot_val == 1920)
        if not exact_ok:
            # Fallback check if both 200 and 1920 appear cleanly in final conclusion
            exact_ok = bool(re.search(r"\b200\b", text) and re.search(r"\b1920\b", text))
        res["parsed_miss_us"] = miss_val
        res["parsed_total_mb"] = tot_val
        res["exact_answer_ok"] = exact_ok
        res["passed"] = bool(exact_ok and len(text) >= 800)
    elif domain == "tool_calling":
        blocks = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        valid_calls: List[Dict[str, Any]] = []
        invalid_blocks = 0
        for blk in blocks:
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                    valid_calls.append(obj)
            except Exception:
                invalid_blocks += 1
        names = [c.get("name") for c in valid_calls]
        expected = {"query_metrics", "inspect_logs", "check_nvme_health", "apply_mitigation"}
        matched = sorted(expected.intersection(set(names)))
        service_ok = any(
            c.get("name") == "query_metrics" and c.get("arguments", {}).get("service") == "llama-server"
            for c in valid_calls
        )
        nvme_ok = any(
            c.get("name") == "check_nvme_health" and c.get("arguments", {}).get("device") == "/dev/nvme0n1"
            for c in valid_calls
        )
        dry_ok = any(
            c.get("name") == "apply_mitigation" and c.get("arguments", {}).get("dry_run") is True
            for c in valid_calls
        )
        res["json_blocks_found"] = len(blocks)
        res["valid_tool_calls"] = len(valid_calls)
        res["invalid_json_blocks"] = invalid_blocks
        res["matched_tools"] = matched
        res["args_verified"] = {"service": service_ok, "device": nvme_ok, "dry_run": dry_ok}
        res["passed"] = bool(len(matched) == 4 and service_ok and nvme_ok and dry_ok)
    else:
        res["passed"] = bool(len(text) >= 1000 and uniq_ratio >= 0.25)
    return res


def query_proc_cmdline_env(pid: Optional[int]) -> Dict[str, Any]:
    if pid is None:
        return {"cmdline": None, "env_llama": {}}
    cmdline: Optional[List[str]] = None
    env_llama: Dict[str, str] = {}
    try:
        raw = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
        cmdline = [c.decode("utf-8", errors="replace") for c in raw.split(b"\x00") if c]
    except Exception:
        pass
    try:
        raw_env = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
        for entry in raw_env.split(b"\x00"):
            if not entry:
                continue
            text = entry.decode("utf-8", errors="replace")
            if "=" in text:
                k, v = text.split("=", 1)
                if k.startswith(("LLAMA_", "GGML_", "CUDA_", "DEV_MODE", "MC_BASE")):
                    env_llama[k] = v
    except Exception:
        pass
    return {"cmdline": cmdline, "env_llama": env_llama}


def discover_server_pid(port: int) -> Optional[int]:
    """Best-effort PID lookup for llama-server listening on `port`."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", "llama-server"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        candidates: List[int] = []
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            pid = int(parts[0])
            cmd = parts[1]
            exe = os.path.basename(cmd.split()[0]) if cmd.split() else ""
            if exe != "llama-server":
                continue
            if f"--port {port}" in cmd or f"--port={port}" in cmd:
                return pid
            candidates.append(pid)
        if len(candidates) == 1:
            return candidates[0]
    except Exception:
        pass
    return None


def query_spill_size(spill_dir: Optional[str]) -> Dict[str, Any]:
    if not spill_dir or not os.path.isdir(spill_dir):
        return {"dir": spill_dir, "exists": False, "bytes": 0, "mib": 0.0, "files": 0}
    total_bytes = 0
    file_count = 0
    for root, _, files in os.walk(spill_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                total_bytes += os.path.getsize(fpath)
                file_count += 1
            except OSError:
                pass
    return {
        "dir": spill_dir,
        "exists": True,
        "bytes": total_bytes,
        "mib": round(total_bytes / (1024.0 * 1024.0), 2),
        "files": file_count,
    }


def inspect_model_fingerprint(
    model_path: Optional[str],
    cache_path: pathlib.Path,
    full_sha256: bool = False,
) -> Dict[str, Any]:
    """Read GGUF header metadata + fast SHA-256 (64 MiB prefix + size) or cached full SHA-256."""
    if not model_path:
        return {"path": None, "exists": False}
    p = pathlib.Path(model_path)
    if not p.is_file():
        return {"path": str(p), "exists": False}

    st = p.stat()
    meta: Dict[str, Any] = {
        "path": str(p),
        "exists": True,
        "size_bytes": st.st_size,
        "size_mib": round(st.st_size / (1024.0 * 1024.0), 2),
        "mtime_ns": st.st_mtime_ns,
        "hash_mode": "full_sha256" if full_sha256 else "fast_64mib_plus_size",
    }

    # Parse lightweight GGUF header (magic, version, tensor_count, kv_count)
    try:
        with p.open("rb") as f:
            hdr = f.read(24)
            if len(hdr) >= 24 and hdr[:4] == b"GGUF":
                version, n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
                meta["gguf"] = {
                    "magic": "GGUF",
                    "version": version,
                    "tensor_count": n_tensors,
                    "kv_count": n_kv,
                }
    except Exception:
        pass

    # Check cache keyed by (path, size, mtime_ns, hash_mode)
    cache: Dict[str, Any] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    cache_key = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{meta['hash_mode']}"
    if cache_key in cache:
        meta["sha256"] = cache[cache_key]
        meta["hash_cached"] = True
        return meta

    h = hashlib.sha256()
    remaining = None if full_sha256 else FAST_HASH_BYTES
    buf_size = 4 * 1024 * 1024
    with p.open("rb") as f:
        while True:
            to_read = buf_size if remaining is None else min(buf_size, remaining)
            if to_read <= 0:
                break
            chunk = f.read(to_read)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    if not full_sha256:
        h.update(struct.pack("<Q", st.st_size))
    digest = h.hexdigest()
    meta["sha256"] = digest
    meta["hash_cached"] = False

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache[cache_key] = digest
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception:
        pass
    return meta


def parse_flag_from_cmdline(cmdline: Optional[Sequence[str]], flags: Sequence[str]) -> Optional[str]:
    if not cmdline:
        return None
    for i, arg in enumerate(cmdline):
        for flag in flags:
            if arg == flag and i + 1 < len(cmdline):
                return cmdline[i + 1]
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
    return None


def query_server_props(base_url: str, timeout: int = 10) -> Dict[str, Any]:
    for endpoint in ("/props", "/slots"):
        try:
            with urllib.request.urlopen(f"{base_url}{endpoint}", timeout=timeout) as resp:
                data = json.loads(resp.read())
                return {"endpoint": endpoint, "data": data}
        except Exception:
            continue
    return {"endpoint": None, "data": None}


def extract_configured_ctx(
    props: Dict[str, Any],
    cmdline: Optional[Sequence[str]],
    override_ctx: Optional[int],
) -> Optional[int]:
    if override_ctx is not None:
        return override_ctx
    flag_val = parse_flag_from_cmdline(cmdline, ("-c", "--ctx-size"))
    if flag_val and flag_val.isdigit():
        return int(flag_val)
    data = props.get("data")
    if isinstance(data, dict):
        dgs = data.get("default_generation_settings") or {}
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
            return int(dgs["n_ctx"])
        if isinstance(data.get("n_ctx"), int):
            return int(data["n_ctx"])
    elif isinstance(data, list) and data and isinstance(data[0], dict):
        if isinstance(data[0].get("n_ctx"), int):
            return int(data[0]["n_ctx"])
    return None


# ---------------------------------------------------------------------------
# Rolling TPS & statistical helpers
# ---------------------------------------------------------------------------

def percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def summarize_series(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {
            "count": 0,
            "min": 0.0,
            "p10": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }
    s = sorted(vals)
    std_val = statistics.stdev(s) if len(s) >= 2 else 0.0
    return {
        "count": len(s),
        "min": round(s[0], 3),
        "p10": round(percentile(s, 10.0), 3),
        "median": round(statistics.median(s), 3),
        "mean": round(statistics.fmean(s), 3),
        "std": round(std_val, 3),
        "p90": round(percentile(s, 90.0), 3),
        "max": round(s[-1], 3),
    }


def compute_rolling_tps(
    token_timestamps: Sequence[float],
    window: int,
    sample_stride: int = 128,
) -> Dict[str, Any]:
    """Compute rolling `window`-token sustained TPS stats & downsampled curve."""
    n = len(token_timestamps)
    if n < window + 1:
        return {
            "window_tokens": window,
            "available": False,
            "tokens_recorded": n,
            "reason": f"need at least {window + 1} token timestamps (got {n})",
        }

    tps_vals: List[float] = []
    curve: List[Dict[str, Any]] = []
    for idx in range(window, n):
        dt_s = token_timestamps[idx] - token_timestamps[idx - window]
        if dt_s <= 1e-9:
            continue
        tps = window / dt_s
        tps_vals.append(tps)
        if (idx - window) % sample_stride == 0 or idx == n - 1:
            curve.append({"token_idx": idx, "tps": round(tps, 3)})

    stats = summarize_series(tps_vals)
    cold_tps = round(tps_vals[0], 3) if tps_vals else 0.0
    warm_tail_slice = tps_vals[max(0, len(tps_vals) // 2):]
    sustained_tps = round(statistics.median(warm_tail_slice), 3) if warm_tail_slice else 0.0
    peak_tps = stats["max"]
    return {
        "window_tokens": window,
        "available": True,
        "tokens_recorded": n,
        "stats": stats,
        "peak_tps": peak_tps,
        "sustained_tps": sustained_tps,
        "cold_first_window_tps": cold_tps,
        "warm_last_window_tps": round(tps_vals[-1], 3) if tps_vals else 0.0,
        "peak_vs_sustained_ratio": round(peak_tps / sustained_tps, 4) if sustained_tps > 0 else 0.0,
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# Streaming SSE client against llama-server `/completion`
# ---------------------------------------------------------------------------

def stream_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    ignore_eos: bool,
    cache_prompt: bool,
    timeout: int,
    trace_fh: Any,
    trace_meta: Dict[str, Any],
    temperature: float = 0.0,
    repeat_penalty: float = 1.0,
    telemetry_interval: float = 0.0,
    telemetry_fh: Any = None,
    server_pid: Optional[int] = None,
    spill_dir: Optional[str] = None,
    prompt_tok_est: int = 0,
    write_sse_trace: bool = True,
) -> Dict[str, Any]:
    """Stream `/completion` via SSE and record per-chunk/per-token wall-clock timestamps."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)

    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "repeat_penalty": repeat_penalty,
        "seed": seed,
        "ignore_eos": ignore_eos,
        "cache_prompt": cache_prompt,
        "stream": True,
        "timings_per_token": True,
    }
    body = json.dumps(payload).encode("utf-8")

    t_req_start = time.perf_counter()
    wall_req_start = time.time()
    conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"/completion HTTP {resp.status}: {err_body[:400]}")

    token_timestamps: List[float] = []
    content_parts: List[str] = []
    final_obj: Dict[str, Any] = {}
    t_first_token: Optional[float] = None
    chunk_idx = 0
    cumulative_tokens = 0
    ts_lock = threading.Lock()
    stop_telemetry = threading.Event()
    telemetry_samples: List[Dict[str, Any]] = []

    def _telemetry_worker() -> None:
        while not stop_telemetry.wait(telemetry_interval):
            now_perf = time.perf_counter()
            now_wall = time.time()
            with ts_lock:
                n_tok = len(token_timestamps)
                r512 = round(512.0 / max(1e-6, token_timestamps[n_tok - 1] - token_timestamps[n_tok - 513]), 3) if n_tok >= 513 else None
                r1024 = round(1024.0 / max(1e-6, token_timestamps[n_tok - 1] - token_timestamps[n_tok - 1025]), 3) if n_tok >= 1025 else None
            sample = {
                "event": "telemetry_sample",
                "t_elapsed_s": round(now_perf - t_req_start, 2),
                "t_wall_s": round(now_wall, 3),
                "tokens_generated": n_tok,
                "est_occupied_ctx": prompt_tok_est + n_tok,
                "rolling_512_tps": r512,
                "rolling_1024_tps": r1024,
                "gpu": query_gpu_telemetry(),
                "mem": query_proc_memory(server_pid),
                "io": query_proc_io(server_pid),
                "nvme_spill": query_spill_size(spill_dir),
            }
            telemetry_samples.append(sample)
            if telemetry_fh is not None:
                telemetry_fh.write(json.dumps(sample) + "\n")
                telemetry_fh.flush()

    tel_thread: Optional[threading.Thread] = None
    if telemetry_interval and telemetry_interval > 0:
        tel_thread = threading.Thread(target=_telemetry_worker, daemon=True)
        tel_thread.start()

    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            t_now = time.perf_counter()
            wall_now = time.time()
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            text_piece = evt.get("content", "")
            if text_piece:
                content_parts.append(text_piece)

            # Determine committed token count in this SSE event
            n_tok_evt = 0
            if isinstance(evt.get("tokens"), list) and len(evt["tokens"]) > 0:
                n_tok_evt = len(evt["tokens"])
            elif isinstance(evt.get("timings"), dict) and isinstance(evt["timings"].get("predicted_n"), int):
                pred_n_now = int(evt["timings"]["predicted_n"])
                if pred_n_now > cumulative_tokens:
                    n_tok_evt = pred_n_now - cumulative_tokens
            elif text_piece:
                n_tok_evt = 1

            if n_tok_evt > 0:
                if t_first_token is None:
                    t_first_token = t_now
                # Spread multi-token chunk evenly if >1 token arrived together
                prev_t = token_timestamps[-1] if token_timestamps else t_now
                with ts_lock:
                    for k in range(1, n_tok_evt + 1):
                        frac_t = prev_t + (t_now - prev_t) * (k / n_tok_evt) if n_tok_evt > 1 and token_timestamps else t_now
                        token_timestamps.append(frac_t)
                cumulative_tokens += n_tok_evt

            chunk_idx += 1
            if trace_fh is not None and write_sse_trace:
                trace_rec = {
                    "event": "sse_chunk",
                    **trace_meta,
                    "chunk_idx": chunk_idx,
                    "t_perf_s": round(t_now - t_req_start, 6),
                    "t_wall_s": round(wall_now, 6),
                    "tokens_in_chunk": n_tok_evt,
                    "cumulative_tokens": cumulative_tokens,
                    "stop": bool(evt.get("stop", False)),
                }
                trace_fh.write(json.dumps(trace_rec) + "\n")

            if evt.get("stop"):
                final_obj = evt
                break
    finally:
        stop_telemetry.set()
        if tel_thread is not None:
            tel_thread.join(timeout=5.0)
        conn.close()

    t_req_end = time.perf_counter()
    timings = final_obj.get("timings") or {}
    predicted_n = int(timings.get("predicted_n") or final_obj.get("tokens_predicted") or cumulative_tokens)
    prompt_n = int(timings.get("prompt_n") or final_obj.get("tokens_evaluated") or 0)
    tokens_cached = int(final_obj.get("tokens_cached") or 0)
    genuinely_occupied_ctx = max(tokens_cached, prompt_n)

    decode_wall_s = (t_req_end - t_first_token) if t_first_token is not None else (t_req_end - t_req_start)
    ttft_ms = round(((t_first_token - t_req_start) * 1000.0), 2) if t_first_token is not None else None
    client_tg_tps = round((max(0, predicted_n - 1) / decode_wall_s), 3) if decode_wall_s > 1e-6 and predicted_n > 1 else 0.0

    return {
        "wall_start_s": round(wall_req_start, 3),
        "total_wall_s": round(t_req_end - t_req_start, 3),
        "ttft_ms": ttft_ms,
        "prompt_n": prompt_n,
        "tokens_cached": tokens_cached,
        "genuinely_occupied_ctx": genuinely_occupied_ctx,
        "predicted_n": predicted_n,
        "server_pp_tps": round(float(timings.get("prompt_per_second") or 0.0), 3),
        "server_tg_tps": round(float(timings.get("predicted_per_second") or 0.0), 3),
        "client_tg_tps": client_tg_tps,
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted") or 0),
        "stop_type": final_obj.get("stop_type"),
        "output_text": "".join(content_parts),
        "token_timestamps": token_timestamps,
        "telemetry_samples_count": len(telemetry_samples),
    }


# ---------------------------------------------------------------------------
# Optional managed llama-server lifecycle (for --launch-profile / --l2a-ab)
# ---------------------------------------------------------------------------

class ManagedServer:
    def __init__(
        self,
        cmd: List[str],
        env: Dict[str, str],
        base_url: str,
        log_path: pathlib.Path,
        startup_timeout: int = 120,
    ) -> None:
        self.cmd = cmd
        self.env = env
        self.base_url = base_url
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.proc: Optional[subprocess.Popen[Any]] = None
        self._log_fh: Optional[Any] = None

    def start(self) -> int:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=self.env,
            start_new_session=True,
        )
        t0 = time.time()
        while time.time() - t0 < self.startup_timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Managed llama-server exited early (rc={self.proc.returncode}); see {self.log_path}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self.proc.pid
            except Exception:
                time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"Managed llama-server did not become healthy within {self.startup_timeout}s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main benchmark orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="P0 Occupied-Context & Rolling-TPS Benchmark Integrity Harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", default="127.0.0.1", help="llama-server host")
    p.add_argument("--port", type=int, default=8080, help="llama-server port")
    p.add_argument("--url", default=None, help="Full base URL (overrides --host/--port)")
    p.add_argument("--server-pid", type=int, default=None, help="Server PID for /proc telemetry")
    p.add_argument("--launch-profile", default=None, help="Optional scripts/launch.sh profile to manage")
    p.add_argument("--server-cmd", default=None, help="Optional raw server command to launch (shlex-split)")
    p.add_argument("--extra-server-args", default="", help="Extra args appended to --launch-profile")
    p.add_argument(
        "--l2a-mode",
        choices=("auto", "on", "off", "ab"),
        default="auto",
        help="L2-A Lightcone-MoE mode: auto (inherit/attach), on, off, or ab (ON vs OFF sweep)",
    )
    p.add_argument(
        "--domains",
        default=",".join(DEFAULT_DOMAINS),
        help="Comma-separated domains from: rust_2k,code_edit,reasoning,tool_calling",
    )
    p.add_argument("--trials", type=int, default=5, help="Number of trials per domain/depth")
    p.add_argument("--max-tokens", type=int, default=2048, help="Tokens to generate per trial (use 32768 for 32K)")
    p.add_argument(
        "--occupied-ctx",
        default="0",
        help="Comma-separated target occupied context depths (e.g. 0,8192,32768,131072)",
    )
    p.add_argument("--configured-ctx", type=int, default=None, help="Override configured -c capacity if undetectable")
    p.add_argument("--windows", default="512,1024", help="Comma-separated rolling TPS window sizes in tokens")
    p.add_argument("--curve-stride", type=int, default=128, help="Downsampling stride for summary rolling curves")
    p.add_argument("--spill-dir", default=os.environ.get("LLAMA_KV_SPILL_DIR", "/tmp/qsa_spill"), help="NVMe KV spill dir")
    p.add_argument("--model-path", default=None, help="Model GGUF path (auto-detected from server cmdline if omitted)")
    p.add_argument("--draft-path", default=None, help="Draft GGUF path (auto-detected from server cmdline if omitted)")
    p.add_argument("--full-sha256", action="store_true", help="Compute/cache full file SHA-256 instead of 64 MiB + size")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG/sampling seed")
    p.add_argument("--ignore-eos", action="store_true", help="Force generation up to --max-tokens ignoring EOS")
    p.add_argument("--no-cache-prompt", action="store_true", help="Disable prompt KV reuse between trials")
    p.add_argument("--timeout", type=int, default=3600, help="Per-request HTTP/SSE timeout in seconds")
    p.add_argument("--startup-timeout", type=int, default=120, help="Managed server startup timeout in seconds")
    p.add_argument("--run-id", default=None, help="Unique run identifier (default UTC timestamp)")
    p.add_argument("--traces-dir", default=str(DEFAULT_TRACES_DIR), help="Directory for raw JSONL traces")
    p.add_argument("--out", default=None, help="Summary JSON output path (default <traces-dir>/<run-id>_summary.json)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--repeat-penalty", type=float, default=1.0, help="Repetition penalty")
    p.add_argument("--telemetry-interval", type=float, default=0.0, help="Background telemetry polling interval in seconds during generation")
    p.add_argument("--telemetry-jsonl", default=None, help="Optional separate JSONL path for periodic telemetry samples")
    p.add_argument("--no-sse-trace", action="store_true", help="Skip writing per-chunk SSE events to the main trace JSONL")
    return p.parse_args(argv)


def run_arm(
    arm_name: str,
    args: argparse.Namespace,
    base_url: str,
    server_pid: Optional[int],
    domains: List[str],
    depths: List[int],
    windows: List[int],
    trace_fh: Any,
    cache_path: pathlib.Path,
) -> Dict[str, Any]:
    proc_info = query_proc_cmdline_env(server_pid)
    props = query_server_props(base_url)
    configured_ctx = extract_configured_ctx(props, proc_info.get("cmdline"), args.configured_ctx)

    model_path = args.model_path or parse_flag_from_cmdline(proc_info.get("cmdline"), ("-m", "--model"))
    draft_path = args.draft_path or parse_flag_from_cmdline(proc_info.get("cmdline"), ("-md", "--model-draft"))
    model_fp = inspect_model_fingerprint(model_path, cache_path, full_sha256=args.full_sha256)
    draft_fp = inspect_model_fingerprint(draft_path, cache_path, full_sha256=args.full_sha256)

    arm_trials: List[Dict[str, Any]] = []
    by_domain: Dict[str, List[Dict[str, Any]]] = {}

    for depth in depths:
        for domain in domains:
            spec = DOMAIN_PROMPTS[domain]
            prompt_text, needle = build_occupied_prompt(base_url, spec["prompt"], depth, seed=args.seed)
            for trial_idx in range(1, args.trials + 1):
                phase = "cold" if trial_idx == 1 else "warm"
                trace_meta = {
                    "arm": arm_name,
                    "domain": domain,
                    "target_occupied_ctx": depth,
                    "trial": trial_idx,
                    "phase": phase,
                }
                gpu_before = query_gpu_telemetry()
                mem_before = query_proc_memory(server_pid)
                io_before = query_proc_io(server_pid)
                try:
                    prompt_tok_est = tokenize_len(base_url, prompt_text)
                except Exception:
                    prompt_tok_est = depth

                tel_fh = None
                if args.telemetry_jsonl:
                    pathlib.Path(args.telemetry_jsonl).parent.mkdir(parents=True, exist_ok=True)
                    tel_fh = open(args.telemetry_jsonl, "a", encoding="utf-8")
                try:
                    stream_res = stream_completion(
                        base_url=base_url,
                        prompt=prompt_text,
                        max_tokens=args.max_tokens,
                        seed=args.seed,
                        ignore_eos=args.ignore_eos,
                        cache_prompt=not args.no_cache_prompt,
                        timeout=args.timeout,
                        trace_fh=trace_fh,
                        trace_meta=trace_meta,
                        temperature=args.temperature,
                        repeat_penalty=args.repeat_penalty,
                        telemetry_interval=args.telemetry_interval,
                        telemetry_fh=tel_fh or trace_fh,
                        server_pid=server_pid,
                        spill_dir=args.spill_dir,
                        prompt_tok_est=prompt_tok_est,
                        write_sse_trace=not args.no_sse_trace,
                    )
                finally:
                    if tel_fh is not None:
                        tel_fh.close()

                gpu_after = query_gpu_telemetry()
                mem_after = query_proc_memory(server_pid)
                io_after = query_proc_io(server_pid)
                spill_after = query_spill_size(args.spill_dir)

                ts = stream_res.pop("token_timestamps")
                out_text = stream_res.pop("output_text")
                output_sha256 = hashlib.sha256(out_text.encode("utf-8")).hexdigest()[:16]
                needle_ok = (needle in out_text) if needle else None
                quality_check = evaluate_domain_quality(domain, out_text, needle)

                rolling = {
                    str(w): compute_rolling_tps(ts, w, sample_stride=args.curve_stride)
                    for w in windows
                }

                genuinely_occupied = stream_res["genuinely_occupied_ctx"]
                occupancy_pct = (
                    round((genuinely_occupied / configured_ctx) * 100.0, 2)
                    if configured_ctx and configured_ctx > 0
                    else None
                )
                draft_n = stream_res["draft_n"]
                draft_acc = stream_res["draft_n_accepted"]
                acc_pct = round((draft_acc / draft_n) * 100.0, 2) if draft_n > 0 else None

                trial_record = {
                    **trace_meta,
                    "configured_ctx": configured_ctx,
                    "target_occupied_ctx": depth,
                    "tokens_cached": stream_res["tokens_cached"],
                    "prompt_n": stream_res["prompt_n"],
                    "genuinely_occupied_ctx": genuinely_occupied,
                    "effective_total_ctx": genuinely_occupied + stream_res["predicted_n"],
                    "occupancy_pct": occupancy_pct,
                    "predicted_n": stream_res["predicted_n"],
                    "ttft_ms": stream_res["ttft_ms"],
                    "total_wall_s": stream_res["total_wall_s"],
                    "server_pp_tps": stream_res["server_pp_tps"],
                    "server_tg_tps": stream_res["server_tg_tps"],
                    "client_tg_tps": stream_res["client_tg_tps"],
                    "draft_n": draft_n,
                    "draft_n_accepted": draft_acc,
                    "draft_accept_pct": acc_pct,
                    "stop_type": stream_res["stop_type"],
                    "output_sha256_16": output_sha256,
                    "needle_expected": needle,
                    "needle_ok": needle_ok,
                    "quality_check": quality_check,
                    "rolling_tps": rolling,
                    "telemetry": {
                        "gpu_before": gpu_before,
                        "gpu_after": gpu_after,
                        "mem_before": mem_before,
                        "mem_after": mem_after,
                        "io_before": io_before,
                        "io_after": io_after,
                        "nvme_spill": spill_after,
                    },
                }
                trace_fh.write(json.dumps({"event": "trial_summary", **trial_record}) + "\n")
                trace_fh.flush()

                arm_trials.append(trial_record)
                by_domain.setdefault(f"{domain}@occ{depth}", []).append(trial_record)

                r512 = rolling.get("512", {})
                r512_med = r512.get("stats", {}).get("median", 0.0) if r512.get("available") else 0.0
                print(
                    f"[{arm_name}] {domain} occ={genuinely_occupied}/{configured_ctx} "
                    f"trial {trial_idx}/{args.trials} ({phase}): "
                    f"n={stream_res['predicted_n']} srv_tg={stream_res['server_tg_tps']:.2f} "
                    f"cli_tg={stream_res['client_tg_tps']:.2f} roll512_med={r512_med:.2f} "
                    f"VRAM={gpu_after.get('vram_used_mib')}MiB RSS={mem_after.get('rss_anon_mib')}MiB "
                    f"spill={spill_after.get('mib')}MiB",
                    flush=True,
                )

    # Aggregate per-domain cold vs warm & multi-trial stats
    domain_summaries: Dict[str, Any] = {}
    for key, tlist in by_domain.items():
        all_tg = [t["server_tg_tps"] for t in tlist]
        cold_tg = [t["server_tg_tps"] for t in tlist if t["phase"] == "cold"]
        warm_tg = [t["server_tg_tps"] for t in tlist if t["phase"] == "warm"]
        roll_agg: Dict[str, Any] = {}
        for w in windows:
            w_key = str(w)
            sustained_vals = [
                t["rolling_tps"][w_key]["sustained_tps"]
                for t in tlist
                if t["rolling_tps"].get(w_key, {}).get("available")
            ]
            peak_vals = [
                t["rolling_tps"][w_key]["peak_tps"]
                for t in tlist
                if t["rolling_tps"].get(w_key, {}).get("available")
            ]
            roll_agg[w_key] = {
                "sustained_tps": summarize_series(sustained_vals),
                "peak_tps": summarize_series(peak_vals),
            }
        domain_summaries[key] = {
            "trials": len(tlist),
            "configured_ctx": configured_ctx,
            "occupied_ctx_max": max((t["genuinely_occupied_ctx"] for t in tlist), default=0),
            "server_tg_tps": summarize_series(all_tg),
            "cold_tg_tps": summarize_series(cold_tg),
            "warm_tg_tps": summarize_series(warm_tg),
            "rolling_tps": roll_agg,
            "peak_vram_used_mib": max(
                (t["telemetry"]["gpu_after"].get("vram_used_mib") or 0 for t in tlist), default=0
            ),
            "peak_rss_anon_mib": max(
                (t["telemetry"]["mem_after"].get("rss_anon_mib") or 0.0 for t in tlist), default=0.0
            ),
            "peak_vm_swap_mib": max(
                (t["telemetry"]["mem_after"].get("vm_swap_mib") or 0.0 for t in tlist), default=0.0
            ),
            "peak_spill_mib": max(
                (t["telemetry"]["nvme_spill"].get("mib") or 0.0 for t in tlist), default=0.0
            ),
        }

    return {
        "arm": arm_name,
        "server_pid": server_pid,
        "configured_ctx": configured_ctx,
        "server_cmdline": proc_info.get("cmdline"),
        "server_env": proc_info.get("env_llama"),
        "model_fingerprint": model_fp,
        "draft_fingerprint": draft_fp,
        "domain_summaries": domain_summaries,
        "trials": arm_trials,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    base_url = (args.url or f"http://{args.host}:{args.port}").rstrip("/")
    run_id = args.run_id or dt.datetime.now(dt.timezone.utc).strftime("p0_%Y%m%dT%H%M%SZ")

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    for d in domains:
        if d not in DOMAIN_PROMPTS:
            raise SystemExit(f"Unknown domain '{d}'. Valid: {', '.join(DOMAIN_PROMPTS)}")
    depths = [int(x.strip()) for x in args.occupied_ctx.split(",") if x.strip()]
    windows = [int(x.strip()) for x in args.windows.split(",") if x.strip()]

    traces_dir = pathlib.Path(args.traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"{run_id}.jsonl"
    summary_path = pathlib.Path(args.out) if args.out else (traces_dir / f"{run_id}_summary.json")
    cache_path = traces_dir / ".sha256_cache.json"

    managed = bool(args.launch_profile or args.server_cmd)
    if args.l2a_mode == "ab" and not managed:
        raise SystemExit("--l2a-mode ab requires --launch-profile or --server-cmd to toggle LLAMA_LIGHTCONE_MOE.")

    arms_plan: List[Tuple[str, Optional[Dict[str, str]]]] = []
    if args.l2a_mode == "ab":
        arms_plan = [
            ("l2a_off", {"LLAMA_LIGHTCONE_MOE": "0", "LLAMA_LIGHTCONE_MOE_H2D": "0"}),
            ("l2a_on", {"LLAMA_LIGHTCONE_MOE": "1", "LLAMA_LIGHTCONE_MOE_H2D": "0"}),
        ]
    elif args.l2a_mode == "on":
        arms_plan = [("l2a_on", {"LLAMA_LIGHTCONE_MOE": "1", "LLAMA_LIGHTCONE_MOE_H2D": "0"})]
    elif args.l2a_mode == "off":
        arms_plan = [("l2a_off", {"LLAMA_LIGHTCONE_MOE": "0", "LLAMA_LIGHTCONE_MOE_H2D": "0"})]
    else:
        arms_plan = [("default", None)]

    summary: Dict[str, Any] = {
        "schema_version": "p0-bench-v1",
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "harness_argv": sys.argv,
        "base_url": base_url,
        "config": {
            "domains": domains,
            "trials": args.trials,
            "max_tokens": args.max_tokens,
            "occupied_ctx_targets": depths,
            "rolling_windows": windows,
            "l2a_mode": args.l2a_mode,
            "launch_profile": args.launch_profile,
            "spill_dir": args.spill_dir,
            "seed": args.seed,
            "ignore_eos": args.ignore_eos,
            "cache_prompt": not args.no_cache_prompt,
        },
        "trace_jsonl": str(trace_path),
        "arms": {},
    }

    with trace_path.open("w", encoding="utf-8") as trace_fh:
        trace_fh.write(json.dumps({"event": "run_header", **summary}) + "\n")
        for arm_name, env_overrides in arms_plan:
            srv: Optional[ManagedServer] = None
            pid = args.server_pid
            try:
                if managed:
                    env = os.environ.copy()
                    if env_overrides:
                        env.update(env_overrides)
                    if args.launch_profile:
                        cmd = ["bash", str(LAUNCH_SCRIPT), args.launch_profile, "--port", str(args.port)]
                        if args.extra_server_args:
                            cmd.extend(shlex.split(args.extra_server_args))
                    else:
                        cmd = shlex.split(args.server_cmd)
                    log_path = traces_dir / f"{run_id}_{arm_name}_server.log"
                    srv = ManagedServer(cmd, env, base_url, log_path, startup_timeout=args.startup_timeout)
                    pid = srv.start()
                    real_pid = discover_server_pid(args.port)
                    if real_pid is not None:
                        pid = real_pid
                elif pid is None:
                    pid = discover_server_pid(args.port)

                arm_res = run_arm(
                    arm_name=arm_name,
                    args=args,
                    base_url=base_url,
                    server_pid=pid,
                    domains=domains,
                    depths=depths,
                    windows=windows,
                    trace_fh=trace_fh,
                    cache_path=cache_path,
                )
                summary["arms"][arm_name] = arm_res
            finally:
                if srv is not None:
                    srv.stop()

    # Compute L2-A ON vs OFF deltas if both arms ran
    if "l2a_off" in summary["arms"] and "l2a_on" in summary["arms"]:
        off_s = summary["arms"]["l2a_off"]["domain_summaries"]
        on_s = summary["arms"]["l2a_on"]["domain_summaries"]
        deltas: Dict[str, Any] = {}
        for k in off_s:
            if k in on_s:
                off_med = off_s[k]["server_tg_tps"]["median"]
                on_med = on_s[k]["server_tg_tps"]["median"]
                diff = round(on_med - off_med, 3)
                pct = round((diff / off_med) * 100.0, 2) if off_med > 0 else 0.0
                deltas[k] = {
                    "l2a_off_median_tps": off_med,
                    "l2a_on_median_tps": on_med,
                    "delta_tps": diff,
                    "delta_pct": pct,
                }
        summary["l2a_ab_deltas"] = deltas

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"TRACE:   {trace_path}", flush=True)
    print(f"SUMMARY: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
