#!/usr/bin/env python3
"""Reproducible benchmark harness for an OpenAI-compatible llama-server endpoint.

The result file (qwen4.bench.result v2) keeps CONDITIONS separate -- cold
weights, warm weights, warm KV -- and records, per condition:

  * identical inputs: checkpoint files (+ hash when available), the exact
    prompt, and every generation setting that was sent;
  * provenance: repo HEAD + dirty flag, engine path/version, the exact command
    line and the server launch flags;
  * distributions, not single numbers: per-run latencies and tokens/s with
    n/mean/median/p90/p99/min/max/stdev;
  * resources around every run: peak RSS, VRAM, swap in/out, NVMe read/write
    bytes, CPU/GPU temperatures and thermal-throttle evidence.

Stdlib only. Nothing is probed that scripts/manifest.py already recorded:
machine facts come from benchmarks/machine-manifest.json and the engine
section comes from scripts/manifest.py:engine().

Usage: scripts/bench_api.py --help
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SCHEMA = "qwen4.bench.result"
SCHEMA_VERSION = 2
CONDITIONS = ("cold_weights", "warm_weights", "warm_kv")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "benchmarks")
MACHINE_MANIFEST = os.path.join(BENCH_DIR, "machine-manifest.json")
DEFAULT_PROMPT = "Write a short Python function that merges two sorted lists."
FILLER = ("The quick brown fox jumps over the lazy dog while the county "
          "clerk records every invoice in a ledger that nobody reads. ")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def read_kv(path, sep=None):
    out = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split(sep) if sep else line.split()
                if len(parts) >= 2:
                    out[parts[0].rstrip(":")] = parts[1]
    except OSError:
        pass
    return out


def run_cmd(cmd, cwd=None, timeout=60):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.strip()


def rel(path):
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def percentile(sorted_vals, p):
    """Linear-interpolation percentile (same definition as numpy's default)."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    k = (n - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


def distribution(values):
    """n/mean/median/p90/p99/min/max/stdev, or n=0 with null fields.

    stdev is the sample standard deviation (n-1); it is 0.0 for n == 1 and
    null for n == 0.
    """
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p99": None,
                "min": None, "max": None, "stdev": None}
    return {
        "n": n,
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "p90": percentile(vals, 90),
        "p99": percentile(vals, 99),
        "min": vals[0],
        "max": vals[-1],
        "stdev": statistics.stdev(vals) if n > 1 else 0.0,
    }


def summarize(values):
    """Distribution for each key of a list of dicts (nulls are skipped)."""
    keys = []
    for row in values:
        for k in row:
            if k not in keys and isinstance(row.get(k), (int, float)) and not isinstance(row.get(k), bool):
                keys.append(k)
    return {k: distribution([row.get(k) for row in values]) for k in keys}


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def git_provenance():
    head = run_cmd(["git", "rev-parse", "HEAD"], cwd=ROOT)
    branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT)
    porcelain = run_cmd(["git", "status", "--porcelain"], cwd=ROOT) or ""
    dirty_paths = [line[3:] for line in porcelain.splitlines() if line.strip()]
    return {"root": ROOT, "head": head, "branch": branch,
            "dirty": bool(dirty_paths), "dirty_paths": dirty_paths}


def load_manifest_module():
    path = os.path.join(ROOT, "scripts", "manifest.py")
    spec = importlib.util.spec_from_file_location("qwen4_manifest", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def engine_provenance():
    """Reuse scripts/manifest.py's engine section instead of re-probing."""
    try:
        mod = load_manifest_module()
        eng = mod.engine()
        return {"source": "scripts/manifest.py:engine()", **eng}
    except Exception as e:  # noqa: BLE001 - provenance must never abort a run
        return {"source": "scripts/manifest.py:engine()", "error": f"{type(e).__name__}: {e}"}


def machine_provenance():
    """Reuse benchmarks/machine-manifest.json; never re-probe the box."""
    text = read_text(MACHINE_MANIFEST)
    if text is None:
        return {"manifest_path": rel(MACHINE_MANIFEST), "available": False,
                "reason": "run scripts/manifest.py to record this machine"}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return {"manifest_path": rel(MACHINE_MANIFEST), "available": False,
                "reason": f"invalid JSON: {e}"}
    return {
        "manifest_path": rel(MACHINE_MANIFEST),
        "sha256": sha256_text(text),
        "available": True,
        "generated_by": data.get("generated_by"),
        "cpu": data.get("cpu"),
        "gpu": data.get("gpu"),
        "memory": data.get("memory"),
        "swap": data.get("swap"),
        "sysctls": data.get("sysctls"),
        "models_root": data.get("models_root"),
        "models": data.get("models"),
    }


def find_server_pids():
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        comm = read_text(f"/proc/{name}/comm")
        if comm and comm.strip() == "llama-server":
            pids.append(int(name))
    return sorted(pids)


def server_cmdline(pid):
    if not pid or not os.path.exists(f"/proc/{pid}/cmdline"):
        return ""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return " ".join(a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a)
    except OSError:
        return ""


VALUE_FLAGS = {
    "-m": "model", "--model": "model",
    "-c": "n_ctx", "--ctx-size": "n_ctx", "--ctx_size": "n_ctx",
    "-t": "n_threads", "--threads": "n_threads",
    "-ngl": "n_gpu_layers", "--n-gpu-layers": "n_gpu_layers",
    "-b": "batch_size", "--batch-size": "batch_size",
    "-ub": "ubatch_size", "--ubatch-size": "ubatch_size",
    "--n-cpu-moe": "n_cpu_moe", "-ncmoe": "n_cpu_moe",
    "-ctk": "cache_type_k", "-ctv": "cache_type_v",
    "-np": "parallel", "--parallel": "parallel",
    "--cache-reuse": "cache_reuse",
    "--host": "host", "--port": "port",
    "-fa": "flash_attn", "--flash-attn": "flash_attn",
    "-lm": "load_mode", "-lzm": "load_mode_zmq",
}
BOOL_FLAGS = {
    "--no-warmup": "no_warmup", "--jinja": "jinja", "--mlock": "mlock",
    "--no-mmap": "no_mmap", "--metrics": "metrics", "--verbose": "verbose",
    "--cont-batching": "cont_batching", "--no-cont-batching": "no_cont_batching",
}


def parse_server_flags(cmdline):
    """Best-effort flag map from a llama-server command line.

    Unknown tokens are kept in unparsed_tokens instead of being guessed at.
    """
    if not cmdline:
        return {"tokens": [], "flags": {}, "unparsed_tokens": []}
    try:
        tokens = shlex.split(cmdline)
    except ValueError:
        tokens = cmdline.split()
    flags = {}
    unparsed = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in VALUE_FLAGS and i + 1 < len(tokens):
            flags[VALUE_FLAGS[tok]] = tokens[i + 1]
            i += 2
        elif tok in BOOL_FLAGS:
            flags[BOOL_FLAGS[tok]] = True
            i += 1
        elif tok.startswith("--") and "=" in tok:
            key, val = tok.split("=", 1)
            if key in VALUE_FLAGS:
                flags[VALUE_FLAGS[key]] = val
            else:
                unparsed.append(tok)
            i += 1
        elif tok.startswith("-"):
            unparsed.append(tok)
            i += 1
        else:
            unparsed.append(tok)
            i += 1
    return {"tokens": tokens, "flags": flags, "unparsed_tokens": unparsed}


def server_provenance(args):
    pids = find_server_pids()
    pid = args.server_pid or (pids[0] if len(pids) == 1 else 0)
    cmdline = args.server_cmdline or server_cmdline(pid)
    parsed = parse_server_flags(cmdline)
    out = {
        "pid": pid or None,
        "pids_found": pids,
        "cmdline": cmdline or None,
        "cmdline_sha256": sha256_text(cmdline) if cmdline else None,
        "cmdline_source": "argument" if args.server_cmdline else ("/proc/<pid>/cmdline" if cmdline else "unavailable"),
        "launch_flags": parsed["flags"],
        "launch_tokens": parsed["tokens"],
        "unparsed_launch_tokens": parsed["unparsed_tokens"],
    }
    if not pid and not args.server_cmdline:
        out["reason"] = "no single llama-server process found; pass --server-pid or --server-cmdline"
    return out


# --------------------------------------------------------------------------
# endpoint helpers
# --------------------------------------------------------------------------

def endpoint_healthy(base, timeout=5):
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def http_json(url, payload=None, timeout=600):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get_props(base):
    try:
        props = http_json(base + "/props", timeout=10)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": f"{type(e).__name__}: {e}"}
    keep = ("model_path", "model_alias", "n_ctx", "n_batch", "n_ubatch", "n_threads",
            "total_slots", "chat_template", "build_info", "system_prompt")
    out = {k: props[k] for k in keep if k in props}
    if "chat_template" in out:
        out["chat_template_sha256"] = sha256_text(str(out.pop("chat_template")))
    out["available"] = True
    out["keys"] = sorted(props)
    return out


_tokenize_source = None


def tokenize(base, text):
    """Exact tokens from /tokenize, or a clearly-labelled approximation."""
    global _tokenize_source
    try:
        toks = http_json(base + "/tokenize", {"content": text}, timeout=600)["tokens"]
        _tokenize_source = "server /tokenize"
        return toks
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    except urllib.error.URLError:
        pass
    _tokenize_source = "approximation: len(text)//4 (server /tokenize unavailable)"
    return [0] * max(1, len(text) // 4)


def tokenize_with_source(base, text, cache):
    toks = tokenize(base, text)
    cache["source"] = _tokenize_source
    return toks


def stream_chat(base, payload, timeout=3600):
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    text = []
    usage = None
    timings = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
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
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    chunks += 1
                    text.append(piece)
    total = time.monotonic() - t0
    return {"ttft_s": ttft, "total_s": total, "chunks": chunks,
            "usage": usage, "timings": timings, "finish_reason": finish_reason,
            "text": "".join(text)}


# --------------------------------------------------------------------------
# resource sampling
# --------------------------------------------------------------------------

def proc_io(pid):
    if not pid:
        return {}
    kv = read_kv(f"/proc/{pid}/io")
    out = {}
    for k in ("read_bytes", "write_bytes", "rchar", "wchar", "syscr", "syscw"):
        if k in kv:
            try:
                out[k] = int(kv[k])
            except ValueError:
                pass
    return out


def disk_counters():
    """Sectors read/written per block device from /sys/block/<dev>/stat."""
    out = {}
    try:
        names = sorted(os.listdir("/sys/block"))
    except OSError:
        return out
    for name in names:
        stat = read_text(f"/sys/block/{name}/stat")
        if not stat:
            continue
        f = stat.split()
        if len(f) < 7:
            continue
        try:
            out[name] = {"read_sectors": int(f[2]), "write_sectors": int(f[6])}
        except ValueError:
            continue
    return out


def disk_delta(before, after, sector_size=512):
    """NVMe read/write byte deltas only; swap/zram is reported separately."""
    devs = {}
    total_r = total_w = 0
    for name in sorted(set(before) | set(after)):
        if not name.startswith("nvme"):
            continue
        b = before.get(name, {})
        a = after.get(name, {})
        r = max(a.get("read_sectors", 0) - b.get("read_sectors", 0), 0) * sector_size
        w = max(a.get("write_sectors", 0) - b.get("write_sectors", 0), 0) * sector_size
        if r or w:
            devs[name] = {"read_bytes": r, "write_bytes": w}
        total_r += r
        total_w += w
    return {"devices": devs, "read_bytes": total_r, "write_bytes": total_w}


def vmstat():
    kv = read_kv("/proc/vmstat")
    out = {}
    for k in ("pswpin", "pswpout", "pgmajfault"):
        try:
            out[k] = int(kv.get(k, 0))
        except ValueError:
            out[k] = 0
    return out


def swap_used_mib():
    mem = read_kv("/proc/meminfo")
    try:
        total = int(mem.get("SwapTotal", 0))
        free = int(mem.get("SwapFree", 0))
    except ValueError:
        return None
    return (total - free) / 1024


THERMAL_ROOT = "/sys/class/thermal"


def thermal_zones():
    zones = []
    try:
        names = sorted(os.listdir(THERMAL_ROOT))
    except OSError:
        return zones
    for name in names:
        if not name.startswith("thermal_zone"):
            continue
        typ = read_text(os.path.join(THERMAL_ROOT, name, "type"))
        temp = read_text(os.path.join(THERMAL_ROOT, name, "temp"))
        if not temp:
            continue
        try:
            zones.append({"zone": name, "type": (typ or "").strip(), "temp_c": int(temp) / 1000.0})
        except ValueError:
            continue
    return zones


def package_temp(zones):
    pkg = [z["temp_c"] for z in zones
           if any(w in z["type"].lower() for w in ("pkg", "package", "coretemp", "cpu"))]
    vals = pkg or [z["temp_c"] for z in zones]
    return max(vals) if vals else None


THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap",
    0x8: "hw_slowdown", 0x10: "hw_thermal_slowdown", 0x20: "hw_power_brake_slowdown",
    0x40: "display_clocks_setting", 0x80: "hw_slowdown_multi",
}
THERMAL_MASK = 0x4 | 0x8 | 0x10 | 0x20


def parse_throttle(raw):
    raw = (raw or "").strip()
    mask = None
    if raw.lower().startswith("0x"):
        try:
            mask = int(raw, 16)
        except ValueError:
            mask = None
    reasons = [name for bit, name in THROTTLE_BITS.items() if mask is not None and mask & bit]
    return {"raw": raw or None, "mask": f"0x{mask:016x}" if mask is not None else None,
            "reasons": reasons,
            "thermal_or_power": bool(mask is not None and mask & THERMAL_MASK)}


def nvidia_query(fields):
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    out = run_cmd(cmd, timeout=5)
    if not out:
        return {}
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    res = {}
    for key, val in zip(fields, vals):
        try:
            res[key] = float(val)
        except ValueError:
            res[key] = val
    return res


def gpu_state():
    q = nvidia_query(["memory.used", "utilization.gpu", "temperature.gpu", "power.draw",
                      "clocks_throttle_reasons.active"])
    out = {}
    if "memory.used" in q:
        out["vram_mib"] = q["memory.used"]
    if "utilization.gpu" in q:
        out["gpu_util"] = q["utilization.gpu"]
    if "temperature.gpu" in q:
        out["gpu_temp_c"] = q["temperature.gpu"]
    if "power.draw" in q:
        out["gpu_watt"] = q["power.draw"]
    out["throttle"] = parse_throttle(str(q.get("clocks_throttle_reasons.active", "")))
    return out


class Sampler(threading.Thread):
    """Samples VRAM, temperatures, throttle state, RSS and swap during a run."""

    def __init__(self, server_pid, interval=0.5):
        super().__init__(daemon=True)
        self.server_pid = server_pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []

    def run(self):
        t0 = time.monotonic()
        while True:
            s = {"t_s": time.monotonic() - t0}
            mem = read_kv("/proc/meminfo")
            try:
                s["ram_avail_mib"] = int(mem.get("MemAvailable", 0)) / 1024
                s["swap_used_mib"] = (int(mem.get("SwapTotal", 0)) - int(mem.get("SwapFree", 0))) / 1024
            except ValueError:
                pass
            if self.server_pid and os.path.exists(f"/proc/{self.server_pid}/status"):
                st = read_kv(f"/proc/{self.server_pid}/status")
                for src, dst in (("VmRSS", "server_rss_mib"), ("VmHWM", "server_hwm_mib"),
                                 ("VmSwap", "server_swap_mib")):
                    if src in st:
                        try:
                            s[dst] = int(st[src]) / 1024
                        except ValueError:
                            pass
            s.update(gpu_state())
            zones = thermal_zones()
            pt = package_temp(zones)
            if pt is not None:
                s["cpu_package_c"] = pt
            self.samples.append(s)
            if self.stop_event.wait(self.interval):
                break

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)

    def summary(self):
        out = {}
        if not self.samples:
            return out
        for key in ("vram_mib", "server_rss_mib", "server_hwm_mib", "server_swap_mib",
                    "ram_avail_mib", "swap_used_mib", "gpu_temp_c", "gpu_watt",
                    "gpu_util", "cpu_package_c"):
            vals = [s[key] for s in self.samples if isinstance(s.get(key), (int, float))]
            if vals:
                out[key + "_max"] = max(vals)
                out[key + "_min"] = min(vals)
        masks = [s["throttle"]["mask"] for s in self.samples
                 if s.get("throttle", {}).get("mask")]
        out["throttle_masks_seen"] = sorted(set(masks))
        out["throttle_thermal_or_power_seen"] = any(
            s.get("throttle", {}).get("thermal_or_power") for s in self.samples)
        out["samples"] = len(self.samples)
        return out


# --------------------------------------------------------------------------
# conditions
# --------------------------------------------------------------------------

def evict_checkpoint_pages(paths, drop_caches=False):
    """Drop clean page-cache pages for the checkpoint files (cold weights)."""
    results = []
    for path in paths:
        entry = {"path": path, "fadvise_dontneed": False}
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                entry["fadvise_dontneed"] = True
            finally:
                os.close(fd)
        except OSError as e:
            entry["error"] = f"{type(e).__name__}: {e}"
        results.append(entry)
    dropped = None
    if drop_caches:
        try:
            with open("/proc/sys/vm/drop_caches", "w") as f:
                f.write("3\n")
            dropped = True
        except OSError as e:
            dropped = f"{type(e).__name__}: {e}"
    return {"method": "posix_fadvise(POSIX_FADV_DONTNEED) on checkpoint files"
                     + (" + /proc/sys/vm/drop_caches=3" if drop_caches else ""),
            "files": results,
            "drop_caches": dropped,
            "ok": all(r.get("fadvise_dontneed") for r in results) and bool(results)}


def warmup_request(base, model, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": "warmup"}],
               "max_tokens": 1, "temperature": 0, "stream": False}
    t0 = time.monotonic()
    try:
        http_json(base + "/v1/chat/completions", payload, timeout=timeout)
        return {"ok": True, "seconds": time.monotonic() - t0}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "seconds": time.monotonic() - t0,
                "error": f"{type(e).__name__}: {e}"}


def prime_kv(base, model, prompt, timeout):
    """Prefill the exact prompt so the measured runs can reuse warm KV."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 1, "temperature": 0, "stream": False}
    t0 = time.monotonic()
    try:
        j = http_json(base + "/v1/chat/completions", payload, timeout=timeout)
        timings = j.get("timings") or {}
        return {"ok": True, "seconds": time.monotonic() - t0,
                "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens"),
                "cache_n": timings.get("cache_n")}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "seconds": time.monotonic() - t0,
                "error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------

def timing_fields(result, prompt_tokens):
    usage = result.get("usage") or {}
    timings = result.get("timings") or {}
    gen = usage.get("completion_tokens") or result.get("chunks") or 0
    prompt_n = usage.get("prompt_tokens") or prompt_tokens
    cached = timings.get("cache_n")
    if cached is None:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    ttft = result.get("ttft_s")
    total = result.get("total_s")
    prefill_s = timings.get("prompt_ms", 0) / 1000.0 if timings.get("prompt_ms") else ttft
    decode_s = timings.get("predicted_ms", 0) / 1000.0 if timings.get("predicted_ms") else (
        max(total - ttft, 0.0) if total is not None and ttft is not None else None)
    mostly_cached = cached >= 0.5 * max(prompt_n, 1)
    if mostly_cached:
        prefill_tps = None
    elif timings.get("prompt_per_second"):
        prefill_tps = timings["prompt_per_second"]
    elif ttft:
        prefill_tps = max(prompt_n - cached, 1) / ttft
    else:
        prefill_tps = None
    if timings.get("predicted_per_second"):
        decode_tps = timings["predicted_per_second"]
    elif ttft is not None and total is not None and gen > 1:
        decode_tps = (gen - 1) / max(total - ttft, 1e-9)
    else:
        decode_tps = None
    return {
        "ttft_s": ttft,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "total_s": total,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "e2e_tps": (gen / total) if total else None,
        "prompt_tokens": prompt_n,
        "generated_tokens": gen,
        "cached_prefix_tokens": cached,
        "prefill_mostly_cached": mostly_cached,
    }


def measure_run(base, payload, prompt_tokens, condition, index, model_files,
                server_pid, args):
    preparation = {}
    if condition == "cold_weights":
        preparation = evict_checkpoint_pages([os.path.abspath(p) for p in model_files],
                                             args.drop_caches)

    io_before = proc_io(server_pid)
    disk_before = disk_counters()
    vm_before = vmstat()
    swap_before = swap_used_mib()
    gpu_before = gpu_state()
    zones_before = thermal_zones()
    sampler = Sampler(server_pid, args.sample_interval)
    sampler.start()
    started = utc_now()
    try:
        result = stream_chat(base, payload, timeout=args.timeout)
    finally:
        sampler.stop()
    io_after = proc_io(server_pid)
    disk_after = disk_counters()
    vm_after = vmstat()
    swap_after = swap_used_mib()
    gpu_after = gpu_state()
    zones_after = thermal_zones()

    timing = timing_fields(result, prompt_tokens)
    proc_delta = {k: io_after.get(k, 0) - io_before.get(k, 0)
                  for k in ("read_bytes", "write_bytes", "rchar", "wchar", "syscr", "syscw")
                  if k in io_after and k in io_before}
    vm_delta = {k: vm_after.get(k, 0) - vm_before.get(k, 0)
                for k in ("pswpin", "pswpout", "pgmajfault")}
    page = os.sysconf("SC_PAGE_SIZE")
    status = read_kv(f"/proc/{server_pid}/status") if server_pid else {}
    try:
        hwm = int(status.get("VmHWM", 0)) / 1024 if status.get("VmHWM") else None
    except ValueError:
        hwm = None
    sample_summary = sampler.summary()
    throttle_before = gpu_before.get("throttle", {})
    throttle_after = gpu_after.get("throttle", {})
    masks = set(sample_summary.get("throttle_masks_seen") or [])
    if throttle_before.get("mask"):
        masks.add(throttle_before["mask"])
    if throttle_after.get("mask"):
        masks.add(throttle_after["mask"])
    reasons = set()
    for m in masks:
        try:
            mask = int(m, 16)
        except (TypeError, ValueError):
            continue
        reasons.update(name for bit, name in THROTTLE_BITS.items() if mask & bit)

    resources = {
        "server_pid": server_pid or None,
        "peak_rss_mib_sampled": sample_summary.get("server_rss_mib_max"),
        "peak_rss_mib_lifetime_hwm": hwm,
        "server_swap_mib_max": sample_summary.get("server_swap_mib_max"),
        "vram_mib_max": sample_summary.get("vram_mib_max"),
        "vram_mib_min": sample_summary.get("vram_mib_min"),
        "ram_avail_mib_min": sample_summary.get("ram_avail_mib_min"),
        "swap_used_mib_before": swap_before,
        "swap_used_mib_after": swap_after,
        "swap_used_mib_max": sample_summary.get("swap_used_mib_max"),
        "pswpin_pages": vm_delta["pswpin"],
        "pswpout_pages": vm_delta["pswpout"],
        "pswpin_bytes": vm_delta["pswpin"] * page,
        "pswpout_bytes": vm_delta["pswpout"] * page,
        "major_faults": vm_delta["pgmajfault"],
        "nvme": disk_delta(disk_before, disk_after),
        "proc_io": proc_delta,
        "temperature_c": {
            "cpu_package_before": package_temp(zones_before),
            "cpu_package_after": package_temp(zones_after),
            "cpu_package_max_sampled": sample_summary.get("cpu_package_c_max"),
            "gpu_before": gpu_before.get("gpu_temp_c"),
            "gpu_after": gpu_after.get("gpu_temp_c"),
            "gpu_max_sampled": sample_summary.get("gpu_temp_c_max"),
        },
        "thermal_zones_before": zones_before,
        "thermal_zones_after": zones_after,
        "throttle": {
            "gpu_before": throttle_before,
            "gpu_after": throttle_after,
            "masks_seen": sorted(masks),
            "reasons_seen": sorted(reasons),
            "thermal_or_power_observed": bool(
                sample_summary.get("throttle_thermal_or_power_seen")
                or throttle_before.get("thermal_or_power")
                or throttle_after.get("thermal_or_power")),
        },
        "samples": sample_summary.get("samples", 0),
    }
    if args.keep_samples:
        resources["sample_series"] = sampler.samples

    return {
        "index": index,
        "condition": condition,
        "started_at_utc": started,
        "preparation": preparation,
        "latency": {k: timing[k] for k in ("ttft_s", "prefill_s", "decode_s", "total_s")},
        "tokens": {"prompt": timing["prompt_tokens"],
                   "generated": timing["generated_tokens"],
                   "cached_prefix": timing["cached_prefix_tokens"]},
        "throughput": {"prefill_tps": timing["prefill_tps"],
                       "decode_tps": timing["decode_tps"],
                       "e2e_tps": timing["e2e_tps"],
                       "prefill_mostly_cached": timing["prefill_mostly_cached"]},
        "usage": result.get("usage"),
        "timings": result.get("timings"),
        "finish_reason": result.get("finish_reason"),
        "response": {"text": result.get("text", ""),
                     "sha256": sha256_text(result.get("text", "")),
                     "chars": len(result.get("text", ""))},
        "resources": resources,
    }


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def checkpoint_info(model_files, manifest, provided_hashes, do_hash):
    models = manifest.get("models") or []
    entries = []
    for path in model_files:
        ap = os.path.abspath(path)
        entry = {"path": ap, "bytes": None, "sha256": None, "hash_source": "unavailable"}
        try:
            entry["bytes"] = os.path.getsize(ap)
        except OSError as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            entries.append(entry)
            continue
        if ap in provided_hashes:
            entry["sha256"] = provided_hashes[ap]
            entry["hash_source"] = "provided (--model-sha256)"
        else:
            match = None
            for m in models:
                mpath = m.get("path") or ""
                name = os.path.basename(mpath)
                if name and (os.path.basename(ap) == name or ap.endswith(mpath)):
                    match = m
                    break
            if match and match.get("sha256"):
                entry["sha256"] = match["sha256"]
                entry["hash_source"] = "benchmarks/machine-manifest.json"
            elif do_hash:
                entry["sha256"] = sha256_file(ap)
                entry["hash_source"] = "computed now (--hash-model)"
            else:
                entry["hash_source"] = "unavailable"
                entry["reason"] = ("no hash in machine-manifest.json; pass --hash-model "
                                   "or scripts/manifest.py --hash")
        entries.append(entry)
    return entries


def checkpoint_doc(model_files, machine, provided, do_hash):
    doc = {"model_files": checkpoint_info(model_files, machine, provided, do_hash)}
    if not model_files:
        doc["reason"] = ("no --model-file and no server -m path; the checkpoint is "
                        "unidentified for this run")
    return doc


def build_prompt(base, args, token_cache):
    prompt = args.prompt
    if args.prompt_file:
        prompt = read_text(args.prompt_file)
        if prompt is None:
            raise SystemExit(f"cannot read --prompt-file {args.prompt_file}")
    info = {"text": prompt, "sha256": sha256_text(prompt), "context_target": args.context or None,
            "filler_sha256": sha256_text(FILLER) if args.context else None}
    if not args.context:
        toks = tokenize_with_source(base, prompt, token_cache)
        info["tokens"] = len(toks)
        return prompt, info
    target = max(args.context - args.max_tokens, 1)
    body = prompt + "\n\nReference material:\n"
    n = len(tokenize_with_source(base, body, token_cache))
    filler_tokens = len(tokenize_with_source(base, FILLER, token_cache))
    while n + filler_tokens <= target:
        body += FILLER
        n += filler_tokens
    info.update({"text": body, "sha256": sha256_text(body), "tokens": len(tokenize_with_source(base, body, token_cache)),
                 "padding_target_tokens": target, "padding_tokens": n})
    return body, info


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

SCHEMA_SKELETON = {
    "schema": SCHEMA,
    "schema_version": SCHEMA_VERSION,
    "generated_at_utc": "<UTC timestamp>",
    "generator": {"script": "scripts/bench_api.py", "argv": ["<exact argv>"], "cwd": "<cwd>"},
    "provenance": {
        "repo": {"root": "<repo>", "head": "<sha>", "branch": "<branch>", "dirty": "<bool>", "dirty_paths": []},
        "engine": {"source": "scripts/manifest.py:engine()", "path": "engines/llama.cpp", "version": "<x.y.z>", "commit": "<sha>", "dirty": "<bool>"},
        "machine": {"manifest_path": "benchmarks/machine-manifest.json", "available": "<bool>"},
        "server": {"pid": "<pid>", "cmdline": "<cmdline>", "launch_flags": {}, "unparsed_launch_tokens": []},
        "command_line": "<argv joined>",
    },
    "inputs": {
        "checkpoint": {"model_files": [{"path": "<gguf>", "bytes": "<int>", "sha256": "<hex or null>", "hash_source": "<source>"}]},
        "prompt": {"text": "<exact prompt>", "sha256": "<hex>", "tokens": "<int>", "tokenizer_source": "<source>"},
        "generation": {"temperature": 0, "seed": "<int>", "n_predict": "<int>", "n_ctx": "<int>",
                       "batch_size": "<int>", "ubatch_size": "<int>", "n_threads": "<int>",
                       "offload": {"n_gpu_layers": "<int>", "n_cpu_moe": "<int>"},
                       "thinking": "<bool>", "request": {"<exact request payload>": "<value>"}},
    },
    "conditions": [{
        "name": "cold_weights | warm_weights | warm_kv",
        "verified": "<bool>",
        "verification": {},
        "preparation": {},
        "runs": [{"index": "<int>", "latency": {}, "tokens": {}, "throughput": {},
                  "resources": {}, "response": {}}],
        "summary": {"n": "<int>", "metrics": {"<metric>": {"n": "<int>", "mean": "<float>",
                    "median": "<float>", "p90": "<float>", "p99": "<float>", "min": "<float>",
                    "max": "<float>", "stdev": "<float>"}}},
    }],
    "environment": {"started_at_utc": "<UTC>", "finished_at_utc": "<UTC>",
                    "gpu_before": {}, "gpu_after": {}, "thermal_zones_before": [],
                    "thermal_zones_after": []},
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Benchmark an OpenAI-compatible llama-server endpoint and record "
                    "reproducible, condition-separated results.",
        epilog="Conditions are never averaged together. Result schema: "
               f"{SCHEMA} v{SCHEMA_VERSION}.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--prompt-file", default="", help="read the prompt from a file")
    ap.add_argument("--context", type=int, default=0,
                    help="pad the prompt until prompt+generation is about this many tokens")
    ap.add_argument("--max-tokens", type=int, default=128, help="n_predict")
    ap.add_argument("--runs", type=int, default=1, help="measured runs per condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--condition", action="append", choices=CONDITIONS,
                    help="repeatable; default warm_weights. Each condition is summarised separately.")
    ap.add_argument("--model-file", action="append", default=[],
                    help="checkpoint file; repeatable. Default: the server's -m path.")
    ap.add_argument("--model-sha256", action="append", default=[], metavar="PATH=HEX",
                    help="record a known checkpoint hash instead of hashing")
    ap.add_argument("--hash-model", action="store_true",
                    help="hash checkpoint files now when the machine manifest has no hash")
    ap.add_argument("--drop-caches", action="store_true",
                    help="also write /proc/sys/vm/drop_caches=3 for cold weights (needs root)")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--server-cmdline", default="", help="record a launch command when the pid is unknown")
    ap.add_argument("--n-threads", type=int, default=0, help="override the recorded thread count")
    ap.add_argument("--n-ctx", type=int, default=0, help="override the recorded context size")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--ubatch-size", type=int, default=0)
    ap.add_argument("--n-gpu-layers", type=int, default=None)
    ap.add_argument("--n-cpu-moe", type=int, default=None)
    ap.add_argument("--sample-interval", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--keep-samples", action="store_true", help="store the raw resource sample series")
    ap.add_argument("--json-out", default="", help="write the result document here")
    ap.add_argument("--label", default="")
    ap.add_argument("--print-schema", action="store_true", help="print the result layout and exit")
    args = ap.parse_args(argv)

    if args.print_schema:
        print(json.dumps(SCHEMA_SKELETON, indent=2))
        return 0

    base = args.url.rstrip("/")
    if not endpoint_healthy(base):
        print(f"endpoint {base} is not healthy (GET {base}/health); start llama-server first",
              file=sys.stderr)
        return 2
    conditions = args.condition or ["warm_weights"]
    started = utc_now()
    gpu_before = gpu_state()
    zones_before = thermal_zones()

    machine = machine_provenance()
    engine = engine_provenance()
    repo = git_provenance()
    server = server_provenance(args)
    props = get_props(base)
    launch = server["launch_flags"]

    model_files = list(args.model_file)
    if not model_files and launch.get("model"):
        model_files = [launch["model"]]
    provided = {}
    for item in args.model_sha256:
        if "=" not in item:
            raise SystemExit("--model-sha256 expects PATH=HEX")
        p, h = item.split("=", 1)
        provided[os.path.abspath(p)] = h

    token_cache = {}
    prompt, prompt_info = build_prompt(base, args, token_cache)

    n_ctx = args.n_ctx or props.get("n_ctx") or launch.get("n_ctx")
    batch = args.batch_size or props.get("n_batch") or launch.get("batch_size")
    ubatch = args.ubatch_size or props.get("n_ubatch") or launch.get("ubatch_size")
    threads = args.n_threads or props.get("n_threads") or launch.get("n_threads")
    ngl = args.n_gpu_layers if args.n_gpu_layers is not None else launch.get("n_gpu_layers")
    ncmoe = args.n_cpu_moe if args.n_cpu_moe is not None else launch.get("n_cpu_moe")

    generation = {
        "temperature": 0,
        "seed": args.seed,
        "n_predict": args.max_tokens,
        "n_ctx": int(n_ctx) if n_ctx not in (None, "") else None,
        "batch_size": int(batch) if batch not in (None, "") else None,
        "ubatch_size": int(ubatch) if ubatch not in (None, "") else None,
        "n_threads": int(threads) if threads not in (None, "") else None,
        "offload": {"n_gpu_layers": int(ngl) if ngl not in (None, "") else None,
                    "n_cpu_moe": int(ncmoe) if ncmoe not in (None, "") else None},
        "thinking": not args.no_thinking,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": args.seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.no_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    generation["request"] = payload

    doc = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": started,
        "generator": {"script": "scripts/bench_api.py",
                      "argv": list(sys.argv if argv is None else [sys.argv[0], *argv]),
                      "cwd": os.getcwd()},
        "provenance": {
            "repo": repo,
            "engine": engine,
            "machine": machine,
            "server": server,
            "command_line": " ".join(shlex.quote(a) for a in (sys.argv if argv is None else [sys.argv[0], *argv])),
        },
        "inputs": {
            "checkpoint": checkpoint_doc(model_files, machine, provided, args.hash_model),
            "prompt": {**prompt_info, "tokenizer_source": token_cache.get("source")},
            "generation": generation,
            "server_props": props,
        },
        "conditions": [],
        "environment": {"started_at_utc": started, "gpu_before": gpu_before,
                        "thermal_zones_before": zones_before},
        "label": args.label or None,
    }

    for condition in conditions:
        prep: dict = {}
        if condition == "warm_weights":
            prep = {"warmup": warmup_request(base, args.model, args.timeout)}
        elif condition == "warm_kv":
            prep = {"kv_prime": prime_kv(base, args.model, prompt, args.timeout)}
        elif condition == "cold_weights":
            prep = {"note": "checkpoint page cache is evicted before every measured run",
                    "drop_caches_requested": args.drop_caches}

        runs = []
        for i in range(args.runs):
            run = measure_run(base, payload, prompt_info["tokens"], condition, i,
                              model_files, server["pid"] or 0, args)
            runs.append(run)
            lat = run["latency"]
            tp = run["throughput"]
            res = run["resources"]
            print(f"[{args.label or condition}] run {i + 1}/{args.runs} ctx={run['tokens']['prompt']} tok  "
                  f"ttft={lat['ttft_s'] if lat['ttft_s'] is None else round(lat['ttft_s'], 3)}s  "
                  f"pp={None if tp['prefill_tps'] is None else round(tp['prefill_tps'], 1)} t/s  "
                  f"decode={None if tp['decode_tps'] is None else round(tp['decode_tps'], 2)} t/s  "
                  f"total={round(lat['total_s'], 2) if lat['total_s'] else None}s  "
                  f"vram_max={res['vram_mib_max']} MiB  rss_peak={res['peak_rss_mib_sampled']} MiB  "
                  f"nvme_read={res['nvme']['read_bytes']} B  swap_max={res['swap_used_mib_max']} MiB",
                  flush=True)
            if i == 0:
                print("--- sample output ---")
                print(run["response"]["text"][:600])
                print("---------------------")

        metric_rows = []
        for run in runs:
            metric_rows.append({
                "ttft_s": run["latency"]["ttft_s"],
                "prefill_s": run["latency"]["prefill_s"],
                "decode_s": run["latency"]["decode_s"],
                "total_s": run["latency"]["total_s"],
                "prefill_tps": run["throughput"]["prefill_tps"],
                "decode_tps": run["throughput"]["decode_tps"],
                "e2e_tps": run["throughput"]["e2e_tps"],
                "vram_mib_max": run["resources"]["vram_mib_max"],
                "peak_rss_mib_sampled": run["resources"]["peak_rss_mib_sampled"],
                "swap_used_mib_max": run["resources"]["swap_used_mib_max"],
                "nvme_read_bytes": run["resources"]["nvme"]["read_bytes"],
                "nvme_write_bytes": run["resources"]["nvme"]["write_bytes"],
                "pswpin_bytes": run["resources"]["pswpin_bytes"],
                "pswpout_bytes": run["resources"]["pswpout_bytes"],
                "gpu_temp_c_max": run["resources"]["temperature_c"]["gpu_max_sampled"],
                "cpu_package_c_max": run["resources"]["temperature_c"]["cpu_package_max_sampled"],
            })
        cached = [r["tokens"]["cached_prefix"] for r in runs]
        if condition == "warm_kv":
            verified = bool(prep.get("kv_prime", {}).get("ok")) and all(
                c >= 0.5 * max(r["tokens"]["prompt"], 1) for c, r in zip(cached, runs))
            verification = {"rule": "every measured run reused >= 50% of the prompt from KV cache",
                            "cached_prefix_tokens": cached,
                            "prompt_tokens": [r["tokens"]["prompt"] for r in runs]}
        elif condition == "warm_weights":
            verified = bool(prep.get("warmup", {}).get("ok"))
            verification = {"rule": "model warmed by a one-token request before measuring",
                            "cached_prefix_tokens": cached}
        else:
            verified = all(r["preparation"].get("ok") for r in runs)
            verification = {"rule": "checkpoint page cache evicted before every run",
                            "cached_prefix_tokens": cached,
                            "note": "KV prefix reuse is reported per run; it is not mixed into a weights average"}

        doc["conditions"].append({
            "name": condition,
            "verified": verified,
            "verification": verification,
            "preparation": prep,
            "runs": runs,
            "summary": {"n": len(runs), "metrics": summarize(metric_rows)},
        })

    doc["environment"]["finished_at_utc"] = utc_now()
    doc["environment"]["gpu_after"] = gpu_state()
    doc["environment"]["thermal_zones_after"] = thermal_zones()

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(out_dir, exist_ok=True)
        tmp = args.json_out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp, args.json_out)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
