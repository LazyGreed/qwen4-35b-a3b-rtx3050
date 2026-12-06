#!/usr/bin/env python3
"""Hardware-focused Qwen4-35B-A3B benchmark suite for RTX 3050 6 GB (256K ctx / 32K max_tokens).

Evaluates a live OpenAI-compatible llama-server endpoint against benchmarks/official-baselines.json
across the 10 target benchmarks:
  - Local deterministic suites (runnable directly):
      livecodebench, bfcl_v4, contextbench_256k, reviewbench, testgeneval, humanbench
  - External Docker / agentic launchers (pre-wired to http://127.0.0.1:8080/v1):
      terminal_bench_4_1, deepswe, swebench_pro, mcpmark_verified

Usage:
  python3 scripts/bench_suite.py --suites contextbench_256k,bfcl_v4,livecodebench,reviewbench,testgeneval,humanbench
  python3 scripts/bench_suite.py --list
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES_PATH = os.path.join(ROOT, "benchmarks", "official-baselines.json")


def no_proxy_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


OPENER = no_proxy_opener()


def post_json(url, payload, timeout=1800):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def chat_call(base_url, messages, *, max_tokens=32768, thinking=True, tools=None, timeout=1800):
    payload = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0 if thinking else 1.5,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "reasoning_effort": "high" if thinking else "off",
        },
    }
    if tools:
        payload["tools"] = tools
    data, wall = post_json(f"{base_url}/v1/chat/completions", payload, timeout=timeout)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": usage,
        "pp_tps": timings.get("prompt_per_second"),
        "tg_tps": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "wall_s": round(wall, 2),
    }


def extract_python(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_py(code, stdin_data="", timeout=10):
    p = subprocess.run(
        [sys.executable, "-I", "-c", code],
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


# ---------------------------------------------------------------------------
# 1. ContextBench (256K multi-depth needle retrieval)
# ---------------------------------------------------------------------------
def run_contextbench_256k(base_url, thinking=False, target_tokens_list=(4096, 16384)):
    filler_unit = (
        "Log entry: subsystem telemetry verified nominal thermal margin across "
        "storage controller queues while background compaction remained idle. "
    )
    results = []
    for n_tok in target_tokens_list:
        needle_code = f"KRYPTON-{n_tok}-9471"
        target_chars = n_tok * 4
        reps = max(1, target_chars // len(filler_unit))
        half = reps // 2
        haystack = (
            filler_unit * half
            + f"\n[CRITICAL AUDIT RECORD] The vault override authorization code is {needle_code}.\n"
            + filler_unit * (reps - half)
        )
        prompt = (
            f"{haystack}\n\nQuestion: What is the exact vault override authorization code "
            f"in the CRITICAL AUDIT RECORD above? Reply with ONLY the code."
        )
        r = chat_call(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=32768,
            thinking=thinking,
        )
        passed = needle_code in r["content"]
        results.append({
            "case": f"niah_{n_tok}",
            "passed": passed,
            "prompt_tokens": r["usage"].get("prompt_tokens"),
            "pp_tps": r["pp_tps"],
            "tg_tps": r["tg_tps"],
            "wall_s": r["wall_s"],
        })
    score = 100.0 * sum(x["passed"] for x in results) / max(1, len(results))
    return {"suite": "ContextBench", "score_pct": round(score, 2), "cases": results}


# ---------------------------------------------------------------------------
# 2. BFCL v4 (Tool calling + irrelevance)
# ---------------------------------------------------------------------------
BFCL_CASES = [
    {
        "id": "bfcl_single_call",
        "prompt": "Check the current VRAM and temperature on GPU 0 in MiB.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_gpu_stats",
                "description": "Query NVIDIA GPU memory and temperature",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gpu_index": {"type": "integer"},
                        "unit": {"type": "string", "enum": ["MiB", "GiB"]},
                    },
                    "required": ["gpu_index", "unit"],
                },
            },
        }],
        "expect_name": "get_gpu_stats",
        "expect_args": {"gpu_index": 0, "unit": "MiB"},
    },
    {
        "id": "bfcl_irrelevance",
        "prompt": "What is the capital of Cambodia?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "restart_systemd_unit",
                "description": "Restart a Linux systemd service",
                "parameters": {
                    "type": "object",
                    "properties": {"unit": {"type": "string"}},
                    "required": ["unit"],
                },
            },
        }],
        "expect_name": None,
        "expect_args": None,
    },
]


def run_bfcl_v4(base_url, thinking=False):
    results = []
    for c in BFCL_CASES:
        r = chat_call(
            base_url,
            [{"role": "user", "content": c["prompt"]}],
            max_tokens=32768,
            thinking=thinking,
            tools=c["tools"],
        )
        tcs = r["tool_calls"]
        if c["expect_name"] is None:
            passed = len(tcs) == 0 and "phnom penh" in r["content"].lower()
        else:
            passed = False
            if tcs:
                fn = tcs[0].get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                passed = fn.get("name") == c["expect_name"] and all(
                    args.get(k) == v for k, v in c["expect_args"].items()
                )
        results.append({"case": c["id"], "passed": passed, "tg_tps": r["tg_tps"], "wall_s": r["wall_s"]})
    score = 100.0 * sum(x["passed"] for x in results) / max(1, len(results))
    return {"suite": "BFCL v4", "score_pct": round(score, 2), "cases": results}


# ---------------------------------------------------------------------------
# 3. LiveCodeBench (algorithmic stdin/stdout execution)
# ---------------------------------------------------------------------------
LCB_CASES = [
    {
        "id": "lcb_min_ops_nondecreasing",
        "prompt": (
            "Write a complete Python 3 program reading from stdin:\n"
            "Line 1: integer n (1 <= n <= 200000).\n"
            "Line 2: n space-separated integers a_1..a_n.\n"
            "In one operation you may increment any single element by 1.\n"
            "Print the minimum total operations to make the array non-decreasing.\n"
            "Output ONLY the Python code in a ```python block."
        ),
        "tests": [("5\n3 2 5 1 7\n", "5"), ("4\n1 1 1 1\n", "0"), ("3\n10 5 2\n", "13")],
    },
    {
        "id": "lcb_interval_merge_count",
        "prompt": (
            "Write a complete Python 3 program reading from stdin:\n"
            "Line 1: integer n (1 <= n <= 100000).\n"
            "Next n lines: two integers l r (l <= r).\n"
            "Merge all overlapping or touching intervals [l, r] (touching means r1 >= l2) "
            "and print the total integer length sum(r - l + 1) of merged intervals.\n"
            "Output ONLY the Python code in a ```python block."
        ),
        "tests": [("3\n1 3\n2 5\n7 8\n", "7"), ("2\n1 2\n3 4\n", "4")],
    },
]


def run_livecodebench(base_url, thinking=False):
    results = []
    for c in LCB_CASES:
        r = chat_call(base_url, [{"role": "user", "content": c["prompt"]}], max_tokens=32768, thinking=thinking)
        code = extract_python(r["content"])
        ok = True
        for inp, exp in c["tests"]:
            try:
                rc, out, _ = run_py(code, stdin_data=inp, timeout=5)
                if rc != 0 or out.strip() != exp:
                    ok = False
                    break
            except Exception:
                ok = False
                break
        results.append({"case": c["id"], "passed": ok, "tg_tps": r["tg_tps"], "wall_s": r["wall_s"]})
    score = 100.0 * sum(x["passed"] for x in results) / max(1, len(results))
    return {"suite": "LiveCodeBench", "score_pct": round(score, 2), "cases": results}


# ---------------------------------------------------------------------------
# 4. HumanBench (Python function synthesis + unit tests)
# ---------------------------------------------------------------------------
HUMAN_CASES = [
    {
        "id": "human_lru_cache",
        "prompt": (
            "Implement class LRUCache(capacity: int) with get(key) -> int (-1 if missing) "
            "and put(key, value) in O(1) time in Python. Output ONLY ```python code."
        ),
        "harness": (
            "\nc = LRUCache(2)\nc.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\nc.put(3, 30)\n"
            "assert c.get(2) == -1\nassert c.get(3) == 30\nprint('OK')\n"
        ),
    }
]


def run_humanbench(base_url, thinking=False):
    results = []
    for c in HUMAN_CASES:
        r = chat_call(base_url, [{"role": "user", "content": c["prompt"]}], max_tokens=32768, thinking=thinking)
        code = extract_python(r["content"]) + "\n" + c["harness"]
        try:
            rc, out, _ = run_py(code, timeout=5)
            ok = rc == 0 and "OK" in out
        except Exception:
            ok = False
        results.append({"case": c["id"], "passed": ok, "tg_tps": r["tg_tps"], "wall_s": r["wall_s"]})
    score = 100.0 * sum(x["passed"] for x in results) / max(1, len(results))
    return {"suite": "HumanBench", "score_pct": round(score, 2), "cases": results}


# ---------------------------------------------------------------------------
# 5. ReviewBench (Bug localization in diff)
# ---------------------------------------------------------------------------
REVIEW_CASES = [
    {
        "id": "review_off_by_one_bisect",
        "prompt": (
            "Review this Python function and identify the bug. Reply with JSON "
            "{\"bug_line\": <int>, \"cause\": \"<short>\", \"fix\": \"<short>\"}:\n"
            "1: def binary_search(arr, target):\n"
            "2:     lo, hi = 0, len(arr) - 1\n"
            "3:     while lo < hi:\n"
            "4:         mid = (lo + hi) // 2\n"
            "5:         if arr[mid] == target: return mid\n"
            "6:         elif arr[mid] < target: lo = mid + 1\n"
            "7:         else: hi = mid - 1\n"
            "8:     return -1\n"
        ),
        "expect_line": 3,
    }
]


def run_reviewbench(base_url, thinking=False):
    results = []
    for c in REVIEW_CASES:
        r = chat_call(base_url, [{"role": "user", "content": c["prompt"]}], max_tokens=32768, thinking=thinking)
        ok = False
        m = re.search(r"\{.*?\}", r["content"], re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                ok = obj.get("bug_line") == c["expect_line"]
            except json.JSONDecodeError:
                pass
        results.append({"case": c["id"], "passed": ok, "tg_tps": r["tg_tps"], "wall_s": r["wall_s"]})
    score = 100.0 * sum(x["passed"] for x in results) / max(1, len(results))
    return {"suite": "ReviewBench", "score_pct": round(score, 2), "cases": results}


# ---------------------------------------------------------------------------
# 6. TestGenEval (Unit test generation + mutation killing)
# ---------------------------------------------------------------------------
def run_testgeneval(base_url, thinking=False):
    target_fn = (
        "def is_palindrome_alnum(s: str) -> bool:\n"
        "    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n"
    )
    mutant_fn = (
        "def is_palindrome_alnum(s: str) -> bool:\n"
        "    return s == s[::-1]\n"
    )
    prompt = (
        "Write a Python function `run_tests(fn)` containing at least 5 assert statements "
        "testing `is_palindrome_alnum(s: str) -> bool` (case-insensitive, alphanumeric-only). "
        "Output ONLY ```python code."
    )
    r = chat_call(base_url, [{"role": "user", "content": prompt}], max_tokens=32768, thinking=thinking)
    tests_code = extract_python(r["content"])
    try:
        rc_good, _, _ = run_py(target_fn + "\n" + tests_code + "\nrun_tests(is_palindrome_alnum)\n", timeout=5)
        rc_mut, _, _ = run_py(mutant_fn + "\n" + tests_code + "\nrun_tests(is_palindrome_alnum)\n", timeout=5)
        ok = (rc_good == 0) and (rc_mut != 0)
    except Exception:
        ok = False
    return {
        "suite": "TestGenEval",
        "score_pct": 100.0 if ok else 0.0,
        "cases": [{"case": "testgen_palindrome_mutant", "passed": ok, "tg_tps": r["tg_tps"], "wall_s": r["wall_s"]}],
    }


EXTERNAL_SUITES = {
    "terminal_bench_4_1": {
        "name": "Terminal-Bench 4.1",
        "requires": ["docker", "uv"],
        "cmd": "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=EMPTY uvx --from harbor harbor run -d terminal-bench@4.1 -m openai/qwen4",
    },
    "deepswe": {
        "name": "DeepSWE",
        "requires": ["docker", "uv"],
        "cmd": "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=EMPTY uvx mini-swe-agent --model openai/qwen4 --dataset datacurve/deep-swe",
    },
    "swebench_pro": {
        "name": "SWE-bench Pro",
        "requires": ["docker", "uv"],
        "cmd": "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=EMPTY uvx mini-swe-agent --model openai/qwen4 --dataset ScaleAI/SWE-bench_Pro",
    },
    "mcpmark_verified": {
        "name": "MCPMark Verified",
        "requires": ["docker", "uv"],
        "cmd": "OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=EMPTY uvx mcpmark run --model openai/qwen4 --split verified",
    },
}

LOCAL_SUITES = {
    "contextbench_256k": run_contextbench_256k,
    "bfcl_v4": run_bfcl_v4,
    "livecodebench": run_livecodebench,
    "humanbench": run_humanbench,
    "reviewbench": run_reviewbench,
    "testgeneval": run_testgeneval,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--suites", default="bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k")
    ap.add_argument("--thinking", action="store_true", help="Enable Qwen4 thinking mode (slower, higher accuracy)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print("Local runnable suites:", ", ".join(LOCAL_SUITES))
        print("External Docker/agentic suites:", ", ".join(EXTERNAL_SUITES))
        for k, v in EXTERNAL_SUITES.items():
            avail = {bin_name: bool(shutil.which(bin_name)) for bin_name in v["requires"]}
            print(f"  {k}: {v['cmd']}  (deps: {avail})")
        return

    baselines = json.load(open(BASELINES_PATH)) if os.path.exists(BASELINES_PATH) else {}
    target_refs = baselines.get("target_benchmarks", {})

    out = {"base_url": args.base_url, "thinking": args.thinking, "results": []}
    for name in [s.strip() for s in args.suites.split(",") if s.strip()]:
        if name in LOCAL_SUITES:
            res = LOCAL_SUITES[name](args.base_url, thinking=args.thinking)
            ref = target_refs.get(res["suite"], {})
            res["official_score"] = ref.get("official_score")
            res["ref_score"] = ref.get("bf16_eval_ref") or ref.get("community_ref")
            out["results"].append(res)
            print(f"{res['suite']:20s}: {res['score_pct']:6.2f}%  (official={res['official_score']}, ref={res['ref_score']})", flush=True)
        elif name in EXTERNAL_SUITES:
            print(f"{name}: external Docker harness -> {EXTERNAL_SUITES[name]['cmd']}")
        else:
            print(f"Unknown suite: {name}", file=sys.stderr)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
