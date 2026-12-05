#!/usr/bin/env python3
"""Quality checks against a running llama-server (OpenAI-compatible API).

1. coding: asks for a Python function, then executes it against a test
2. reasoning: short math word problem with a verifiable answer
3. fact: simple factual question
4. needle: unique code hidden in a long prompt, must be retrieved verbatim

Usage: quality_check.py [--url http://127.0.0.1:8080] [--context 8192]
"""
import argparse
import json
import re
import resource
import subprocess
import sys
import urllib.request

FILLER = ("Minutes of the quarterly review: the county clerk recorded every invoice, "
          "the archivist cross-checked each ledger entry, and the treasurer noted that "
          "nothing in the filing cabinet had changed since the previous audit. ")


def chat(base, prompt, max_tokens=512, thinking=False):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.loads(r.read())
    return j["choices"][0]["message"]["content"] or ""


def tokenize(base, text):
    req = urllib.request.Request(base + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["tokens"]


def _limits(mem_mib=512, cpu_s=10):
    """Resource limits for the generated-code child (best effort, not a jail)."""
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mib * 2**20, mem_mib * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def run_generated(code):
    """Run model-written code with limits, -I is no path/user env, no site."""
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True,
                          text=True, timeout=30, preexec_fn=_limits())


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--context", type=int, default=0, help="needle prompt size in tokens")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    res = {}

    code = extract_code(chat(base, "Write a Python function `merge_sorted(a, b)` that merges two "
                                "ascending integer lists into one ascending list. Reply with only "
                                "the code in a python block."))
    merge_test = """
assert merge_sorted([1,3,5],[2,4,6]) == [1,2,3,4,5,6]
assert merge_sorted([],[1]) == [1]
assert merge_sorted([2,2],[2]) == [2,2,2]
print("OK")
"""
    try:
        out = run_generated(code + merge_test)
        res["coding"] = {"pass": out.stdout.strip().endswith("OK"), "stderr": out.stderr[-400:],
                         "code": code}
    except Exception as e:  # noqa: BLE001
        res["coding"] = {"pass": False, "error": str(e), "code": code}

    ans = chat(base, "A train travels 240 km in 3 hours, then 180 km in 2 hours. "
                     "What is its average speed for the whole trip in km/h? Answer with the number only.")
    nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
    res["reasoning"] = {"answer": ans.strip()[:200], "pass": any(abs(float(n) - 84) < 1e-6 for n in nums)}

    fact = chat(base, "What is the capital of France? Answer in one word.")
    res["fact"] = {"answer": fact.strip()[:100], "pass": "paris" in fact.lower()}

    if args.context:
        code_word = "ZQ7-4913-DELTA"
        needle = (f"\nIMPORTANT RECORD: the maintenance access code for vault 12 is {code_word}.\n")
        body = "Read the following notes and answer the question at the end.\n\n"
        ft = len(tokenize(base, FILLER))
        n = len(tokenize(base, body))
        while n < args.context // 2:
            body += FILLER
            n += ft
        body += needle
        n = len(tokenize(base, body))
        while n < args.context - 200:
            body += FILLER
            n += ft
        body += "\n\nQuestion: what is the maintenance access code for vault 12? Reply with the code only."
        got = chat(base, body)
        res["needle"] = {"context_tokens": len(tokenize(base, body)), "answer": got.strip()[:100],
                         "pass": code_word in got}

    for k, v in res.items():
        print(f"{k}: {'PASS' if v.get('pass') else 'FAIL'}  {({kk: vv for kk, vv in v.items() if kk in ('answer','stderr','error')})}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
