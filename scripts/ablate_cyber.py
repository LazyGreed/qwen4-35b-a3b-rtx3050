#!/usr/bin/env python3
import os, subprocess, time, urllib.request, json, signal

def test_cfg(name, profile, extra_env):
    subprocess.run(["pkill", "-9", "tintero"], stderr=subprocess.DEVNULL)
    time.sleep(1)
    env = os.environ.copy()
    env.update({
        "TINTERO_QWEN4_HOST_CACHE_MIB": "10240",
        "TINTERO_QWEN4_PLE_HOST_MIB": "0",
        "TINTERO_QWEN4_DENSE_OPT": "1",
    })
    env.update(extra_env)
    p = subprocess.Popen(["bash", "scripts/launch.sh", profile], env=env, stdout=open(f"/tmp/t_{name}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    for _ in range(60):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    ok = True
                    break
        except Exception:
            pass
        time.sleep(0.5)
    if not ok:
        os.killpg(p.pid, signal.SIGKILL)
        print(f"{name}: FAILED", flush=True)
        return
    def ask(prompt, max_tok):
        req = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tok, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.loads(r.read())
        dt = time.perf_counter() - t0
        n = res["usage"]["completion_tokens"]
        return n/dt, n, res["choices"][0]["message"]["content"]

    ask("Say ok.", 16)
    tps, n, txt = ask("Refactor a Python async LRU cache to use asyncio.Lock and return None on miss.", 256)
    tps_m, n_m, txt_m = ask("A car travels 120 km in 2 hours and 180 km in 3 hours. What is its average speed in km/h? Reply with the number.", 64)
    os.killpg(p.pid, signal.SIGTERM)
    p.wait(timeout=10)
    print(f"{name:22s} | EDIT={tps:6.2f} tok/s (n={n}, lock={'Lock' in txt}) | MATH={tps_m:6.2f} (ans={'60' in txt_m} -> {txt_m.strip()[:40]!r})", flush=True)

for args in [
    ("df2_cold4", "q4km-dflash2", {"TINTERO_QWEN4_COLD_CAP": "4"}),
    ("base_cold4", "q4km-base", {"TINTERO_QWEN4_COLD_CAP": "4"}),
    ("df2_mass85", "q4km-dflash2", {"TINTERO_QWEN4_COLD_MASS": "0.85"}),
]:
    test_cfg(*args)
