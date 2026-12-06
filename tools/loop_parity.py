"""Numeric parity check for the Looped Qwen4 hyper-connection ops.

Consumes a dump produced by the engine (tools/loop-parity, one raw f32 file per
tensor plus a manifest) and recomputes the loop maths from the adapter weights
with the same formulas as loop_reference.py. Unlike the golden vectors, this
runs on real hidden states, and every intermediate of a pass is compared.
--ops-only consumes the synthetic op dump instead and compares each helper
intermediate directly.

    uv run tools/loop_parity.py <adapter-dir> <dump-dir> [--eval N] [--atol 1e-4]
    uv run tools/loop_parity.py <adapter-dir> <ops-dump-dir> --ops-only

Dump format (manifest.json):
    {"tensors": [{"name": "loop_mixer_in.p1", "layer": 15, "shape": [d, hc, nt],
                  "file": "0001.bin", "eval": 0}, ...]}
Shapes are ggml ne order (ne0 fastest in the file); load_dump turns them into
logical numpy arrays with the same axes. Tensors are grouped by their `eval`
index (default 0) and exactly one eval is compared, so same-named tensors from
different graph evaluations never collide.
"""

import json
import os
import sys

import numpy as np

from loop_reference import LoopAdapter, load_safetensors, grouped_norm_weighted, rms_per_stream, rms_match


def load_dump(dump_dir):
    with open(os.path.join(dump_dir, "manifest.json")) as f:
        manifest = json.load(f)
    out = []
    for t in manifest["tensors"]:
        shape = tuple(t["shape"])
        raw = np.fromfile(os.path.join(dump_dir, t["file"]), dtype=np.float32)
        # ggml stores ne0 fastest: reverse for a C-order numpy view, then
        # transpose back to logical ne order.
        arr = raw.reshape(shape[::-1]).transpose(tuple(range(len(shape) - 1, -1, -1)))
        out.append((t, arr))
    return out


def split(name):
    """'loop_mixer_in.p1-15#7 (reshaped)' -> ('loop_mixer_in', 1, 15)."""
    name = name.split(" (", 1)[0].split("#", 1)[0]
    kind, _, rest = name.partition(".p")
    if not rest:
        return kind, 0, -1
    p, _, layer = rest.partition("-")
    return kind, int(p), (int(layer) if layer else -1)


def flatten(x, hc):
    """[d, hc, nt] -> [nt, hc*d] (token major, stream major inside)."""
    d, h, nt = x.shape
    assert h == hc
    return np.transpose(x, (2, 1, 0)).reshape(nt, h * d)


def unflatten(x, hc, nt):
    d = x.shape[-1] // hc
    return np.transpose(x.reshape(nt, hc, d), (2, 1, 0))


def parse_args(argv):
    positional = []
    atol = 1e-4
    eval_sel = None
    ops_only = False
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("--atol", "--eval"):
            if i + 1 >= len(argv):
                raise SystemExit(f"{a} needs a value")
            if a == "--atol":
                atol = float(argv[i + 1])
            else:
                eval_sel = int(argv[i + 1])
            i += 2
        elif a == "--ops-only":
            ops_only = True
            i += 1
        else:
            positional.append(a)
            i += 1
    if len(positional) < 2:
        raise SystemExit("usage: loop_parity.py <adapter-dir> <dump-dir> [--eval N] [--atol X] [--ops-only]")
    return positional[0], positional[1], atol, eval_sel, ops_only


def as_columns(x):
    """[k, nt] (plus singleton ne2) -> [nt, k], the token-major checker layout."""
    a = np.asarray(x)
    if a.ndim == 3:
        assert a.shape[2] == 1, a.shape
        a = a[:, :, 0]
    assert a.ndim == 2, a.shape
    return a.T


def workspace_entry_trace(adapter, anchor, s_prev, p_idx):
    hc, t = adapter.hc, adapter.t
    af = anchor.astype(np.float32)
    ns = grouped_norm_weighted(s_prev, t["workspace_entry.norm_s.weight"], hc)
    na = grouped_norm_weighted(af, t["workspace_entry.norm_a.weight"], hc)
    s_hat = ns * rms_per_stream(af, hc)
    cat = np.concatenate([ns, na], -1)
    delta = (cat @ t["workspace_entry.entry_a_t"]) @ t["workspace_entry.entry_b_t"]
    gs = t[f"pass.{p_idx}.workspace_entry.gs_tanh"].reshape(-1)
    gm = t[f"pass.{p_idx}.workspace_entry.gm_tanh"].reshape(-1)
    delta_s = rms_match(delta, af, hc) if adapter.delta_rms_match else delta
    out = af + gs * (s_hat - af) + gm * delta_s
    return {"ns": ns, "na": na, "s_hat": s_hat, "cat": cat,
            "delta": delta, "delta_s": delta_s, "out": out}


def mixer_trace(adapter, x, m_prev, layer, p_idx):
    hc, t = adapter.hc, adapter.t
    u = grouped_norm_weighted(m_prev, t[f"mixer.{layer}.norm.weight"], hc)
    delta = (u @ t[f"mixer.{layer}.mix_a_t"]) @ t[f"mixer.{layer}.mix_b_t"]
    xf = x.astype(np.float32)
    g = t[f"pass.{p_idx}.mixer.{layer}.gamma_tanh"].reshape(-1)
    one_p_dk = t[f"pass.{p_idx}.mixer.{layer}.one_plus_dkappa_tanh"].reshape(-1)
    delta_s = rms_match(delta, xf, hc) if adapter.delta_rms_match else delta
    out = xf * one_p_dk + g * delta_s
    return {"u": u, "delta": delta, "delta_s": delta_s, "out": out}


def run_ops_only(adapter, by, atol):
    hc = adapter.hc
    checks, failures = 0, []

    def check(label, got, want, rtol=1e-4):
        nonlocal checks
        checks += 1
        g = np.asarray(got, dtype=np.float32).reshape(-1)
        w = np.asarray(want, dtype=np.float32).reshape(-1)
        if g.shape != w.shape:
            failures.append(f"{label}: shape {g.shape} != {w.shape}")
            print(f"  {label}: shape {g.shape} != {w.shape}")
            return
        err = float(np.max(np.abs(g - w)) / (np.max(np.abs(w)) + 1e-12))
        print(f"  {label}: max rel err {err:.3e}")
        if not np.allclose(g, w, rtol=rtol, atol=atol):
            failures.append(f"{label}: max rel err {err:.3e}")

    def check_key(label, key, conv, want):
        arr = by.get(key)
        if arr is None:
            failures.append(f"missing dump key {key}")
            return
        check(label, conv(arr), want)

    def flat(a):
        return flatten(a, hc)

    anchor = by.get(("loop_we_anchor", 0, -1))
    prev = by.get(("loop_we_prev", 0, -1))
    passes = sorted({p for (k, p, _) in by if k == "loop_we_out"})
    if anchor is None or prev is None:
        failures.append("missing loop_we_anchor/loop_we_prev")
    else:
        anchor_flat = flat(anchor)
        prev_flat = flat(prev)
        for p in passes:
            tr = workspace_entry_trace(adapter, anchor_flat, prev_flat, p)
            check_key(f"we p{p} ns",      ("loop_we_ns", p, -1),      flat, tr["ns"])
            check_key(f"we p{p} na",      ("loop_we_na", p, -1),      flat, tr["na"])
            check_key(f"we p{p} s_hat",   ("loop_we_shat", p, -1),    flat, tr["s_hat"])
            check_key(f"we p{p} cat",     ("loop_we_cat", p, -1),     as_columns, tr["cat"])
            check_key(f"we p{p} delta",   ("loop_we_delta", p, -1),   flat, tr["delta"])
            check_key(f"we p{p} delta_s", ("loop_we_delta_s", p, -1), flat, tr["delta_s"])
            check_key(f"we p{p} out",     ("loop_we_out", p, -1),     flat, tr["out"])
            if not np.array_equal(tr["out"], adapter.workspace_entry(anchor_flat, prev_flat, p)):
                failures.append(f"we p{p}: trace differs from loop_reference.workspace_entry")
            prev_flat = tr["out"]

    layers = sorted({layer for (k, _, layer) in by if k == "loop_mixer"})
    for p in passes:
        for layer in layers:
            x = by.get(("loop_mixer_in", p, layer))
            m = by.get(("loop_mixer_prev", p, layer))
            if x is None or m is None:
                failures.append(f"missing mixer inputs p{p} l{layer}")
                continue
            tr = mixer_trace(adapter, flat(x), flat(m), layer, p)
            check_key(f"mixer p{p} l{layer} u",       ("loop_mixer_u", p, layer),       as_columns, tr["u"])
            check_key(f"mixer p{p} l{layer} delta",   ("loop_mixer_delta", p, layer),   flat, tr["delta"])
            check_key(f"mixer p{p} l{layer} delta_s", ("loop_mixer_delta_s", p, layer), flat, tr["delta_s"])
            check_key(f"mixer p{p} l{layer} out",     ("loop_mixer", p, layer),         flat, tr["out"])
            if not np.array_equal(tr["out"], adapter.mixer(flat(x), flat(m), layer, p)):
                failures.append(f"mixer p{p} l{layer}: trace differs from loop_reference.mixer")

    print(f"checked {checks} loop intermediates, atol {atol}")
    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("PASS: engine loop ops match the numpy reference")
    return 0


def main(argv):
    adapter_dir, dump_dir, atol, eval_sel, ops_only = parse_args(argv)

    with open(f"{adapter_dir}/loop_adapter_mlx.json") as f:
        cfg = json.load(f)
    tensors = load_safetensors(f"{adapter_dir}/loop_adapter_mlx.safetensors")
    adapter = LoopAdapter(tensors, cfg)
    hc = adapter.hc

    dumped = load_dump(dump_dir)
    evals = {}
    for t, arr in dumped:
        evals.setdefault(int(t.get("eval", 0)), []).append((t, arr))
    if not evals:
        print("FAIL")
        print("  no dumped tensors")
        return 1
    if eval_sel is None:
        chosen = max(sorted(evals), key=lambda e: len(evals[e]))
    elif eval_sel in evals:
        chosen = eval_sel
    else:
        print("FAIL")
        print(f"  eval {eval_sel} not in dump (evals: {sorted(evals)})")
        return 1
    chosen_dump = evals[chosen]
    counts = ", ".join(f"{e}:{len(evals[e])}" for e in sorted(evals))
    print(f"comparing eval {chosen} of {len(evals)} evals ({len(chosen_dump)} tensors; {counts})")

    by = {}
    duplicates = []
    for t, arr in chosen_dump:
        kind, p, layer = split(t["name"])
        key = (kind, p, layer)
        if key in by:
            duplicates.append(f"duplicate dump key {key} at {t['name']}")
            continue
        by[key] = arr

    checks, failures = 0, duplicates

    if ops_only:
        return run_ops_only(adapter, by, atol)

    def check(label, got, want, rtol=1e-4):
        nonlocal checks
        checks += 1
        g = np.asarray(got, dtype=np.float32).reshape(-1)
        w = np.asarray(want, dtype=np.float32).reshape(-1)
        if g.shape != w.shape:
            failures.append(f"{label}: shape {g.shape} != {w.shape}")
            return
        err = np.max(np.abs(g - w)) / (np.max(np.abs(w)) + 1e-12)
        if not np.allclose(g, w, rtol=rtol, atol=atol):
            failures.append(f"{label}: max rel err {err:.3e}")

    def need(key):
        if key not in by:
            failures.append(f"missing dump key {key}")
        return by.get(key)

    passes = sorted({p for (k, p, _) in by if k == "loop_workspace_entry"})
    layers = sorted({l for (k, _, l) in by if k == "loop_mixer"})
    nt = next(iter(by.values())).shape[-1]

    for p in passes:
        anchor = need(("loop_we_anchor", p, -1))
        prev = need(("loop_we_prev", p, -1))
        entry = need(("loop_workspace_entry", p, 12))
        if anchor is None or prev is None or entry is None:
            continue
        want = adapter.workspace_entry(flatten(anchor, hc), flatten(prev, hc), p)
        check(f"workspace_entry p{p}", flatten(entry, hc), want)

    for p in passes:
        for layer in layers:
            x = need(("loop_mixer_in", p, layer))
            m = need(("loop_mixer_prev", p, layer))
            got = need(("loop_mixer", p, layer))
            if x is None or m is None or got is None:
                continue
            want = adapter.mixer(flatten(x, hc), flatten(m, hc), layer, p)
            check(f"mixer p{p} l{layer}", flatten(got, hc), want)

    # the adapter must be a no-op on pass 0: the engine's anchor is the stock state
    for name, arr in chosen_dump:
        if name["name"].startswith("loop_cd"):
            failures.append("loop_cd ran with cd_omega = 0")

    print(f"checked {checks} loop tensors ({len(passes)} passes, {len(layers)} mixer layers, nt={nt}), "
          f"atol {atol}")
    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("PASS: engine loop ops match the numpy reference")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
