"""Numeric parity check for the Looped Qwen4 hyper-connection ops.

Consumes a dump produced by the engine (tools/loop-parity, one raw f32 file per
tensor plus a manifest) and recomputes the loop maths from the adapter weights
with the same formulas as loop_reference.py. Unlike the golden vectors, this
runs on real hidden states, and every intermediate of a pass is compared.

    uv run tools/loop_parity.py <adapter-dir> <dump-dir> [--atol 1e-4]

Dump format (manifest.json):
    {"tensors": [{"name": "loop_mixer_in.p1", "layer": 15, "shape": [d, hc, nt],
                  "file": "0001.bin"}, ...]}
Shapes are ggml ne order; files hold C-contiguous f32 in that order.
"""

import json
import os
import sys

import numpy as np

from loop_reference import EPS, LoopAdapter, load_safetensors, grouped_norm_weighted, rms_per_stream, rms_match


def load_dump(dump_dir):
    with open(os.path.join(dump_dir, "manifest.json")) as f:
        manifest = json.load(f)
    out = []
    for t in manifest["tensors"]:
        arr = np.fromfile(os.path.join(dump_dir, t["file"]), dtype=np.float32).reshape(t["shape"])
        out.append((t, arr))
    return out


def split(name):
    """'loop_mixer_in.p1' -> ('loop_mixer_in', 1)."""
    kind, _, rest = name.partition(".p")
    return kind, (int(rest) if rest else 0)


def flatten(x, hc):
    """[d, hc, nt] -> [nt, hc*d] (token major, stream major inside)."""
    d, h, nt = x.shape
    assert h == hc
    return np.moveaxis(x, 2, 0).reshape(nt, h * d)


def unflatten(x, hc, nt):
    d = x.shape[-1] // hc
    return np.moveaxis(x.reshape(nt, hc, d), 0, 2)


def main(argv):
    adapter_dir, dump_dir = argv[1], argv[2]
    atol = float(argv[argv.index("--atol") + 1]) if "--atol" in argv else 1e-4

    with open(f"{adapter_dir}/loop_adapter_mlx.json") as f:
        cfg = json.load(f)
    tensors = load_safetensors(f"{adapter_dir}/loop_adapter_mlx.safetensors")
    adapter = LoopAdapter(tensors, cfg)
    hc = adapter.hc

    dumped = load_dump(dump_dir)
    by = {}
    for t, arr in dumped:
        kind, p = split(t["name"])
        by[(kind, p, t.get("layer", -1))] = arr

    checks, failures = 0, []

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

    passes = sorted({p for (k, p, _) in by if k == "loop_workspace_entry"})
    layers = sorted({l for (k, _, l) in by if k == "loop_mixer"})
    nt = next(iter(by.values())).shape[-1]

    for p in passes:
        anchor = by[("loop_we_anchor", p, -1)]
        prev = by[("loop_we_prev", p, -1)]
        want = adapter.workspace_entry(flatten(anchor, hc), flatten(prev, hc), p)
        check(f"workspace_entry p{p}", flatten(by[("loop_workspace_entry", p, 12)], hc), want)

    for p in passes:
        for layer in layers:
            x = flatten(by[("loop_mixer_in", p, layer)], hc)
            m = flatten(by[("loop_mixer_prev", p, layer)], hc)
            want = adapter.mixer(x, m, layer, p)
            check(f"mixer p{p} l{layer}", flatten(by[("loop_mixer", p, layer)], hc), want)

    # the adapter must be a no-op on pass 0: the engine's anchor is the stock state
    for name, arr in dumped:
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
