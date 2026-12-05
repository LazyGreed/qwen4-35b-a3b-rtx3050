"""numpy reference for the Looped Qwen4 hyper-connection passes.

Mirrors ``HCWorkspaceEntry``, ``HCCrossPassMixer`` and the ``LoopCD-Hidden``
blend from the upstream MLX implementation, using the tensor names of the
exported adapter (``loop_adapter_mlx.safetensors`` + ``.json``).

The point is not to run the model - it is to produce golden vectors so the
llama.cpp port can be checked numerically instead of by eyeballing logits.
All maths is FP32, per-stream, as upstream.

    uv run tools/loop_reference.py <adapter-dir> [--golden out.json]
"""

import json
import struct
import sys

import numpy as np

EPS = 1e-6


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = {"F32": np.float32, "BF16": None, "I64": np.int64}[info["dtype"]]
        raw = np.frombuffer(blob[start:end], dtype=np.uint16 if dtype is None else dtype)
        if dtype is None:  # bfloat16 -> float32
            arr = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            arr = raw
        out[name] = arr.reshape(info["shape"]).astype(np.float32) if dtype is not np.int64 else arr.reshape(info["shape"])
    return out


def grouped_rms(x, hc, eps=EPS):
    """Per-(token, stream) RMS norm without cross-stream contamination."""
    g = x.reshape(*x.shape[:-1], hc, -1)
    return (g / np.sqrt((g * g).mean(-1, keepdims=True) + eps)).reshape(x.shape)


def rms_per_stream(x, hc, eps=EPS):
    g = x.reshape(*x.shape[:-1], hc, -1)
    r = np.sqrt((g * g).mean(-1, keepdims=True) + eps)
    return np.broadcast_to(r, g.shape).reshape(x.shape)


def rms_match(src, ref, hc, eps=EPS):
    """Scale each stream of src to the per-stream RMS of ref."""
    sg = src.reshape(*src.shape[:-1], hc, -1)
    rg = ref.reshape(*ref.shape[:-1], hc, -1)
    s = np.sqrt((sg * sg).mean(-1, keepdims=True) + eps)
    r = np.sqrt((rg * rg).mean(-1, keepdims=True) + eps)
    return (sg * (r / s)).reshape(src.shape)


def grouped_norm_weighted(x, w, hc):
    return grouped_rms(x, hc) * w.reshape(1, hc, -1).reshape(-1)


class LoopAdapter:
    def __init__(self, tensors, cfg):
        self.t = tensors
        self.cfg = cfg
        self.hc = int(cfg["hc_count"])
        self.hidden = int(cfg["hidden_size"])
        self.mixer_layers = list(cfg["mixer_layers"])
        self.delta_rms_match = bool(cfg["delta_rms_match"])
        self.max_passes = int(cfg["max_trained_passes"])

    def _slot(self, p_idx, cap):
        return max(0, min(int(p_idx), cap))

    def workspace_entry(self, anchor, s_prev, p_idx):
        """Pass p >= 1: blend the previous pass state into the anchor."""
        hc, t = self.hc, self.t
        af = anchor.astype(np.float32)
        ns = grouped_norm_weighted(s_prev, t["workspace_entry.norm_s.weight"], hc)
        na = grouped_norm_weighted(af, t["workspace_entry.norm_a.weight"], hc)
        s_hat = ns * rms_per_stream(af, hc)
        cat = np.concatenate([ns, na], -1)
        delta = (cat @ t["workspace_entry.entry_a_t"]) @ t["workspace_entry.entry_b_t"]
        cap = self.max_passes - 1
        pi = self._slot(p_idx, cap)
        gs = t[f"pass.{p_idx}.workspace_entry.gs_tanh"].reshape(-1)
        gm = t[f"pass.{p_idx}.workspace_entry.gm_tanh"].reshape(-1)
        delta_s = rms_match(delta, af, hc) if self.delta_rms_match else delta
        return af + gs * (s_hat - af) + gm * delta_s

    def mixer(self, x, m_prev, layer, p_idx):
        """Cross-pass message inserted after core layer `layer`."""
        hc, t = self.hc, self.t
        u = grouped_norm_weighted(m_prev, t[f"mixer.{layer}.norm.weight"], hc)
        delta = (u @ t[f"mixer.{layer}.mix_a_t"]) @ t[f"mixer.{layer}.mix_b_t"]
        xf = x.astype(np.float32)
        g = t[f"pass.{p_idx}.mixer.{layer}.gamma_tanh"].reshape(-1)
        one_p_dk = t[f"pass.{p_idx}.mixer.{layer}.one_plus_dkappa_tanh"].reshape(-1)
        delta_s = rms_match(delta, xf, hc) if self.delta_rms_match else delta
        return xf * one_p_dk + g * delta_s

    def loopcd(self, hidden, ref, omega):
        """LoopCD-Hidden blend, omega = 0 disables it."""
        if omega == 0.0:
            return hidden
        return hidden + omega * (hidden - rms_match(ref, hidden, self.hc))


def run_loop(adapter, x0, T, core=None, samples=None):
    """x0 [n, hc*D] embedding -> [T passes] of hidden states.

    `core` is the (identity by default) core transformer: pass 0 runs once,
    passes 1..T-1 re-enter at the same boundary with the workspace entry.
    """
    core = core or (lambda h: h)
    h = x0.astype(np.float32)
    anchor = h
    prev = h
    states = [h]
    for p in range(1, T):
        h = adapter.workspace_entry(anchor, prev, p)
        for layer in range(12, 28):
            h = core(h)
            if layer in adapter.mixer_layers:
                h = adapter.mixer(h, prev, layer, p)
                if samples is not None:
                    samples.append((p, layer, h.copy()))
        prev = h
        states.append(h)
    return states


def main(argv):
    adapter_dir = argv[1]
    golden_path = None
    if "--golden" in argv:
        golden_path = argv[argv.index("--golden") + 1]
    with open(f"{adapter_dir}/loop_adapter_mlx.json") as f:
        cfg = json.load(f)
    adapter = LoopAdapter(load_safetensors(f"{adapter_dir}/loop_adapter_mlx.safetensors"), cfg)

    # Deterministic pseudo-inputs: no RNG dependence on library versions.
    i = np.arange(64 * adapter.hc * adapter.hidden, dtype=np.float64)
    x0 = (np.sin(i * 0.0017) * 0.5 + np.cos(i * 0.00031)).astype(np.float32).reshape(64, -1)

    samples = []
    states = run_loop(adapter, x0, T=3, samples=samples)

    # 1. T=1 is exactly the stock model: no adapter is applied on pass 0.
    t1 = run_loop(adapter, x0, T=1)
    assert np.array_equal(t1[0], x0), "T=1 must be the identity on the anchor"
    # 2. Folding: the *_tanh tensors are the tanh of the raw ones.
    for key, raw in adapter.t.items():
        if key.endswith("_tanh") and key.replace("_tanh", "") in adapter.t:
            base = adapter.t[key.replace("_tanh", "")]
            # one_plus_dkappa is already 1 + tanh(dkappa) in both tensors (the
            # export stores the folded value twice); the others are tanh(x).
            want = base if "one_plus_dkappa" in key else np.tanh(base)
            assert np.allclose(raw, want, atol=2e-3), key
    # 3. Determinism.
    again = run_loop(adapter, x0, T=3)
    assert all(np.array_equal(a, b) for a, b in zip(states, again))
    # 4. Finiteness, and the passes actually move the state.
    for s in states:
        assert np.isfinite(s).all()
    assert not np.allclose(states[1], states[2]), "pass 2 must differ from pass 1"
    # 5. LoopCD off by omega=0.
    assert np.array_equal(adapter.loopcd(states[2], states[0], 0.0), states[2])

    print(f"ok: adapter {adapter_dir}")
    print(f"    passes {len(states)}  mixer layers {adapter.mixer_layers}  delta_rms_match {adapter.delta_rms_match}")
    print(f"    |s1-s0| {np.abs(states[1] - states[0]).mean():.6f}  |s2-s1| {np.abs(states[2] - states[1]).mean():.6f}")

    if golden_path:
        golden = {
            "config": cfg,
            "input_sha": float(np.abs(x0).sum()),
            "input": x0[:2].tolist(),
            "pass_states_sums": [float(s.sum()) for s in states],
            "pass_states_absmean": [float(np.abs(s).mean()) for s in states],
            "mixer_samples": [
                {"pass": p, "layer": layer, "absmean": float(np.abs(h).mean()), "sum": float(h.sum())}
                for p, layer, h in samples[:8]
            ],
        }
        with open(golden_path, "w") as f:
            json.dump(golden, f, indent=1)
        print(f"    golden -> {golden_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
