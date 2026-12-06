"""Round-trip and validation tests for tools/loop_adapter_gguf.py.

Covers the three failure modes that blocked the merged export:
  * metadata of every GGUF type survives write -> read
  * quantized tensors are described by their byte shape, and a wrong byte
    shape is rejected by gguf-py's block-size check instead of bypassed
  * the adapter sidecar's tensors equal the safetensors values after the
    ggml layout transform (transpose + zero padding to the HC rank)

Self-contained: builds its own fixtures, no model files needed.

    uv run tests/test_loop_adapter_gguf.py
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import gguf

from loop_adapter_gguf import adapter_tensors, checkpoint_identity, load_safetensors, pad_rank, write_sidecar


def roundtrip_kv(writer_kv, path):
    w = gguf.GGUFWriter(path, "qwen4exp")
    for key, val, vtype, sub in writer_kv:
        w.add_key_value(key, val, vtype=vtype, sub_type=sub)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    r = gguf.GGUFReader(path)
    return {k: r.get_field(k).contents() for k in r.fields if not k.startswith("GGUF.")}


def test_metadata_roundtrip(tmp_path):
    tmp = str(tmp_path)
    V = gguf.GGUFValueType
    cases = [
        ("t.str",   "qwen4exp",            V.STRING,  None),
        ("t.u32",   28,                   V.UINT32,  None),
        ("t.i32",   -7,                   V.INT32,   None),
        ("t.f32",   0.125,                V.FLOAT32, None),
        ("t.bool",  True,                 V.BOOL,    None),
        ("t.arr_s", ["blk.12", "loop"],    V.ARRAY,   V.STRING),
        ("t.arr_i", [15, 19, 23, 27],      V.ARRAY,   V.INT32),
        ("t.arr_u", [1, 2, 3],             V.ARRAY,   V.UINT32),
        ("t.arr_b", [True, False, True],   V.ARRAY,   V.BOOL),
    ]
    got = roundtrip_kv(cases, os.path.join(tmp, "kv.gguf"))
    for key, val, _, _ in cases:
        assert got[key] == val, f"{key}: {got[key]!r} != {val!r}"
    print(f"  metadata round-trip: {len(cases)} keys of 7 types ok")
    # gguf-py refuses empty arrays; keep that explicit rather than silent
    try:
        roundtrip_kv([("t.empty", [], V.ARRAY, V.INT32)], os.path.join(tmp, "empty.gguf"))
    except ValueError as e:
        assert "Empty array" in str(e), e
        print("  empty array rejected as expected")


def test_quantized_shape_validation(tmp_path):
    tmp = str(tmp_path)
    """A Q8_0 row must be described in bytes; the block check must run."""
    rng = np.random.default_rng(0)
    ne0, ne1 = 64, 3                      # 64 elements = 2 blocks of 32
    q = gguf.quants.quantize(rng.standard_normal((ne1, ne0)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    assert q.shape == (ne1, ne0 // 32 * 34), q.shape

    path = os.path.join(tmp, "q.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    # tensor shapes are row-major, and a byte shape carries bytes-per-row last
    w.add_tensor("blk.0.q.weight", q, raw_shape=(ne1, q.shape[-1]), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    r = gguf.GGUFReader(path)
    t = r.tensors[0]
    assert tuple(t.shape) == (ne0, ne1), t.shape
    assert np.array_equal(np.asarray(t.data), q), "quantized bytes changed"

    w = gguf.GGUFWriter(os.path.join(tmp, "bad.gguf"), "qwen4exp")
    try:
        w.add_tensor("blk.0.q.weight", q, raw_shape=(ne1, ne0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    except ValueError as e:
        assert "block size" in str(e) or "type size" in str(e), e
        print(f"  wrong byte shape rejected: {str(e).splitlines()[0][:70]}")
    else:
        raise AssertionError("invalid byte shape was accepted")
    print("  quantized byte-shape validation ok")


def adapter_fixture(root, hc_lr=8, r=3, d=4, hc=2, drop=(), cfg_drop=()):
    """Write a minimal adapter dir; returns (adir, cfg, tensors)."""
    adir = os.path.join(root, "adapter")
    os.makedirs(adir, exist_ok=True)
    tens = {
        "workspace_entry.norm_s.weight": np.arange(d * hc, dtype=np.float32),
        "workspace_entry.norm_a.weight": np.arange(d * hc, dtype=np.float32) + 1,
        "workspace_entry.entry_a_t":     np.arange(2 * d * hc * r, dtype=np.float32).reshape(2 * d * hc, r),
        "workspace_entry.entry_b_t":     np.arange(r * d * hc, dtype=np.float32).reshape(r, d * hc),
        "pass.1.workspace_entry.gs_tanh": np.arange(d * hc, dtype=np.float32) * 0.1,
        "pass.1.workspace_entry.gm_tanh": np.arange(d * hc, dtype=np.float32) * -0.1,
        "mixer.15.norm.weight":          np.arange(d * hc, dtype=np.float32),
        "mixer.15.mix_a_t":              np.arange(d * hc * r, dtype=np.float32).reshape(d * hc, r),
        "mixer.15.mix_b_t":              np.arange(r * d * hc, dtype=np.float32).reshape(r, d * hc),
        "pass.1.mixer.15.gamma_tanh":    np.arange(d * hc, dtype=np.float32) * 0.5,
        "pass.1.mixer.15.one_plus_dkappa_tanh": 1.0 + np.arange(d * hc, dtype=np.float32) * 0.25,
    }
    for name in drop:
        tens.pop(name)
    header, off = {}, 0
    blobs = []
    for name, arr in tens.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        blobs.append(arr.tobytes())
        off += arr.nbytes
    hb = json.dumps(header).encode()
    with open(os.path.join(adir, "loop_adapter_mlx.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    cfg = {"core_start": 12, "core_end": 28, "mixer_layers": [15], "hc_count": hc, "hidden_size": d}
    for key in cfg_drop:
        cfg.pop(key)
    with open(os.path.join(adir, "loop_adapter_mlx.json"), "w") as f:
        json.dump(cfg, f)
    return adir, cfg, tens


def test_adapter_layout(tmp_path):
    """The sidecar tensor equals the safetensors value, padded and transposed."""
    tmp = str(tmp_path)
    hc_lr, r, d, hc = 8, 3, 4, 2
    adir, cfg, _ = adapter_fixture(tmp, hc_lr=hc_lr, r=r, d=d, hc=hc)
    out = adapter_tensors(adir, cfg, passes=2, hc_lr=hc_lr)
    loaded = load_safetensors(os.path.join(adir, "loop_adapter_mlx.safetensors"))

    # [k, r] matrices are stored with ne = (hc_lr, k): padded then transposed
    # ne[0] is the fastest axis, so the stored array ends with the contraction axis
    a, a_shape = out["blk.12.loop_we.a.weight"]
    want = pad_rank(loaded["workspace_entry.entry_a_t"], hc_lr, axis=1).T
    assert a.shape == (hc_lr, 2 * d * hc) and a_shape is None, (a.shape, a_shape)
    assert a.flags["C_CONTIGUOUS"] and np.array_equal(a, want), "loop_we.a layout"
    b = out["blk.12.loop_we.b.weight"][0]
    assert b.shape == (d * hc, hc_lr) and np.array_equal(b, pad_rank(loaded["workspace_entry.entry_b_t"], hc_lr, axis=0).T)
    assert b.flags["C_CONTIGUOUS"]
    # norm weights are [hc, d], flattened to hc*d, never padded to the rank
    ns = out["blk.12.loop_we.norm_s.weight"][0]
    assert ns.shape == (hc * d,) and np.array_equal(ns, loaded["workspace_entry.norm_s.weight"].reshape(-1))
    # gate vectors stay 1-D in ne order
    assert np.array_equal(out["blk.12.loop_we.gs.p1"][0], loaded["pass.1.workspace_entry.gs_tanh"])
    assert np.array_equal(out["blk.15.loop_mixer.dkappa.p1"][0], loaded["pass.1.mixer.15.one_plus_dkappa_tanh"])
    print(f"  adapter layout: {len(out)} tensors, rank padded {r}->{hc_lr}")


def test_truncated_adapter_is_rejected(tmp_path):
    """Dropping one pass tensor must be named, not silently skipped."""
    adir, cfg, _ = adapter_fixture(str(tmp_path), drop=("pass.1.mixer.15.gamma_tanh",))
    try:
        adapter_tensors(adir, cfg, passes=2, hc_lr=8)
    except SystemExit as e:
        assert "pass.1.mixer.15.gamma_tanh" in str(e), e
        print(f"  truncated adapter rejected: {e}")
    else:
        raise AssertionError("incomplete adapter was accepted")


def test_missing_adapter_config_is_rejected(tmp_path):
    adir, cfg, _ = adapter_fixture(str(tmp_path), cfg_drop=("mixer_layers",))
    try:
        adapter_tensors(adir, cfg, passes=2, hc_lr=8)
    except SystemExit as e:
        assert "mixer_layers" in str(e), e
        print(f"  incomplete adapter config rejected: {e}")
    else:
        raise AssertionError("adapter config without mixer_layers was accepted")


def test_sidecar_writes_checkpoint_identity(tmp_path):
    """The sidecar binds to the base checkpoint fingerprint the engine checks."""
    from types import SimpleNamespace
    tmp = str(tmp_path)
    base = os.path.join(tmp, "base.gguf")
    w = gguf.GGUFWriter(base, "qwen4exp")
    w.add_string("general.name", "tiny-base")
    w.add_uint32("qwen4exp.block_count", 40)
    w.add_uint32("qwen4exp.embedding_length", 4)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", 8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    adir, _, _ = adapter_fixture(tmp)
    out = os.path.join(tmp, "sidecar.gguf")
    args = SimpleNamespace(base=base, adapter=adir, passes=2, cd_omega=0.0, out=out)
    write_sidecar(args)

    r = gguf.GGUFReader(out)
    got = str(bytes(r.get_field("qwen4exp.loop.base_identity").parts[-1]), "utf-8")
    want = checkpoint_identity([base])
    assert got == want, (got, want)
    assert got.startswith("tiny-base|"), got
    print(f"  sidecar identity: {got}")


SCRIPT = os.path.join(os.path.dirname(__file__), "..", "tools", "loop_adapter_gguf.py")


def source_shards(root, alignment=64):
    """Two GGUF shards of mixed tensor types; alignment declared only in the first."""
    rng = np.random.default_rng(7)
    f32 = rng.standard_normal((3, 4), dtype=np.float32)
    f16 = rng.standard_normal((5, 2)).astype(np.float16)
    q = gguf.quants.quantize(rng.standard_normal((2, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    paths = [os.path.join(root, "src-00001-of-00002.gguf"), os.path.join(root, "src-00002-of-00002.gguf")]

    w = gguf.GGUFWriter(paths[0], "qwen4exp")
    w.add_string("general.name", "tiny-src")
    w.add_custom_alignment(alignment)
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", 8)
    w.add_tensor("blk.0.attn_q.weight", f32)
    w.add_tensor("blk.0.ffn_down.weight", f16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    w = gguf.GGUFWriter(paths[1], "qwen4exp")
    w.add_string("general.name", "tiny-src")
    w.add_tensor("blk.1.attn_q.weight", q, raw_shape=(2, q.shape[-1]), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return paths


def build_export(root, alignment=64, passes=2, hc_lr=8):
    src_dir = os.path.join(root, "src")
    os.makedirs(src_dir)
    srcs = source_shards(src_dir, alignment)
    adir, cfg, _ = adapter_fixture(root)
    out = os.path.join(root, "out.gguf")
    p = subprocess.run(
        [sys.executable, SCRIPT, "--src", src_dir, "--adapter", adir,
         "--passes", str(passes), "--out", out],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr
    return srcs, adir, cfg, out


def adapter_expected(tensors, cfg, passes, hc_lr):
    """The sidecar layout, rebuilt from safetensors without calling the converter."""
    def pad(m, axis):
        if m.shape[axis] == hc_lr:
            return m
        widths = [(0, 0)] * m.ndim
        widths[axis] = (0, hc_lr - m.shape[axis])
        return np.pad(m, widths)

    def a(name):
        return np.ascontiguousarray(pad(tensors[name], 1).T)

    def b(name):
        return np.ascontiguousarray(pad(tensors[name], 0).T)

    def v(name):
        return tensors[name].reshape(-1)

    cs = int(cfg["core_start"])
    exp = {
        f"blk.{cs}.loop_we.norm_s.weight": v("workspace_entry.norm_s.weight"),
        f"blk.{cs}.loop_we.norm_a.weight": v("workspace_entry.norm_a.weight"),
        f"blk.{cs}.loop_we.a.weight":      a("workspace_entry.entry_a_t"),
        f"blk.{cs}.loop_we.b.weight":      b("workspace_entry.entry_b_t"),
    }
    for p in range(1, passes):
        exp[f"blk.{cs}.loop_we.gs.p{p}"] = v(f"pass.{p}.workspace_entry.gs_tanh")
        exp[f"blk.{cs}.loop_we.gm.p{p}"] = v(f"pass.{p}.workspace_entry.gm_tanh")
    for il in cfg["mixer_layers"]:
        exp[f"blk.{il}.loop_mixer.norm.weight"] = v(f"mixer.{il}.norm.weight")
        exp[f"blk.{il}.loop_mixer.a.weight"]    = a(f"mixer.{il}.mix_a_t")
        exp[f"blk.{il}.loop_mixer.b.weight"]    = b(f"mixer.{il}.mix_b_t")
        for p in range(1, passes):
            exp[f"blk.{il}.loop_mixer.gamma.p{p}"]  = v(f"pass.{p}.mixer.{il}.gamma_tanh")
            exp[f"blk.{il}.loop_mixer.dkappa.p{p}"] = v(f"pass.{p}.mixer.{il}.one_plus_dkappa_tanh")
    return exp


def expected_export(srcs, adir, cfg, passes, hc_lr):
    exp = {}
    for path in srcs:
        for t in gguf.GGUFReader(path).tensors:
            exp[t.name] = np.asarray(t.data)
    st = load_safetensors(os.path.join(adir, "loop_adapter_mlx.safetensors"))
    exp.update(adapter_expected(st, cfg, passes, hc_lr))
    return exp


def assert_tensors_exact(path, expected):
    """Every tensor byte-for-byte, and every alignment gap zero-filled."""
    r = gguf.GGUFReader(path)
    got = {t.name: t for t in r.tensors}
    assert set(got) == set(expected), (
        f"tensor set differs: missing {sorted(set(expected) - set(got))}, extra {sorted(set(got) - set(expected))}")
    for name in sorted(expected):
        data = np.asarray(got[name].data)
        want = expected[name]
        assert data.dtype == want.dtype and data.shape == want.shape, \
            f"{name}: {data.dtype}{data.shape} != {want.dtype}{want.shape}"
        if data.tobytes() != want.tobytes():
            bad = int(np.flatnonzero(np.frombuffer(data.tobytes(), np.uint8)
                                    != np.frombuffer(want.tobytes(), np.uint8))[0])
            raise AssertionError(
                f"{name}: byte {bad} differs "
                f"(0x{data.tobytes()[bad]:02x} != 0x{want.tobytes()[bad]:02x})")
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    ordered = sorted(r.tensors, key=lambda t: t.data_offset)
    for i, t in enumerate(ordered):
        end = ordered[i + 1].data_offset if i + 1 < len(ordered) else raw.nbytes
        assert not raw[t.data_offset + t.n_bytes:end].any(), f"{t.name}: nonzero alignment padding"
    return len(expected)


def test_export_byte_exact(tmp_path):
    """Re-read the export and compare every tensor against independently read sources."""
    tmp = str(tmp_path)
    passes, hc_lr = 2, 8
    srcs, adir, cfg, out = build_export(tmp, alignment=64, passes=passes, hc_lr=hc_lr)
    r = gguf.GGUFReader(out)
    assert r.alignment == 64, f"general.alignment {r.alignment} != 64"
    expected = expected_export(srcs, adir, cfg, passes, hc_lr)
    n = assert_tensors_exact(out, expected)
    print(f"  export byte-exact: {n} tensors, alignment {r.alignment}")

    bad = os.path.join(tmp, "bad.gguf")
    shutil.copyfile(out, bad)
    t = r.tensors[0]
    off = t.data_offset + t.n_bytes // 2
    with open(bad, "r+b") as f:
        f.seek(off)
        b = f.read(1)[0]
        f.seek(off)
        f.write(bytes([b ^ 0xFF]))
    try:
        assert_tensors_exact(bad, expected)
    except AssertionError as e:
        assert t.name in str(e), e
        print(f"  corruption detected: {e}")
    else:
        raise AssertionError("corrupted tensor was accepted")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        print("loop_adapter_gguf tests")
        test_metadata_roundtrip(tmp)
        test_quantized_shape_validation(tmp)
        test_adapter_layout(tmp)
        test_truncated_adapter_is_rejected(tmp)
        test_missing_adapter_config_is_rejected(tmp)
        test_sidecar_writes_checkpoint_identity(tmp)
        test_export_byte_exact(tmp)
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
