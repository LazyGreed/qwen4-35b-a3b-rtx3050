"""Fold the Looped Qwen4 adapter into a model GGUF.

Writes a single-file GGUF holding every tensor of the (possibly split) source
model plus the adapter tensors and the five loop metadata keys. The adapter is
optional state: with loop.n_passes = 1 the result runs exactly like the source.

    uv run tools/loop_adapter_gguf.py \\
        --src /nixcord/data/qwen4/models/UD-IQ3_XXS \\
        --adapter /nixcord/data/qwen4/adapters/looped-qwen4/mlx/default_t3 \\
        --passes 3 \\
        --out /nixcord/data/qwen4/models/Qwen4-looped-T3.gguf

The ~15 GB output is a full copy: GGUF is a single file, tensors cannot be
appended in place.
"""

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np
import gguf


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
        raw = np.frombuffer(blob[start:end], dtype=np.uint8)
        if info["dtype"] == "F32":
            out[name] = raw.view(np.float32).reshape(info["shape"])
        elif info["dtype"] == "BF16":
            out[name] = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])
        else:
            raise SystemExit(f"unsupported adapter dtype {info['dtype']} for {name}")
    return out


def pad_rank(m, rank, axis, name="adapter tensor"):
    """Zero-pad the rank axis to the engine's HC low rank (the maths is unchanged)."""
    if m.shape[axis] == rank:
        return m
    if m.shape[axis] > rank:
        raise SystemExit(f"{name}: rank {m.shape[axis]} exceeds the base model's hyper-connection low rank {rank}")
    pad = [(0, 0)] * m.ndim
    pad[axis] = (0, rank - m.shape[axis])
    return np.pad(m, pad)


def checkpoint_identity(paths):
    """Fingerprint a base checkpoint from its GGUF metadata (must match the engine).

    The engine builds the same string from general.name, the tensor count and the
    tensor element count, so an adapter exported against another checkpoint is
    rejected even when its architecture and dimensions happen to match.
    """
    name = ""
    n_tensors = 0
    n_elements = 0
    for path in paths:
        r = gguf.GGUFReader(path)
        if not name:
            f = r.get_field("general.name")
            if f is not None:
                name = str(bytes(f.parts[-1]), "utf-8")
        n_tensors += len(r.tensors)
        for t in r.tensors:
            n_elements += int(np.prod(t.shape))
    return f"{name}|{n_tensors}|{n_elements}"


def adapter_tensors(adapter_dir, cfg, passes, hc_lr):
    """Map the exported adapter onto the tensor names and layouts the engine loads.

    Matrices are stored ggml-style with the contraction axis as ne[0], so the
    low-rank factors are transposed; the rank is zero-padded to the base
    model's HC low rank (identical result). Norm and gate vectors are 1-D of
    hc*hidden elements. Returns {name: (array in ne order, shape in row-major
    order or None for 1-D)}.
    """
    for key in ("core_start", "core_end", "mixer_layers", "hc_count", "hidden_size"):
        if key not in cfg:
            raise SystemExit(f"adapter config loop_adapter_mlx.json is missing required key '{key}'")

    tensors = load_safetensors(os.path.join(adapter_dir, "loop_adapter_mlx.safetensors"))
    cs = int(cfg["core_start"])
    hc = int(cfg["hc_count"])
    n  = hc * int(cfg["hidden_size"])

    # Every tensor the engine will require for these passes and mixers must be
    # present: a partial adapter used to load and silently disable part of the loop.
    required = [
        "workspace_entry.norm_s.weight",
        "workspace_entry.norm_a.weight",
        "workspace_entry.entry_a_t",
        "workspace_entry.entry_b_t",
    ]
    for p in range(1, passes):
        required += [f"pass.{p}.workspace_entry.gs_tanh", f"pass.{p}.workspace_entry.gm_tanh"]
    for il in cfg["mixer_layers"]:
        required += [f"mixer.{il}.norm.weight", f"mixer.{il}.mix_a_t", f"mixer.{il}.mix_b_t"]
        for p in range(1, passes):
            required += [f"pass.{p}.mixer.{il}.gamma_tanh", f"pass.{p}.mixer.{il}.one_plus_dkappa_tanh"]
    missing = [name for name in required if name not in tensors]
    if missing:
        raise SystemExit(f"adapter is missing required tensor(s): {', '.join(missing)}")

    out = {}

    # ne[0] is the contraction axis and the fastest, so it must be the last
    # numpy axis of the stored array: [k, r] and [r, n] both get transposed.
    def factor_a(m, name):                 # [k, r] -> ne (k, hc_lr)
        return np.ascontiguousarray(pad_rank(m, hc_lr, axis=1, name=name).T), None

    def factor_b(m, name):                 # [r, n] -> ne (hc_lr, n)
        return np.ascontiguousarray(pad_rank(m, hc_lr, axis=0, name=name).T), None

    def vector(m, name):                   # [hc, d] or [hc*d] -> ne (hc*d,)
        if m.size != n:
            raise SystemExit(f"adapter tensor '{name}' has {m.size} elements, expected {n} (hc_count * hidden_size)")
        return m.reshape(-1), None

    out[f"blk.{cs}.loop_we.norm_s.weight"] = vector(tensors["workspace_entry.norm_s.weight"], "workspace_entry.norm_s.weight")
    out[f"blk.{cs}.loop_we.norm_a.weight"] = vector(tensors["workspace_entry.norm_a.weight"], "workspace_entry.norm_a.weight")
    out[f"blk.{cs}.loop_we.a.weight"]      = factor_a(tensors["workspace_entry.entry_a_t"], "workspace_entry.entry_a_t")
    out[f"blk.{cs}.loop_we.b.weight"]      = factor_b(tensors["workspace_entry.entry_b_t"], "workspace_entry.entry_b_t")
    for p in range(1, passes):
        out[f"blk.{cs}.loop_we.gs.p{p}"] = vector(tensors[f"pass.{p}.workspace_entry.gs_tanh"], f"pass.{p}.workspace_entry.gs_tanh")
        out[f"blk.{cs}.loop_we.gm.p{p}"] = vector(tensors[f"pass.{p}.workspace_entry.gm_tanh"], f"pass.{p}.workspace_entry.gm_tanh")
    for il in cfg["mixer_layers"]:
        out[f"blk.{il}.loop_mixer.norm.weight"] = vector(tensors[f"mixer.{il}.norm.weight"], f"mixer.{il}.norm.weight")
        out[f"blk.{il}.loop_mixer.a.weight"]    = factor_a(tensors[f"mixer.{il}.mix_a_t"], f"mixer.{il}.mix_a_t")
        out[f"blk.{il}.loop_mixer.b.weight"]    = factor_b(tensors[f"mixer.{il}.mix_b_t"], f"mixer.{il}.mix_b_t")
        for p in range(1, passes):
            out[f"blk.{il}.loop_mixer.gamma.p{p}"]  = vector(tensors[f"pass.{p}.mixer.{il}.gamma_tanh"], f"pass.{p}.mixer.{il}.gamma_tanh")
            out[f"blk.{il}.loop_mixer.dkappa.p{p}"] = vector(tensors[f"pass.{p}.mixer.{il}.one_plus_dkappa_tanh"], f"pass.{p}.mixer.{il}.one_plus_dkappa_tanh")
    return out


# The engine refuses a sidecar whose binding does not match the loaded base.
BINDING_KEYS = ("block_count", "embedding_length", "hyper_connection.low_rank")


def write_sidecar(args):
    base_paths = sorted(glob.glob(os.path.join(args.base, "*.gguf"))) if os.path.isdir(args.base) else [args.base]
    if not base_paths:
        raise SystemExit(f"no GGUF in {args.base}")
    base = base_paths[0]
    r = gguf.GGUFReader(base)
    arch = str(bytes(r.get_field("general.architecture").parts[-1]), "utf-8")

    def value(key):
        f = r.get_field(f"{arch}.{key}")
        if f is None:
            raise SystemExit(f"base model has no {arch}.{key}")
        return f.contents()

    with open(os.path.join(args.adapter, "loop_adapter_mlx.json")) as f:
        cfg = json.load(f)
    hc_lr = int(value("hyper_connection.low_rank"))
    extra = adapter_tensors(args.adapter, cfg, args.passes, hc_lr)

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists, refusing to overwrite")
    w = gguf.GGUFWriter(args.out, arch, endianess=gguf.GGUFEndian.LITTLE)
    w.add_string("general.name", os.path.basename(args.adapter) + "-loop-adapter")
    w.add_uint32(f"{arch}.loop.adapter_version", 1)
    w.add_string(f"{arch}.loop.base_identity", checkpoint_identity(base_paths))
    for key in BINDING_KEYS:
        v = value(key)
        if isinstance(v, int):
            w.add_uint32(f"{arch}.{key}", v)
        else:
            raise SystemExit(f"unexpected type for {key}: {type(v)}")
    w.add_uint32(f"{arch}.loop.n_passes", args.passes)
    w.add_uint32(f"{arch}.loop.core_start", int(cfg["core_start"]))
    w.add_uint32(f"{arch}.loop.core_end", int(cfg["core_end"]))
    w.add_array(f"{arch}.loop.mixer_layers", [int(x) for x in cfg["mixer_layers"]])
    w.add_float32(f"{arch}.loop.cd_omega", float(args.cd_omega))
    for name, (arr, raw_shape) in extra.items():
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_shape=raw_shape)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.2f} MB): {len(extra)} tensors, "
          f"passes {args.passes}, core {cfg['core_start']}..{cfg['core_end']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="model GGUF file or directory of shards")
    ap.add_argument("--adapter-only", action="store_true",
                    help="write only the adapter sidecar (tensors + loop metadata + base binding)")
    ap.add_argument("--base", help="base model GGUF/dir to bind the sidecar to (with --adapter-only)")
    ap.add_argument("--adapter", required=True, help="adapter dir with loop_adapter_mlx.{json,safetensors}")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--cd-omega", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.adapter_only:
        if not args.base:
            raise SystemExit("--adapter-only needs --base to bind the sidecar to")
        return write_sidecar(args)
    if not args.src:
        raise SystemExit("--src is required")
    srcs = sorted(glob.glob(os.path.join(args.src, "*.gguf"))) if os.path.isdir(args.src) else [args.src]
    if not srcs:
        raise SystemExit(f"no GGUF in {args.src}")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists, refusing to overwrite")

    with open(os.path.join(args.adapter, "loop_adapter_mlx.json")) as f:
        cfg = json.load(f)
    readers = [gguf.GGUFReader(p) for p in srcs]
    first = readers[0]
    arch = None
    for r in readers:
        a = r.get_field("general.architecture")
        if a is not None:
            arch = str(bytes(a.parts[-1]), "utf-8")
    if arch is None:
        raise SystemExit("no general.architecture in the source")
    hc_lr = 128
    for r in readers:
        f = r.get_field(f"{arch}.hyper_connection.low_rank")
        if f is not None:
            hc_lr = int(f.parts[-1][0])
    extra = adapter_tensors(args.adapter, cfg, args.passes, hc_lr)

    print(f"{len(srcs)} shard(s), arch {arch}, {sum(len(r.tensors) for r in readers)} tensors, "
          f"{len(extra)} adapter tensors, hc rank {hc_lr}")

    writer = gguf.GGUFWriter(args.out, arch, endianess=gguf.GGUFEndian.LITTLE)
    # every source field, in order, with its original type
    seen = set()
    alignment = None
    for r in readers:
        for key, field in r.fields.items():
            if key in seen or key.startswith("GGUF.") or key in ("split.no", "split.count"):
                continue
            seen.add(key)
            if key == "general.alignment":
                # copied as a plain key this would make the reader skip padding
                # the writer never wrote; set it on the writer instead
                alignment = int(field.contents())
                continue
            sub = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), vtype=field.types[0], sub_type=sub)
    if alignment is not None:
        writer.add_custom_alignment(alignment)
    writer.add_uint32(f"{arch}.loop.n_passes", args.passes)
    writer.add_uint32(f"{arch}.loop.core_start", int(cfg["core_start"]))
    writer.add_uint32(f"{arch}.loop.core_end", int(cfg["core_end"]))
    writer.add_array(f"{arch}.loop.mixer_layers", [int(x) for x in cfg["mixer_layers"]])
    writer.add_float32(f"{arch}.loop.cd_omega", float(args.cd_omega))

    # The writer keeps shapes in row-major order and reverses them into ggml
    # ne order when writing, and raw_shape is a *byte* shape when raw_dtype is
    # given: innermost dimension = bytes per row. The reader hands back ne
    # order, so reverse it here; the block-size check then runs on real values.
    plain = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    for r in readers:
        for t in r.tensors:
            if t.tensor_type in plain:
                writer.add_tensor(t.name, np.asarray(t.data), raw_shape=tuple(reversed(t.shape)))
            elif t.data.dtype == np.uint8:
                byte_shape = (*reversed(t.shape[1:]), int(t.data.shape[-1]))
                writer.add_tensor(t.name, np.asarray(t.data), raw_shape=byte_shape, raw_dtype=t.tensor_type)
            else:
                writer.add_tensor(t.name, np.asarray(t.data), raw_shape=tuple(reversed(t.shape)), raw_dtype=t.tensor_type)
    for name, (arr, raw_shape) in extra.items():
        writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_shape=raw_shape)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
