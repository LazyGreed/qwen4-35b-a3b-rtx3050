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


ADAPTER_NAME = {
    "workspace_entry.norm_s.weight": ("blk.{cs}.loop_we.norm_s.weight", None),
    "workspace_entry.norm_a.weight": ("blk.{cs}.loop_we.norm_a.weight", None),
    "workspace_entry.entry_a_t":     ("blk.{cs}.loop_we.a.weight",      None),
    "workspace_entry.entry_b_t":     ("blk.{cs}.loop_we.b.weight",      None),
}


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


def pad_rank(m, rank, axis):
    """Zero-pad the rank axis to the engine's HC low rank (the maths is unchanged)."""
    if m.shape[axis] == rank:
        return m
    assert m.shape[axis] < rank, (m.shape, rank)
    pad = [(0, 0)] * m.ndim
    pad[axis] = (0, rank - m.shape[axis])
    return np.pad(m, pad)


def adapter_tensors(adapter_dir, cfg, passes, hc_lr):
    """Map the exported adapter onto the tensor names the engine loads.

    Matrices are stored ggml-style: the contraction axis is ne[0], so the numpy
    [k, r] / [r, n] arrays are transposed. Gate vectors stay 1-D; the loader
    reshapes them to [n_embd, hc].
    """
    tensors = load_safetensors(os.path.join(adapter_dir, "loop_adapter_mlx.safetensors"))
    cs = int(cfg["core_start"])
    out = {}
    for src, dst in ADAPTER_NAME.items():
        if src not in tensors:
            continue
        arr = tensors[src]
        if arr.ndim == 2 and arr.shape[0] > arr.shape[1]:
            arr = pad_rank(arr, hc_lr, axis=1)  # [k, r] -> [k, hc_lr]
            arr = np.ascontiguousarray(arr.T)   # ne = (hc_lr, k)
        elif arr.ndim == 2:
            arr = pad_rank(arr, hc_lr, axis=0)  # [r, n] -> [hc_lr, n]
        else:
            arr = arr.reshape(-1)
        out[dst[0].format(cs=cs)] = (arr, tensors[src].shape if tensors[src].ndim == 2 else None)
    for p in range(1, passes):
        out[f"blk.{cs}.loop_we.gs.p{p}"] = (tensors[f"pass.{p}.workspace_entry.gs_tanh"].reshape(-1), None)
        out[f"blk.{cs}.loop_we.gm.p{p}"] = (tensors[f"pass.{p}.workspace_entry.gm_tanh"].reshape(-1), None)
    for il in cfg["mixer_layers"]:
        out[f"blk.{il}.loop_mixer.norm.weight"] = (tensors[f"mixer.{il}.norm.weight"].reshape(-1), None)
        a = np.ascontiguousarray(pad_rank(tensors[f"mixer.{il}.mix_a_t"], hc_lr, axis=1).T)
        b = pad_rank(tensors[f"mixer.{il}.mix_b_t"], hc_lr, axis=0)
        out[f"blk.{il}.loop_mixer.a"] = (a, tensors[f"mixer.{il}.mix_a_t"].shape)
        out[f"blk.{il}.loop_mixer.b"] = (b, tensors[f"mixer.{il}.mix_b_t"].shape)
        for p in range(1, passes):
            out[f"blk.{il}.loop_mixer.gamma.p{p}"]  = (tensors[f"pass.{p}.mixer.{il}.gamma_tanh"].reshape(-1), None)
            out[f"blk.{il}.loop_mixer.dkappa.p{p}"] = (tensors[f"pass.{p}.mixer.{il}.one_plus_dkappa_tanh"].reshape(-1), None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="model GGUF file or directory of shards")
    ap.add_argument("--adapter", required=True, help="adapter dir with loop_adapter_mlx.{json,safetensors}")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--cd-omega", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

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
    for r in readers:
        for key, field in r.fields.items():
            if key in seen or key in ("split.no", "split.count"):
                continue
            seen.add(key)
            sub = field.types[-1] if field.types else None
            writer.add_key_value(key, field.parts[-1], vtype=field.types[0], sub_type=sub)
    writer.add_uint32(f"{arch}.loop.n_passes", args.passes)
    writer.add_uint32(f"{arch}.loop.core_start", int(cfg["core_start"]))
    writer.add_uint32(f"{arch}.loop.core_end", int(cfg["core_end"]))
    writer.add_array(f"{arch}.loop.mixer_layers", [int(x) for x in cfg["mixer_layers"]])
    writer.add_float32(f"{arch}.loop.cd_omega", float(args.cd_omega))

    # TensoInfo is filled in directly: add_tensor() reads raw_shape as a byte
    # shape, and the merged ragged tensors (hc_*_down_inject, ne0 = 260) fail
    # that check even though llama.cpp handles them.
    for r in readers:
        for t in r.tensors:
            writer.tensors[0][t.name] = gguf.gguf_writer.TensorInfo(
                shape=t.shape, dtype=t.tensor_type, nbytes=t.data.nbytes, tensor=t.data)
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
