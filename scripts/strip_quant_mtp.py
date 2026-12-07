#!/usr/bin/env python3
"""Strip shared embeddings/head from Qwen4 MTP GGUF and optionally quantize experts.

1. Reads `/nixcord/data/qwen4/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (32 tensors, ~1.9 GiB)
   and writes a stripped GGUF without `output.weight` and `token_embd.weight`
   (preserving all metadata & the other 30 tensors byte-exact) to
   `/nixcord/data/qwen4/models/MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf` (~873 MiB).
2. With `--quant`, invokes `llama-quantize --allow-requantize` with `--tensor-type`
   rules to quantize MoE experts to `IQ3_XXS` (~351 MiB) and/or `IQ2_S` (~303 MiB)
   while keeping `attn`, `hc`, and `eh_proj` tensors in `Q8_0` or `Q4_K`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Set

DEFAULT_INPUT = "/nixcord/data/qwen4/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
DEFAULT_OUTPUT = "/nixcord/data/qwen4/models/MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf"
DEFAULT_QUANTIZE_BIN = "/home/k/Projects/Qwen4/engines/llama.cpp/build/bin/llama-quantize"
DEFAULT_DROP_TENSORS = ("output.weight", "token_embd.weight")
DEFAULT_QUANTS = ("IQ3_XXS", "IQ2_S")

GGUF_PY_FALLBACK = Path(__file__).resolve().parent.parent / "engines" / "llama.cpp" / "gguf-py"
HEADER_PSEUDO_KEYS = frozenset({"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"})


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        if GGUF_PY_FALLBACK.is_dir():
            sys.path.insert(0, str(GGUF_PY_FALLBACK))
            import gguf  # type: ignore
            return gguf
        raise ImportError(
            f"Could not import `gguf` and fallback path not found: {GGUF_PY_FALLBACK}"
        )


def _copy_all_metadata(reader, writer, gguf) -> int:
    """Copy every metadata KV field from reader to writer preserving exact types."""
    copied = 0
    for key, field in reader.fields.items():
        if key in HEADER_PSEUDO_KEYS or key == "general.architecture":
            continue
        vtype = field.types[0]
        sub_type = field.types[1] if vtype == gguf.GGUFValueType.ARRAY and len(field.types) > 1 else None
        val = field.contents()
        writer.add_key_value(key, val, vtype, sub_type=sub_type)
        copied += 1
    return copied


def strip_mtp_gguf(
    input_path: str,
    output_path: str,
    drop_tensors: Set[str],
) -> None:
    """Strip specified tensors from MTP GGUF while preserving all metadata and remaining tensors byte-exact."""
    gguf = _import_gguf()
    t0 = time.perf_counter()

    reader = gguf.GGUFReader(input_path, "r")
    arch_field = reader.fields.get("general.architecture")
    arch = str(arch_field.contents()) if arch_field is not None else "qwen4exp"

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    writer = gguf.GGUFWriter(str(tmp_path), arch=arch, use_temp_file=False)
    n_kv = _copy_all_metadata(reader, writer, gguf)

    kept = 0
    dropped: List[str] = []
    kept_bytes = 0
    dropped_bytes = 0

    for tensor in reader.tensors:
        if tensor.name in drop_tensors:
            dropped.append(tensor.name)
            dropped_bytes += int(tensor.n_bytes)
            continue
        writer.add_tensor(
            tensor.name,
            tensor.data,
            raw_dtype=tensor.tensor_type,
        )
        kept += 1
        kept_bytes += int(tensor.n_bytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    os.replace(tmp_path, out_path)
    out_mib = out_path.stat().st_size / 1048576.0
    elapsed = time.perf_counter() - t0
    print(
        f"[strip] Wrote {out_path} ({out_mib:.2f} MiB) in {elapsed:.2f}s | "
        f"kv={n_kv + 1}, kept={kept} tensors ({kept_bytes / 1048576:.2f} MiB), "
        f"dropped={len(dropped)} ({', '.join(dropped)}; {dropped_bytes / 1048576:.2f} MiB)"
    )


def _derive_quant_output_path(stripped_path: str, quant_type: str) -> str:
    p = Path(stripped_path)
    stem = p.stem
    for suffix in ("-Q8_0", "-F16", "-BF16", "-F32"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return str(p.with_name(f"{stem}-{quant_type.upper()}{p.suffix}"))


def build_quantize_cmd(
    quantize_bin: str,
    stripped_path: str,
    quant_type: str,
    out_path: str,
    attn_type: str,
    hc_type: str,
    eh_proj_type: str,
    shexp_type: str,
    imatrix: Optional[str] = None,
    threads: Optional[int] = None,
) -> List[str]:
    """Construct the llama-quantize command with selective --tensor-type rules."""
    cmd: List[str] = [quantize_bin, "--allow-requantize"]
    if imatrix:
        cmd.extend(["--imatrix", imatrix])

    # Keep sensitive non-expert projections (attn / hc / eh_proj / shared expert) high-precision.
    tensor_rules = [
        ("attn_q", attn_type),
        ("attn_k", attn_type),
        ("attn_v", attn_type),
        ("attn_output", attn_type),
        ("hc_", hc_type),
        ("eh_proj", eh_proj_type),
        ("ffn_gate_shexp", shexp_type),
        ("ffn_up_shexp", shexp_type),
        ("ffn_down_shexp", shexp_type),
    ]
    for pattern, dtype in tensor_rules:
        cmd.extend(["--tensor-type", f"{pattern}={dtype.lower()}"])

    cmd.extend([stripped_path, out_path, quant_type.upper()])
    if threads is not None and threads > 0:
        cmd.append(str(threads))
    return cmd


def run_quantizations(
    quantize_bin: str,
    stripped_path: str,
    quant_types: Sequence[str],
    attn_type: str,
    hc_type: str,
    eh_proj_type: str,
    shexp_type: str,
    imatrix: Optional[str] = None,
    threads: Optional[int] = None,
    dry_run: bool = False,
) -> None:
    if not dry_run and not os.path.isfile(quantize_bin):
        raise FileNotFoundError(f"llama-quantize binary not found: {quantize_bin}")

    for qtype in quant_types:
        out_path = _derive_quant_output_path(stripped_path, qtype)
        cmd = build_quantize_cmd(
            quantize_bin=quantize_bin,
            stripped_path=stripped_path,
            quant_type=qtype,
            out_path=out_path,
            attn_type=attn_type,
            hc_type=hc_type,
            eh_proj_type=eh_proj_type,
            shexp_type=shexp_type,
            imatrix=imatrix,
            threads=threads,
        )
        print(f"[quant] {qtype.upper()} -> {out_path}")
        print(f"        cmd: {' '.join(cmd)}")
        if dry_run:
            continue

        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        out_mib = Path(out_path).stat().st_size / 1048576.0
        print(f"[quant] Completed {out_path} ({out_mib:.2f} MiB) in {time.perf_counter() - t0:.2f}s")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strip output.weight/token_embd.weight from MTP GGUF and optionally quantize experts."
    )
    p.add_argument("--input", default=DEFAULT_INPUT, help="Source MTP GGUF path")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Stripped shared MTP GGUF path")
    p.add_argument(
        "--drop-tensors",
        default=",".join(DEFAULT_DROP_TENSORS),
        help="Comma-separated tensor names to drop (default: output.weight,token_embd.weight)",
    )
    p.add_argument(
        "--skip-strip",
        action="store_true",
        help="Skip stripping and use existing --output as input to --quant",
    )
    p.add_argument(
        "--quant",
        nargs="*",
        default=None,
        metavar="TYPE",
        help="Run llama-quantize on stripped GGUF; omit values for default [IQ3_XXS, IQ2_S]",
    )
    p.add_argument(
        "--quantize-bin",
        default=DEFAULT_QUANTIZE_BIN,
        help="Path to llama-quantize binary",
    )
    p.add_argument(
        "--keep-type",
        choices=("q8_0", "q4_k"),
        default="q8_0",
        help="Default precision for kept attn/hc/eh_proj/shexp tensors (default: q8_0)",
    )
    p.add_argument("--attn-type", choices=("q8_0", "q4_k"), default=None, help="Override attn tensor type")
    p.add_argument("--hc-type", choices=("q8_0", "q4_k"), default=None, help="Override hc tensor type")
    p.add_argument("--eh-proj-type", choices=("q8_0", "q4_k"), default=None, help="Override eh_proj tensor type")
    p.add_argument("--shexp-type", choices=("q8_0", "q4_k"), default=None, help="Override shared expert tensor type")
    p.add_argument("--imatrix", default=None, help="Optional imatrix file passed to llama-quantize")
    p.add_argument("--threads", type=int, default=None, help="Optional thread count for llama-quantize")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print llama-quantize commands without executing them",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    drop_set = {t.strip() for t in args.drop_tensors.split(",") if t.strip()}

    if not args.skip_strip:
        strip_mtp_gguf(args.input, args.output, drop_set)
    elif not os.path.isfile(args.output):
        raise FileNotFoundError(f"--skip-strip set, but stripped file not found: {args.output}")

    if args.quant is not None:
        quant_types = list(args.quant) if len(args.quant) > 0 else list(DEFAULT_QUANTS)
        run_quantizations(
            quantize_bin=args.quantize_bin,
            stripped_path=args.output,
            quant_types=quant_types,
            attn_type=args.attn_type or args.keep_type,
            hc_type=args.hc_type or args.keep_type,
            eh_proj_type=args.eh_proj_type or args.keep_type,
            shexp_type=args.shexp_type or args.keep_type,
            imatrix=args.imatrix,
            threads=args.threads,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
