#!/usr/bin/env python3
"""Size inventory of a LookAtMyQuant packed checkpoint.

Reads the Hugging Face file tree (or a local directory) and reports what a
build actually costs, split into the parts that matter for us: the layer
shards, the engram/PLE table, the output head and everything else. This is
how the advertised "14.7 GB" is checked against the bytes on disk before
downloading 20+ GB.

Usage:
  tools/lamq_inventory.py shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB
  tools/lamq_inventory.py /nixcord/data/qwen4/models/qwen4-lamq-14.7
"""
import json
import os
import sys
import urllib.request

GROUPS = (
    ("layers", lambda p: p.startswith("layer_")),
    ("engram/PLE", lambda p: p.startswith("embed") or "ple" in p),
    ("output head", lambda p: p.startswith("head")),
    ("other weights", lambda p: p.endswith(".safetensors")),
)


def remote(repo):
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = json.load(r)
    return {f["path"]: f.get("size", 0) for f in tree if f["type"] == "file"}


def local(path):
    out = {}
    for base, _, files in os.walk(path):
        for f in files:
            p = os.path.join(base, f)
            out[os.path.relpath(p, path)] = os.path.getsize(p)
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.split("Usage:", 1)[1].strip())
    target = sys.argv[1]
    files = local(target) if os.path.isdir(target) else remote(target)

    total = sum(files.values())
    print(f"{target}\n  total {total / 1e9:.2f} GB ({total / 2**30:.2f} GiB), {len(files)} files")
    rest = dict(files)
    for name, match in GROUPS:
        hit = {p: v for p, v in rest.items() if match(p)}
        rest = {p: v for p, v in rest.items() if p not in hit}
        print(f"  {name:15s} {sum(hit.values()) / 1e9:7.2f} GB")
    print(f"  {'other':15s} {sum(rest.values()) / 1e9:7.2f} GB")

    # the split layout gives the PLE and expert tables their own files
    for p, v in sorted(files.items(), key=lambda kv: -kv[1])[:5]:
        print(f"    largest: {p} {v / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
