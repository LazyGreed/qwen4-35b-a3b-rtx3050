#!/usr/bin/env python3
"""Keep the engram GGUF from crowding the page cache.

The Qwen4 engram table is mmap'd read-only and read row by row. Its pages are
clean, so they can be dropped from the page cache with POSIX_FADV_DONTNEED at
any time; the next read simply faults them back in. Dropping them periodically
leaves the page cache to the MoE expert weights, which are the real working set.

Only file-backed clean pages are dropped: no data is lost, nothing is written.
Usage: cache-governor.py <engram.gguf> [--interval 30] [--min-avail-gib 4]
"""
import argparse
import os
import time


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engram")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--min-avail-gib", type=float, default=4.0)
    args = ap.parse_args()

    fd = os.open(args.engram, os.O_RDONLY)
    size = os.fstat(fd).st_size
    dropped = 0
    try:
        while True:
            time.sleep(args.interval)
            if mem_available_gib() > args.min_avail_gib:
                continue
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
            dropped += 1
            print(f"dropped engram page cache ({dropped} times, "
                  f"MemAvailable {mem_available_gib():.1f} GiB)", flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
