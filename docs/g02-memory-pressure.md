# G02: where the memory pressure actually goes

One 26,650-token prefill with warm weights, balanced profile (32K context,
`-ncmoe 36`, q8_0 KV, MTP n-max 2), sampled every 0.5 s by
`scripts/bench_api.py`. Raw numbers in `benchmarks/g02_32k_pressure.json`.

| Counter | During the run |
|---|---|
| Swap used, zram (`/dev/zram0`, prio 100) | 565.8 -> 596.1 MiB (+30 MiB) |
| Swap used, disk (`/swap/swapfile`, prio -1) | **0.0 MiB, unchanged** |
| Pages swapped out / in | 3286 / 2196 |
| Major faults | 2283 |
| NVMe reads | 166.6 MiB |
| MemAvailable | 16.7 - 17.4 GiB |
| Memory pressure (PSI some/full avg10, max) | 0.2 / 0.2 |
| Server RSS / VmSwap | 17.4 GiB / 0 MiB |
| VRAM / GPU temp / power | 5.1-5.2 GiB / 79.3 C / 60.4 W |
| Prefill / decode | 216.6 tok/s / 22.97 tok/s (MTP accepted 35/54) |

## What it means

- **Nothing reached the NVMe through swap.** With zram at priority 100 ahead of
  the 20G swapfile, anonymous pages compress in RAM and the disk swapfile was
  never touched, even at `vm.swappiness = 150`. A swap-thrashing story has to
  show the swapfile's used count rising; it does not here.
- **The reads are file-backed, not swap.** 166 MiB of NVMe reads with 2283
  major faults is the expert and engram pages being faulted back in from the
  page cache's evictions, which is the normal cost of mmap + lazy loading, not
  swapping.
- **No pressure signal.** PSI stayed at 0.2 avg10 at the worst moment, and
  MemAvailable never dropped below 16.7 GiB.

## Caveats

- Weights were already in the page cache. A run with a cold page cache is a
  different regime and is not what these numbers show.
- This is one run with aggregate counters, not a per-page attribution: it shows
  where the bytes went (zram, not disk), not which allocation caused each
  eviction.
- The disk swapfile still matters as a last resort when zram fills; it just did
  not fill at 32K on this box.
