# Outcome of the second prediction: Qwen4-35B-A3B GSQ-RCO IQ2_S on a GTX 1650 laptop

Measured on 2026-12-24, after the [prediction](qwen4-35b-iq2_s-second.md) was committed. Both rules set in advance are met.

1. **Speed: predicted 24.2 tokens/s, measured 25.0. The error is -3.6%** (limit: 10%).
2. **Choice: the planner's setup is 1.4% slower than the fastest of the 15 one-user setups measured** (limit: 5%).

![Predicted and measured speed of six configurations](qwen4-35b-iq2_s-second-measured.svg)

| Configuration | Predicted tok/s | Measured tok/s | Error |
|---|---|---|---|
| **2 GPU layers, 1074 MiB cache, CPU does half the misses** (the planner's choice) | 24.2 | 25.0 | -3.6% |
| 4 GPU layers, 654 MiB cache, CPU does half the misses | 23.9 | 23.4 | +2.0% |
| 1426 MiB cache, CPU does half the misses | 23.8 | 25.4 | -6.2% |
| 6 GPU layers, 306 MiB cache, CPU does half the misses | 23.3 | 21.0 | +11.0% |
| 2 GPU layers, 1074 MiB cache | 22.5 | 24.2 | -7.0% |
| 5 GPU layers, 472 MiB cache | 21.0 | 21.9 | -4.1% |

The average error over the six is 5.6%, ignoring the sign. Each measured figure is a median: 15 answers for the planner's
choice, 9 for the others.

The planner's choice is 56% faster than the settings llama.cpp chooses by itself (`--moe-cache-fit`, 16.0 tokens/s). In the
[first test](qwen4-35b-iq2_s-measured.md) its choice was 23% faster.

## What this does and does not show

- It shows that the planner can choose well between settings it has never tried, for a model that was measured before.
- It does not show that speeds are this accurate for a new model. With data from another model only, the corrected formula
  would have been about 21% too fast.
- Small caches are still its weak point: the largest error, +11.0%, is again on the smallest cache with the CPU helping.
- Everything was measured on one PC with one GPU.
- **It says nothing about a PC that is short of RAM.** 13.1 GB was free here, so every expert fitted in RAM.

## Correction: too little RAM is a cliff

The formula used for this prediction treated RAM as a second cache and expected few SSD reads when some experts do not fit.
The two predictions never tested that part. An accident did: a run started one minute after Windows, when less RAM was free,
fell to 8.4 tokens/s. A controlled test followed on the same day (`benchmarks/qwen4-driver-check.toml`, results in
`results/driver-621.47`). It starts the same setup with less and less free RAM:

| Setup | Free RAM | Needed | Measured tok/s | First token | SSD read per token written |
|---|---|---|---|---|---|
| 2 GPU layers, 1074 MiB cache | 11.5 GB | 11.2 GB | 23.4 | 3.3 s | 1 MB |
| the same | 10.7 GB | 11.2 GB | 8.4 | 8.4 s | 74 MB |
| the same | 9.7 GB | 11.2 GB | 7.6 | 9.6 s | 81 MB |
| 6 GPU layers, 306 MiB cache | 10.7 GB | 10.4 GB | 19.0 | 3.7 s | 3 MB |

The CPU does half of the cache misses in all four.

- **Being 0.5 GB short costs 64% of the speed**, and being 1.5 GB short is only a little worse.
- **The best setup depends on the free RAM.** With 10.7 GB free, the setup that puts more layers on the GPU is 2.3 times faster
  than the one that wins when RAM is plentiful.
- The planner now follows a simple rule: if the experts do not fit in RAM, every cache miss is read from the SSD. Nothing was
  fitted for it; the SSD's speed was measured separately. For the three runs that were short of RAM, including the accident, it
  is 2% to 11% too slow. The old formula was about 200% too fast.
- With enough RAM, the corrected planner chooses the 1426 MiB cache, which is the fastest setup measured here.

The graphics driver was updated from 566.14 to 621.47 before these runs. llama.cpp's own choice ran at 16.2 tokens/s, against 16.0
before, so the driver made no clear difference.

To redo the table and the chart: `tierserve check results/predictions/qwen4-35b-iq2_s-second.json --limit 10 --plot results/predictions/qwen4-35b-iq2_s-second-measured.svg`
