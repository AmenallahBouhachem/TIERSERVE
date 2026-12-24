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

## Correction: too little RAM is far worse than the formula says

The formula treats RAM as a second cache and expects few SSD reads when some experts do not fit. That part was never tested by
the two predictions. It was tested by accident on the same day: the planner's choice was run again one minute after Windows had
started, with 11.0 GB free instead of 13.1 GB. The model then lacked about 2.5 GB of RAM.

| | Enough RAM | About 2.5 GB short |
|---|---|---|
| Speed | 25.0 tok/s | 8.4 tok/s |
| First token | 3.1 s | 8.5 s |
| Read from the SSD, per token written | 0.2 MB | 72 MB (formula: under 10 MB) |

The graphics driver was also updated between the two runs, so this comparison is not clean. A controlled test is prepared in
`benchmarks/qwen4-driver-check.toml`. Until the formula is corrected, the predicted speeds only hold when every expert fits in RAM.

To redo the table and the chart: `tierserve check results/predictions/qwen4-35b-iq2_s-second.json --limit 10 --plot results/predictions/qwen4-35b-iq2_s-second-measured.svg`
