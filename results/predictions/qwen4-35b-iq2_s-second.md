# Second prediction: Qwen4-35B-A3B GSQ-RCO IQ2_S on a GTX 1650 laptop

Written on 2026-12-24, after the [first test](qwen4-35b-iq2_s-measured.md) and before any of the six configurations below
was run. All the predicted configurations are in [qwen4-35b-iq2_s-second.json](qwen4-35b-iq2_s-second.json).

| Configuration | Predicted tok/s |
|---|---|
| **2 GPU layers, 1074 MiB cache, CPU does half the misses** (the planner's choice) | 24.2 |
| 4 GPU layers, 654 MiB cache, CPU does half the misses | 23.9 |
| 1426 MiB cache, CPU does half the misses | 23.8 |
| 6 GPU layers, 306 MiB cache, CPU does half the misses | 23.3 |
| 2 GPU layers, 1074 MiB cache | 22.5 |
| 5 GPU layers, 472 MiB cache | 21.0 |

**Rules set in advance.** The results will be published either way.

1. Speed: the planner's choice is predicted within 10%, so the median measured speed is between 21.96 and
   26.83 tokens/s.
2. Choice: it is at most 5% slower than the fastest configuration measured in either test.

This test is easier than the first one, because the formula has now seen eight other configurations of this model.
That is why the limit is 10% and not 20%.

## What changed in the formula

- **Cache hits** are read off the measured curve on a square-root scale, because the most used experts are cached first. A
  straight line predicted 11% of hits for a small cache, where 24% was measured.
- **RAM is treated as a second, larger cache.** The experts that do not fit are the least used ones, so far fewer reads
  need the SSD than before.
- **The GPU's speed is fitted, not assumed** (62 GB/s instead of 100). Two fixed costs per layer turned out to be zero and
  were removed.
- **CPU and GPU work overlap by 75%**, not completely.

The speeds are now fitted on 16 runs of two models, Inkling 2 Mini and Qwen4-35B.

## What is still weak

- **Speeds learned from one model do not fully carry over to another.** Fitted on Inkling alone, as in the first test, the
  corrected formula would have been 21% too fast on average for the six configurations of that test, worse than the 8% of
  the first formula, whose errors partly cancelled out. It would still have chosen a configuration within 3% of the best.
  So for a model that was never measured here, trust the choice more than the speed.
- Very small caches are still predicted too fast: +17% for the 164 MiB cache of the first test, even after the fit.
- The five best configurations are predicted within 2% of each other, which is less than the formula's own error.
