# Prediction: Qwen4-35B-A3B GSQ-RCO IQ2_S on a GTX 1650 laptop

Written on 2026-12-23, before the model was downloaded or run on this PC. Only its 11 MB header was read.
The exact figures for every configuration are in [qwen4-35b-iq2_s.json](qwen4-35b-iq2_s.json).

**Prediction: 23.6 tokens/s** when generating, for one conversation, without drafting, with 6 layers of
experts on the GPU, a 164 MiB GPU cache and the CPU computing half of the cache misses.
Without a cache (6 layers of experts on the GPU): 17.2 tokens/s.

**Rule set in advance:** the prediction is right if the median measured speed of the same configuration is within 20%,
so between 19.7 and 29.5 tokens/s. The result will be published either way.

## What it is based on

- Speeds of this PC learned from Inkling 2 Mini, a different model: CPU 9.2 GB/s, RAM to GPU 9.1 GB/s.
- On Inkling, the first version of the formula predicted five held-back runs within 14%, without having seen them.
  The formula was then changed so that the CPU and GPU can work at the same time. Its errors on those five runs
  are now at most 12%, but that is no longer a blind test. This prediction is the blind test.
- Expert-cache hit rates for this model come from a published Strata benchmark on another GPU, not from llama.cpp.
- 11.8 GB of free RAM, as measured with every other program closed.

## What could make it wrong

- The CPU may handle this model's number formats at a different speed than Inkling's.
- RAM is almost full. If Windows starts moving memory to the SSD, the speed will be far lower.
- Reads from the n-gram table on the SSD are not modelled.
- The GPU's own speed is assumed (100 GB/s). From 80 to 170 GB/s the prediction stays between 23.3 and 23.6; at 60 it is 21.2.
- For Inkling, the formula was 14% too fast in the one run where the CPU computed half of the misses.
