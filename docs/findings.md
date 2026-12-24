# Findings

Everything here was measured on one laptop: GTX 1650 with 4 GB, 17 GB of RAM, i7-10750H, NVMe SSD, Windows 11. The models are
Qwen4-35B-A3B and Inkling 2 Mini, both in 2.75 bits (GSQ-RCO IQ2_S). Speeds are medians, in tokens per second.

## 1. Cache the most used experts instead of placing whole layers

| Qwen4-35B, about the same GPU memory | Tokens/s |
|---|---|
| 6 layers of experts on the GPU | 15.8 |
| 1284 MiB cache for the most used experts | 23.5 |
| the same, and the CPU computes half of the misses | 24.4 |

The use of experts is very uneven. In Inkling, the most used 10% get 50% to 55% of the reads, depending on the text. A cache of about 13%
of Qwen4's experts already answers 69% of the reads.

Letting the CPU compute half of the misses, instead of copying them all to the GPU, adds another 3% to 13%.

## 2. RAM is a cliff

| Qwen4-35B, llama.cpp, 11.2 GB needed | Tokens/s | SSD reads per token |
|---|---|---|
| 11.5 GB free | 23.4 | 1 MB |
| 10.7 GB free | 8.4 | 74 MB |
| 9.7 GB free | 7.6 | 81 MB |

Being 0.5 GB short costs almost two thirds of the speed. An earlier page said that the most used experts would stay in RAM, so that little
had to be read again. That was wrong: none of the runs behind it had been short of RAM. A run started right after Windows showed it by
accident, and a controlled test confirmed it.

With 10.7 GB free, moving more layers to the GPU brings back 19.0 tokens/s. So the best settings depend on the free RAM.

## 3. Strata copes better with too little RAM

With enough RAM, llama.cpp is about 5% faster (24.5 against 23.2). With 10.7 GB free, Strata still gives 20.2, because it knows which experts
are used most and keeps those in RAM. Its default settings do not suit this PC, though: 2.2 tokens/s.
[The full comparison](../results/engine-comparison.md).

## 4. In a looped model, the loop goes on the GPU first

Inkling runs 12 of its 24 layers three times for each token. An expert there is worth three times as much.

| Inkling, 2.0 GiB of experts on the GPU | Tokens/s |
|---|---|
| the last layers, as `--n-cpu-moe` leaves them | 8.5 |
| the looped layers | 12.7 |

## 5. What did not help

| Change | Without | With |
|---|---|---|
| Speculative decoding, Qwen4-35B (its own draft layer) | 14.9 | 14.8 |
| Speculative decoding, Inkling (DSpark draft model) | 16.4 | 14.2 |
| 8-bit KV cache instead of 16-bit, Qwen4-35B with a 4K prompt | 16.4 | 15.6 |
| RAM locked for the GPU, Inkling | 16.4 | 16.5 |

- **Drafting:** the likely reason is that several drafted tokens are checked at once and need different experts, so more has to be moved. On
  Inkling, the hits in the GPU cache fell from 71% to 55%.
- **The KV cache** is small at this context length: 200 MiB in 16 bits against 106 MiB in 8 bits, for 8K tokens. 4 bits gave
  16.5, so the small differences in speed show no pattern. It would matter more with a long context.

## 6. Know the limits before you use it

- A prompt of 4000 tokens takes about 40 seconds to read.
- Two users at the same time get 9.1 tokens/s each, against 15.8 for one user with the same settings.
- With a 1284 MiB cache, the 2.75-bit model answered 99 of 100 short maths and code questions correctly. This shows that the output is not broken. It
  does not compare the model with its original version.
