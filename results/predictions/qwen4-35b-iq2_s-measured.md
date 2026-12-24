# Outcome: Qwen4-35B-A3B GSQ-RCO IQ2_S on a GTX 1650 laptop

Measured on 2026-12-24. The [prediction](qwen4-35b-iq2_s.md) was written and committed the day before, before the
model was downloaded. It has not been changed since.

**Predicted 23.6 tokens/s, measured 19.7. The error is +19.7%, just inside the 20% limit set in advance.**

![Predicted and measured speed of six configurations](qwen4-35b-iq2_s-measured.svg)

| Configuration | Predicted tok/s | Measured tok/s | Error |
|---|---|---|---|
| **6 GPU layers, 164 MiB cache, CPU does half the misses** (main prediction) | 23.6 | 19.7 | +19.7% |
| 6 GPU layers | 17.2 | 15.8 | +9.2% |
| 6 GPU layers, 164 MiB cache | 17.5 | 17.4 | +0.7% |
| 1 GPU layer, 1098 MiB cache, CPU does half the misses | 22.9 | 23.7 | -3.2% |
| 1284 MiB cache | 21.2 | 23.5 | -9.9% |
| 1284 MiB cache, CPU does half the misses | 22.5 | 24.4 | -7.9% |

The average error over the six is 8.4%, ignoring the sign. Each measured figure is a median: 15 answers for the main
prediction, 6 for the others.

## The pass is a narrow one

- The 15 answers ran at 18.9 to 20.4 tokens/s. Resampling them puts the median between 19.6 and 20.0, so the
  error is between about +18% and +20.5%. A second run could land on the other side of the limit.
- Two mistakes partly cancelled out. The cache was expected to hold 10% of the experts needed and held 29%. With the
  true figure, the formula would have said 25.6 tokens/s, an error of about +30%.

## The recommendation was not the best one

The planner chose the configuration that it expected to be the fastest. It was the fourth fastest of the six:
19.7 tokens/s, against 24.4 for the best, which is 19% slower. It was still 23% faster than the settings llama.cpp
chooses by itself (`--moe-cache-fit`, 16.0 tokens/s).

The likely reason is that the formula feared the SSD too much. For the configuration that turned out best, it expected
15 MB to be read from the SSD for every token; the whole PC read 2 MB. Without that penalty, the formula would have ranked
it first, but at 31 tokens/s, which is far too fast. So the small errors of the cache configurations are partly luck too:
the SSD cost was too high and other costs were too low.

## The answers are not broken

With the fastest configuration, the model answered 99 of 100 short maths and code questions correctly
([quality.json](../quality.json)). The one mistake is a wrong sum. This only shows that the 2.75-bit file and the expert cache
do not damage the output. It is not a measure of how clever the model is.

## To correct in the formula

1. SSD reads: experts that are used often stay in RAM, so far fewer are read again than the formula assumes.
2. CPU and GPU sharing the work: it assumes that they overlap perfectly, and the main prediction depends on this the most.
3. GPU speed: it was assumed, because one model is not enough to measure it. With two models it can be estimated.

**Correction, 2026-12-24:** item 1 is wrong. The prediction assumed 11.8 GB of free RAM, but 12.7 GB was free, so every expert
fitted in RAM in all of these runs and there was almost nothing to read again. A later run that really was short of RAM read
72 MB per token from the SSD and fell to 8 tokens/s. See the [second outcome](qwen4-35b-iq2_s-second-measured.md).

Items 2 and 3 are explanations still to be tested. A corrected formula will have seen these results, so its errors on them
will not count as predictions.

The correction and its own test are in the [second prediction](qwen4-35b-iq2_s-second.md).

To redo the table and the chart: `tierserve check results/predictions/qwen4-35b-iq2_s.json --plot results/predictions/qwen4-35b-iq2_s-measured.svg`
