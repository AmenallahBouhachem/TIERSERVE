# Strata against llama.cpp: Qwen4-35B on a 4 GB laptop GPU

Measured on 2026-12-24 with the same model file, prompts, PC and graphics driver.

- **When the model fits in RAM, llama.cpp is about 5% faster**: 24.5 tokens/s against 23.2, both tuned.
- **When RAM is short, Strata slows down much less with unchanged settings**: 20.2 tokens/s against 8.4.
- **Choosing other llama.cpp settings closes most of that gap**: 19.0 tokens/s with the same free RAM.
- **The answers are equally good**: each engine gets 99 of 100 questions right, and both miss the same one.
- **Strata's default settings do not suit this PC**: 2.2 tokens/s, about ten times slower than after tuning.

**Setup:** Qwen4-35B-A3B GSQ-RCO IQ2_S (2.75 bits), GTX 1650 with 4 GB, 17 GB of RAM, i7-10750H, NVMe SSD, Windows 11,
driver 621.47. llama.cpp b13648; Strata 0.2.41 with engine 0.1.93. Context of 4096 tokens, 8-bit KV cache, prompts of about
270 tokens, answers of 96 tokens, one user, no drafting unless stated.

## Enough RAM

| Setup | Tokens/s, median (range) | First token | Experts found on the GPU |
|---|---|---|---|
| llama.cpp, 1426 MiB cache | **24.5** (23.5-25.5) | 3.2 s | 65% |
| llama.cpp, 2 GPU layers, 1074 MiB cache | 24.3 (20.5-24.8) | 3.3 s | 62% |
| Strata, tuned | 23.2 (20.6-24.6) | 3.8 s | 45% |
| Strata, tuned, drafting from repeated text | 21.6 (19.5-23.3) | 4.1 s | 46% |

The first three rows are 15 answers each, the last one 6.

- Strata had room for only 666 experts (0.6 GiB) on this card, against a 1.4 GiB cache in llama.cpp. That is the likely reason
  for the difference, and a larger card could give another result.
- Drafting from repeated text did not help on these short prompts, although 43 of 79 drafted tokens were accepted.

## Too little RAM

llama.cpp needs 11.2 GB of free RAM for the setup in the first row. Here less was free when the engine started. Six answers each.

| Setup | 10.7 GB free | 9.7 GB free |
|---|---|---|
| llama.cpp, 2 GPU layers, 1074 MiB cache | 8.4 tokens/s, 74 MB from the SSD per token | 7.6 tokens/s, 81 MB |
| llama.cpp, 6 GPU layers, 306 MiB cache | 19.0 tokens/s, 3 MB | not tested |
| Strata, tuned | **20.2** tokens/s, 7 MB | **12.1** tokens/s, 25 MB |

- Strata ranks the experts by how often they are used, keeps the most used ones in RAM and reads only the others from the SSD.
  llama.cpp leaves that choice to Windows, and then reads from the SSD all the time.
- With 10.7 GB free, 6 GPU layers bring llama.cpp close to Strata. The TierServe planner now makes that kind of choice when it
  knows how much RAM is free. With 9.7 GB free it finds no llama.cpp setup that avoids the SSD.

## Without tuning

| Setup | Tokens/s |
|---|---|
| llama.cpp chooses (`--moe-cache-fit`) | 16.2 |
| Strata, its default settings | 2.2 |

Two defaults explain Strata's result:

1. **Prompt buffers for 4096 tokens** leave room for only 127 experts on the GPU, against 666 with buffers for 512.
2. **8 GB of RAM is always kept free on Windows**, so only 1.3 GiB of experts were copied to RAM. The others were read straight
   from the SSD, bypassing the Windows file cache: 328 MB per token.

The second one has a surprising effect: **more free RAM can make it slower.** In shorter tries with less RAM free, almost no expert
was copied, Strata read through the Windows file cache instead, and it reached 8 to 9 tokens/s. A direct check changed only that
behaviour, with 0.9 GiB of experts in RAM both times:

| Reading the other experts | Tokens/s |
|---|---|
| through the Windows file cache (`STRATA_UNBUFFERED_LOAD=0`) | 9.6 (2 answers) |
| straight from the SSD (`STRATA_UNBUFFERED_LOAD=1`) | 3.5 (1 answer) |

These shorter tries were made by hand and are not in the result files. Strata also has its own tuning step
(`strata launch --tune quick`, about 20 minutes), which was not tried, so 2.2 is the speed without it.

## Limits

- One PC, one GPU and one version of each engine. Each setup was started once, always in the same order.
- The code editor stayed open during the comparison, for both engines.
- The llama.cpp runs with too little RAM, and its automatic choice, come from another session on the same day.
- Long prompts, several users and drafting with the model's own draft layer were not tested with Strata.
- The quality test has 100 short maths and code questions. It finds broken output, not small differences.

## Redo it

```
tierserve bench benchmarks/qwen4-strata.toml --results results/engines
tierserve bench benchmarks/qwen4-strata-llama.toml --results results/engines
tierserve quality benchmarks/qwen4-strata.toml "Strata, tuned" --out results/quality-strata.json
tierserve report --results results/engines
```

The results are in `results/engines`, `results/driver-621.47` (llama.cpp with too little RAM, and its automatic choice),
`results/quality.json` and `results/quality-strata.json`.
