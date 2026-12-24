# How TierServe predicts and measures

## The question

An MoE model has a few layers that are always used, and many *experts* of which only some are used for each token. Qwen4-35B-A3B has
40 layers with 256 experts each and uses 8 per layer. In 2.75 bits its experts take 10.1 GB, but one token reads only 315 MB of
them. A 4 GB card can hold a part of them. The planner decides which part, and what it will cost.

## The formula

All sizes come from the header of the GGUF file, which is read without downloading the model. The time for one token is

```
time = slower side + (1 - overlap) * faster side + GPU alone + SSD

CPU side   = bytes of experts computed by the CPU / CPU speed
GPU side   = bytes of cached experts / GPU speed + bytes copied from RAM / PCIe speed
GPU alone  = bytes of the other layers and of whole layers placed on the GPU / GPU speed
SSD        = bytes read from the SSD / SSD speed
```

The CPU and the GPU work at the same time, but not perfectly: on this PC, 75% of the faster side's work is hidden behind the slower
side.

Two more things have to be known:

- **How often a needed expert is in the GPU cache.** Use is very uneven, so a small cache helps a lot. The curve goes through
  measured points, and also through published ones for Qwen4.
- **Whether everything fits in RAM.** If not, every cache miss counts as a read from the SSD. That is a rule, not a fitted number,
  and it was 2% to 11% too slow in the three runs that tested it.

The planner tries every split between whole layers on the GPU and a cache for the rest, with the CPU doing 0%, 50% or 95% of the
misses, and keeps the fastest one that fits.

## The speeds

`tierserve calibrate` finds the CPU, GPU and PCIe speeds and the overlap that explain a set of measured runs best. The SSD is measured
directly. On this PC: CPU 9.4 GB/s, GPU 62 GB/s, PCIe 11.9 GB/s, SSD 1.2 GB/s.

These are effective speeds. They include small fixed costs, so they are lower than what the parts can do alone.

Some runs are held back and not used for the fit. The error is 6% on average for the 16 runs of the fit and 7% for the 5 runs held
back; the largest are 17% and 14%.

## The blind tests

A formula can always be made to match what is already known. So the predictions were written to
[results/predictions](../results/predictions), committed, and only then measured.

1. **A new model.** Calibrated on Inkling 2 Mini only, before Qwen4-35B was downloaded: +19.7%, with a limit of 20%.
2. **New settings.** The formula was corrected with those results, then used for six setups that had never been tried: -3.6% for the main
   one, with a limit of 10%, and 5.6% on average.

The second test does not show that a new model would be predicted as well. With data from Inkling only, the corrected formula would
have been about 21% too fast for Qwen4.

## How runs are measured

- Both engines get the same file, prompts, context and answer length, always with the most likely token (temperature 0).
- Before timing, the model must answer `17 * 23` correctly. One more answer warms it up and is not counted.
- Prompts are chat, code and maths texts. Each repetition gets a different one, so that a prompt cache cannot help.
- Tables show the median, with the lowest and highest answer.
- Each result file holds the exact command, engine version, driver, hardware, SHA-256 of the model, free RAM, GPU temperature and clock.
- Runs that fail are recorded too.
- A hot GPU gets a pause before the next run.

A separate check asks 100 short maths and code questions with known answers. It finds broken output. It does not measure how clever
the model is.

## Measure your own PC

1. Set `TIERSERVE_DATA` to a folder with enough space. Put the llama.cpp release in `engines/llama-...` and the model in `models/...` below it.
2. Copy [benchmarks/inkling-calibration.toml](../benchmarks/inkling-calibration.toml), change the path to your model and the cache sizes to
   what fits on your card, and close other programs.
3. Run:

```
uv run tierserve bench my-suite.toml --results results/my-pc
uv run tierserve calibrate MODEL.gguf --results results/my-pc --out my-pc.json
uv run tierserve plan MODEL.gguf --calibration my-pc.json
```

`bench` can be stopped at any time and continues where it was.
