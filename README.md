# TierServe

**Run a 35B model on a 4 GB laptop GPU, and know how fast it will be before you download it.**

Mixture-of-experts (MoE) models use only a small part of their weights for each token. The rest can wait in RAM or on the SSD, so
a model far larger than the graphics card can still run at a useful speed. How well depends on what goes where. TierServe reads
a model's header over the network, chooses the settings for your PC, predicts the speed, and then serves the model behind an
OpenAI-compatible address.

It does not replace an engine: [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[Strata](https://github.com/Niko1221/Strata) do the computing.

![TierServe plans, serves and answers](docs/demo.svg)

## Results

Qwen4-35B-A3B in 2.75 bits (GSQ-RCO IQ2_S) on a laptop: GTX 1650 with 4 GB, 17 GB of RAM, NVMe SSD.

| Setup | Tokens/s | First token | GPU cache hits |
|---|---|---|---|
| **llama.cpp, settings chosen by TierServe** | **25.0** (24.2 predicted) | 3.1 s | 62% |
| Strata, tuned by hand | 23.2 | 3.8 s | 45% |
| llama.cpp, its own automatic choice | 16.0 | 3.8 s | 24% |
| llama.cpp, no experts on the GPU | 13.9 | 4.4 s | |

With TierServe's settings, the weights are spread over all three levels:

| Level | What it holds | Size |
|---|---|---|
| GPU memory | layers that are always used, KV cache, 2 layers of experts and a cache of the most used other experts | 3.8 GiB |
| RAM | the other experts and the token embedding | 12.0 GB |
| SSD | the model's n-gram table, a few rows per token | 21.8 GB |

Each speed is the median of at least 6 answers of 96 tokens, after a prompt of about 270 tokens. The raw results are in [results/](results).

### Are the predictions any good?

Both predictions were committed to git before the measurement.

| Test | Predicted | Measured | Error |
|---|---|---|---|
| [First](results/predictions/qwen4-35b-iq2_s-measured.md): the model had never been downloaded, only another model was measured | 23.6 | 19.7 | +19.7% |
| [Second](results/predictions/qwen4-35b-iq2_s-second-measured.md): corrected formula, settings that had never been tried | 24.2 | 25.0 | -3.6% |

The first test was a narrow pass (the limit was 20%), and its recommendation was only the fourth best of six. For a model that was
never measured, expect an error of about 20%.

![Predicted and measured speed of six configurations](results/predictions/qwen4-35b-iq2_s-second-measured.svg)

### What we learned

- **Cache experts, do not place layers.** With about the same GPU memory, a cache of the most used experts gives 24.4 tokens/s and
  fixed layers give 15.8.
- **RAM is a cliff.** Half a gigabyte too little cuts llama.cpp from 23 to 8 tokens/s. Strata only falls to 20.
- **The best settings depend on the free RAM**, so the planner measures it.
- **8-bit KV cache and speculative decoding did not make it faster** on this PC.

More in [docs/findings.md](docs/findings.md), the comparison with Strata in [results/engine-comparison.md](results/engine-comparison.md),
and the formula in [docs/method.md](docs/method.md).

## Try it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Planning needs no GPU, no engine and no model: it reads
about 12 MB per file.

```
git clone https://github.com/AmenallahBouhachem/TIERSERVE.git
cd TIERSERVE
uv run tierserve plan hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
```

It prints the expected speed, the memory needed on each level, the reason for the choice, and a `llama-server` command. Add
`--vram 11 --ram 24` to plan for another PC, or several files to compare builds.

**The speeds were measured on a GTX 1650.** On another card the settings are a reasonable start, but the speed is a rough guess.
[Measure your own PC](docs/method.md#measure-your-own-pc) to correct that.

### Serve a model

Unpack a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) (b13648 was used here; on Windows, add its CUDA runtime
files to the same folder) and download the model. Then:

```
uv run tierserve serve MODEL.gguf --ngram TABLE.gguf --engine LLAMA_FOLDER
uv run --with openai examples/ask.py "Why is the sky blue?"
```

`--ngram` is only for models that have such a table, like Qwen4. The server listens on `http://127.0.0.1:8080/v1`, and any OpenAI
client can use it.

- **Queue:** `--users` requests are answered at the same time and `--queue` more may wait. Others get a clear "busy" error (429) at once.
- **Clients that leave** free the engine immediately, even in the middle of an answer.
- **Crashes:** the engine is started again, and waiting requests continue. An answer that was cut off ends with an error.
- **RAM:** it refuses to start a model that would push the PC into swapping, and says how much to free.
- **`/metrics`** gives Prometheus the queue length, time to first token, tokens per second and restarts. `/health` tells if the engine is ready.

There is no password, so it only listens on this PC unless you change `--host`.

To serve exactly what was measured, with either engine, name a run of a benchmark suite:
`tierserve serve benchmarks/qwen4-strata.toml --run "Strata, tuned"`.

## Limits

- Everything was measured on one PC with one GPU.
- The planner writes settings for llama.cpp. Strata can be measured and served, but its settings are chosen by hand.
- Only GGUF models whose experts are stored per layer were tested: Qwen4-35B-A3B and Inkling 2 Mini.
- An engine that hangs without crashing is not noticed.

## Development

```
uv run pytest -m "not network"
```

The tests use a fake engine with set speeds and failures, so they need no GPU and no model. Without `-m "not network"`, they also
read real model headers from Hugging Face.

Licence: [Apache-2.0](LICENSE).
