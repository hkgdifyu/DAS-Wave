# Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers

[Paper](https://arxiv.org/abs/2609.34538) · [中文](README.zh-CN.md) · [MIT License](LICENSE)

This repository implements **DAS-Wave** for faster greedy decoding in looped Transformers. One model drafts multiple tokens at shallow depth and verifies them at full depth.

## Quick start

Run from the repository root on Linux with Python 3.12 and a BF16-capable NVIDIA GPU. The [TinyLlama checkpoint](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-32) runs custom Python code. Review it before loading.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[bench]'

export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
hf download smcleish/Recurrent-TinyLlama-3T-train-recurrence-32 --local-dir "$MODEL"
python -m das_wave --checkpoint "$MODEL" --modes vanilla wave --max-new-tokens 32
```

No dataset is required. After one warm-up per method, the demo prints the generation rates for autoregressive decoding (AR) and DAS-Wave. `Speedup` is DAS-Wave tokens/s divided by AR tokens/s. Values above 1 indicate a speedup.

Use `--prompt "What is 8 times 7?"` to try your own question.

[Single-file demo](minimal/README.md) · [Models and optional benchmarks](docs/protocol.md) · [Citation](CITATION.cff) · [Notices](NOTICE.md)

We thank [LoopSpec](https://github.com/kaist-flexml-lab/loopspec) for the recurrent model runtime used by the [optional SGLang backend](docs/sglang.md).
