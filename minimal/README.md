# DAS-Wave mini

One Python file for **Recurrent-TinyLlama-3T-r32**. Run the ordinary greedy baseline, then see how parallel proposals are verified. This example uses the checkpoint's dictionary cache so you can inspect each lookup. Use the full implementation for performance experiments.

## Quick start

Run from the repository root with the environment and checkpoint from the [quick start](../README.md). The model loads custom Python code. Review the checkpoint before running it.

```bash
export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
python minimal/demo.py --checkpoint "$MODEL" --mode vanilla
python minimal/demo.py --checkpoint "$MODEL" --mode both
```

Use `--prompt "What is 8 times 7?"` to change the question. The `both` mode compares generated token IDs and exits with an error if they differ.

## Read the algorithm

1. **Prefill** runs all 32 recurrent steps. Its next token becomes the anchor.
2. **Draft** runs four rounds of two steps. The window grows from two to four inputs. Only draft queries read the final recurrent depth of the verified prefix, at the corresponding layer. Each round discards temporary KV and carries latent states at their input positions.
3. **Verify** runs all 32 steps with the ordinary cache. The first mismatch emits the verifier token and drops the unused suffix. The last emitted token becomes the next anchor.

This demo assumes this checkpoint returns the raw latent state. Huginn has a different normalization convention. Batch size is one. A short smoke test cannot establish a speedup or exactness across all prompts.

[Paper](https://arxiv.org/abs/2609.34538) · [中文说明](README.zh-CN.md)
