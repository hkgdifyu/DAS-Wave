# Models and optional benchmarks

The [quick start](../README.md) uses a single prompt and needs no dataset. The optional benchmarks measure generation speed without grading answers or executing model output.

Download the test split for the task you want to run. The repository includes few-shot examples and [fixed row indices](../benchmarks/config/indices.json). Each paper preset selects 40 items from the original test split. Keep the original row order.

| Task flag | Input data and fields | Prompt | Cap |
|---|---|---|---:|
| gsm8k | [GSM8K main test](https://huggingface.co/datasets/openai/gsm8k/tree/main/main), question | 8 worked examples | 512 |
| math500 | MATH-500 test, problem | 4 worked examples | 1024 |
| humaneval | HumanEval test, prompt | Completion | 512 |
| mbpp | MBPP sanitized test, prompt and test_list | Docstring with tests | 512 |

Both backends support all four models listed below. PyTorch supports all four tasks. The [SGLang runner](sglang.md) supports GSM8K only.

## GSM8K speedups

The PyTorch column reports the main table in the [paper](https://arxiv.org/abs/2609.34538). The SGLang column comes from the supplementary SGLang table. Each speedup uses full-depth AR on the same backend. Local measurements vary with hardware and workload.

| Model argument | Checkpoint | PyTorch | SGLang |
|---|---|---:|---:|
| raven-tinyllama | [TinyLlama](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-32) | 6.34× | 2.97× |
| raven-llama | [Llama 3.2](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-32) | 5.36× | 2.96× |
| raven-olmo | [OLMo 2](https://huggingface.co/smcleish/Recurrent-OLMo-2-0425-train-recurrence-32) | 5.54× | 3.84× |
| huginn | [Huginn](https://huggingface.co/tomg-group-umd/huginn-0125) | 4.12× | 3.50× |

Set both `--model` and `--checkpoint` when switching models. Each link above points to the checkpoint to download with `hf download`. Use a separate directory per checkpoint.

## GSM8K data

Run from the repository root. The following command downloads the GSM8K main test split separately. Both backends can reuse it.

```bash
export GSM="$PWD/data/gsm8k/main/test-00000-of-00001.parquet"
hf download openai/gsm8k main/test-00000-of-00001.parquet --repo-type dataset --local-dir data/gsm8k
```

## PyTorch

Use the environment and checkpoint from the [quick start](../README.md). To try the first two selected questions, run the following commands in the same shell.

```bash
export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
python -m benchmarks.run --model raven-tinyllama --checkpoint "$MODEL" \
  --data "$GSM" --limit 2 --output quick.jsonl
python -m benchmarks.report --partial quick.jsonl
```

For the paper's 40-question sample, use a separate output file.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.run --model raven-tinyllama \
  --checkpoint "$MODEL" --data "$GSM" --output torch.jsonl
python -m benchmarks.report torch.jsonl
```

Use a new output path for each run. The benchmark uses a depth-32 model and the paper schedule. The quick start uses a smaller window.

## Other tasks

Keep `MODEL` set to the TinyLlama directory in the same shell. Each example measures generation speed on two prompts.

### [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/main)

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset --local-dir data/math500
python -m benchmarks.run --model raven-tinyllama --checkpoint "$MODEL" --task math500 \
  --data data/math500/test.jsonl --limit 2 --output math500.jsonl
python -m benchmarks.report --partial math500.jsonl
```

### [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/tree/main/openai_humaneval)

```bash
hf download openai/openai_humaneval openai_humaneval/test-00000-of-00001.parquet --repo-type dataset --local-dir data/humaneval
python -m benchmarks.run --model raven-tinyllama --checkpoint "$MODEL" --task humaneval \
  --data data/humaneval/openai_humaneval/test-00000-of-00001.parquet --limit 2 --output humaneval.jsonl
python -m benchmarks.report --partial humaneval.jsonl
```

### [MBPP Sanitized](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/main/sanitized)

```bash
hf download google-research-datasets/mbpp sanitized/test-00000-of-00001.parquet --repo-type dataset --local-dir data/mbpp
python -m benchmarks.run --model raven-tinyllama --checkpoint "$MODEL" --task mbpp \
  --data data/mbpp/sanitized/test-00000-of-00001.parquet --limit 2 --output mbpp.jsonl
python -m benchmarks.report --partial mbpp.jsonl
```

## Paper settings

All models use width 32, 24 refinement rounds, initial active width 2, growth 1 and mature K/V. The active width includes the anchor and reaches 25 in the final round. The initial guess remains in the unrefined tail, which goes through the verifier with the rest of the block. Huginn runs two recurrent steps per round. The Raven checkpoints use one. Stop strings and caps are in `benchmarks/config/paper.json`.

In PyTorch, full-depth greedy AR and Wave use the same contiguous cache and both maintain the latest per-layer K/V buffer. Only Wave reads that buffer for drafting. SGLang uses native AR as its baseline. PyTorch timings use CUDA events covering cache construction, prefill, greedy generation, stopping checks and final-block work. For every sample the speedup is (Wave emitted tokens / Wave seconds) divided by (AR emitted tokens / AR seconds). Average paired ratios within question, then over questions. An average of 40 such ratios can differ from the ratio of two mean token rates. The report rejects repeated IDs, missing pairs or ratios inconsistent with the measured lengths and times.

Independent GPUs can process disjoint samples with `--shards N --shard i` for i from zero through N−1. Supply all output files together to `python -m benchmarks.report`. The sharded result describes per-request measurements, not multi-GPU serving throughput.

## Interpreting results

Compare AR and Wave within the same backend. GPU load, model files, attention kernels, warmup and floating-point ties can change throughput or generated text. The benchmark deliberately measures natural stopping. Use the optional demo `--check` for spot checks. An observed speedup does not establish bitwise-identical outputs.
