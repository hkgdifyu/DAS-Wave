# Third-party materials

The [MIT License](LICENSE) covers original DAS-Wave code and documentation.

The optional [SGLang](https://github.com/sgl-project/sglang) backend depends on
the recurrent model runtime from [LoopSpec](https://github.com/kaist-flexml-lab/loopspec).
The [setup guide](docs/sglang.md) explains how to obtain LoopSpec separately
and apply the [DAS-Wave additions](sglang_backend/changes.patch) to a local
copy. The upstream runtime is excluded from this distribution. The DAS-Wave
license grants no rights to third-party code.

Model code, weights, datasets, example prompts and dependencies remain subject
to their respective terms. Model weights and full evaluation splits are
downloaded separately.

The [model table](docs/protocol.md#gsm8k-speedups) links to the original
checkpoints and model code. The benchmark uses
[GSM8K](https://huggingface.co/datasets/openai/gsm8k),
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) and
[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp).

The eight [arithmetic examples](benchmarks/config/gsm8k.json) follow
[Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903).
The four [math examples](benchmarks/config/math500.json) follow
[Lewkowycz et al., Solving Quantitative Reasoning Problems with Language Models](https://arxiv.org/abs/2206.14858).
