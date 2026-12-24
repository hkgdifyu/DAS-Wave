# Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers

[论文](https://arxiv.org/abs/2609.34538) · [English](README.md) · [MIT 许可证](LICENSE)

本仓库提供论文中 **DAS-Wave** 的实现，用于加速循环 Transformer 的贪心解码。模型先用较少的循环步数并行起草多个 token，再用完整深度一次验证。

## 快速开始

在 Linux 下使用 Python 3.12 和支持 BF16 的 NVIDIA 显卡。从仓库根目录运行以下命令。加载 [TinyLlama 权重](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-32) 会执行模型目录中的 Python 代码，请先确认来源可信。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[bench]'

export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
hf download smcleish/Recurrent-TinyLlama-3T-train-recurrence-32 --local-dir "$MODEL"
python -m das_wave --checkpoint "$MODEL" --modes vanilla wave --max-new-tokens 32
```

示例无需数据集。程序先分别预热一次，再显示普通自回归解码（AR）和 DAS-Wave 的生成速度。`Speedup` 是两者的吞吐量之比（DAS-Wave ÷ AR），大于 1 表示加速。

可加 `--prompt "What is 8 times 7?"` 更换问题。

[单文件示例](minimal/README.zh-CN.md) · [其他模型与可选测速](docs/protocol.md) · [引用](CITATION.cff) · [第三方声明](NOTICE.md)

感谢 [LoopSpec](https://github.com/kaist-flexml-lab/loopspec) 提供[可选 SGLang 后端](docs/sglang.md)使用的循环模型运行时。
