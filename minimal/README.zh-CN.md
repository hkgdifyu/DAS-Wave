# 单文件版

这个示例只用 Recurrent TinyLlama，全部逻辑在 [demo.py](demo.py) 中。请从仓库根目录运行，复用[主指南](../README.zh-CN.md)的环境和模型。模型目录里的 Python 代码会执行，请先确认来源可信。

```bash
export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
python minimal/demo.py --checkpoint "$MODEL" --mode vanilla
python minimal/demo.py --checkpoint "$MODEL" --mode both
```

先看普通贪心生成，再看 `decode` 的起草循环和验证循环。`make_cache` 只在起草时替换已验证前缀的读取深度。注意第 i 个输入的输出预测下一位置，草稿的最后一个预测没有作为当前块的输入。完整验证遇到第一个不同的 token 时会提交正确值并回滚多余缓存。

用 `--prompt "What is 8 times 7?"` 更换问题。`both` 模式会比较两种解码方式的 token ID，若有差异则报错退出。
