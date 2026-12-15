# W08 · Context & Serving Bench：长度、位置、时延

对单层因果注意力做缓存开关对照。预热后同步计时，用相同输入检查每个追加位置的数值一致性。

## 本次进度

[单张 H100 三种子实测](../reports/h100_baseline.md) · [逐组数据](reports/h100.csv)

本机已验证单层注意力两条路径的逐位置数值一致性。正式模型的 TTFT 和吞吐尚未测量。

脚本只测预生成 Q/K/V 的注意力核。缓存路径仅计算新 query，完整路径重算所有 query。每组先预热 5 次。时延不含模型投影、采样、分词或网络。模型级对照的并发数固定为 1。

## Qwen3-1.7B 模型级实验

另有 [serve_qwen.py](../serve_qwen.py) 入口。对比 HF eager 和 SDPA，每个长度、每种后端分别做 5 次预热和 30 对测量，逐对轮换缓存开关顺序。每个长度各放置 10 次头部、中部、尾部事实。批量 1，固定贪心解码 64 个位置，遇到首个 EOS 后的文本不参与判分。TTFT 从已分词的 GPU 输入开始，首个 token 出现后统计剩余的 63 次解码。延迟不含网络与分词。单独记录 P50、P95、峰值显存和逐位置命中率。

```bash
python serve_qwen.py --weights /path/to/Qwen3-1.7B --backend sdpa --length 256 --smoke
```

去掉 `--smoke` 后执行完整对照。

## 动手练习

编辑 [src/core.py](src/core.py)。从毫秒数组返回最近秩百分位数，第 ceil(p*n) 小。0 < p <= 1，输入为空或 p 越界抛 ValueError。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w08_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 08_context_serving_bench/tests/test_w08_core.py -v
python atlas.py 8 --reference --profile smoke
python atlas.py 8 --profile smoke
# 只暴露一张空闲 H100。备用卡需显式指定 --profile 4090
python atlas.py 8 --reference --profile h100
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 在 0.6B/1.7B 本地模型上测试 256/512/1024/2048 tokens 的 TTFT（首 token 时间）和 decode tok/s。
- [ ] 把唯一事实放开头/中间/结尾，测查找准确率；同时采集峰值显存和 KV Cache 变化。
- [ ] 比较合理的量化选项或 KV Cache on/off（仅当后端支持）并注明实现差异。

交付物为可复现 Benchmark + Latency/VRAM + 位置准确率图。明确 Warmup、Backend、量化格式、并发数为 1 与测量环境，公平对照。

## 精读

- Lost in the Middle: How Language Models Use Long Contexts
- AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
