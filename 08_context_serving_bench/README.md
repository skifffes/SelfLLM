# W08 · Context & Serving Bench：长度、位置、时延

对单层因果注意力做缓存开关对照。预热后同步计时，用相同输入检查每个追加位置的数值一致性。

## 第二阶段实测

4,096 token 输入下，批量从 1 增到 16，整批解码吞吐从 63.64 增至 362.45 token/s，首 token 等待时间从 54.46 升至 741.49 ms。

单张 H100 上运行 Qwen3-1.7B，BF16、SDPA、开启 KV 缓存。5 个长度 × 4 档静态批量，每组预热 5 次、实测 30 次，固定生成 64 个 token。报告中位数，吞吐只计算首 token 后的 63 步，P95 为整批总时延。另附 120 个请求的调度模拟，采用假设耗时，不能视为 vLLM 实测。

[batches.csv](../reports/stage02/batches.csv) · [queue_simulated.csv](../reports/stage02/queue_simulated.csv) · [交互报告](../reports/stage02/index.html#w8) · [全部结果](../reports/stage02/README.md)

## 本次进度

[单张 H100 三种子实测](../reports/h100_baseline.md) · [逐组数据](reports/h100.csv)

本机已验证单层注意力两条路径的逐位置数值一致性。下方另列完整模型的实测数据。

脚本只测预生成 Q/K/V 的注意力核。缓存路径仅计算新 query，完整路径重算所有 query。每组先预热 5 次。时延不含模型投影、采样、分词或网络。模型级对照的并发数固定为 1。

## Qwen3-1.7B 模型级实验

另有 [serve_qwen.py](../serve_qwen.py) 入口。对比 HF eager 和 SDPA，每个长度、每种后端分别做 5 次预热和 30 对测量，逐对轮换缓存开关顺序。每个长度各放置 10 次头部、中部、尾部事实。批量 1，固定贪心解码 64 个位置，遇到首个 EOS 后的文本不参与判分。TTFT 从已分词的 GPU 输入开始，首个 token 出现后统计剩余的 63 次解码。延迟不含网络与分词。单独记录 P50、P95、峰值显存和逐位置命中率。

```bash
python serve_qwen.py --weights /path/to/Qwen3-1.7B --backend sdpa --length 256 --smoke
```

去掉 `--smoke` 后执行完整对照。

### 单张 H100 的实测结果

[20 组汇总数据](reports/h100_serving.csv) 共 600 次正式测量。权重使用 BF16，无量化。输入长度为 4,096 时，各指标的中位数如下。

| 后端 | KV 缓存 | 首 token（ms） | 解码（token/s） | 64 token 总耗时（ms） | 张量分配峰值（MiB） |
|---|---|---:|---:|---:|---:|
| SDPA | 关 | 54.13 | 17.39 | 3,678 | 3,529 |
| SDPA | 开 | 54.15 | 65.43 | 1,016 | 3,972 |
| eager | 关 | 161.49 | 5.36 | 11,908 | 6,105 |
| eager | 开 | 161.51 | 61.12 | 1,192 | 6,452 |

![两种后端的速度、显存及位置命中数](reports/h100_serving.png)

同一后端切换缓存时首 token 耗时接近，收益主要出现在之后的 63 个位置。显存为 PyTorch 的 `max_memory_allocated`，包括权重和活跃张量。分配器保留的缓存和进程开销另占空间，不能按表中数值直接配置整卡容量。

4,096 时四种配置的头部、中部、尾部命中数均为 10、2、10，每组各 10 题。同一套题跨后端、长度和缓存复用。三个位置的题目编号不同，填充文本也有重复。结果只针对这组提示词，无法分离位置与题目难度的影响。

### 配对位置测试

在 SDPA、开启 KV 缓存的同一模型上，加 `--paired` 后每个长度使用 30 个相同编号。每个编号在头、中、尾各出现一次，轮换三个位置的执行顺序。五档长度均用同一批编号。输出长度仍为 64，使用首个 EOS 前文本评分。本轮仅统计命中，不混入延迟表。

[450 个配对结果](reports/h100_position.csv) 中每格均为 30 个编号的正确次数。

| 输入 token | 头部 | 中部 | 尾部 |
|---:|---:|---:|---:|
| 256 | 30 | 30 | 30 |
| 512 | 30 | 22 | 30 |
| 1,024 | 30 | 28 | 30 |
| 2,048 | 30 | 23 | 25 |
| 4,096 | 30 | 6 | 30 |

同一批编号的对照排除了不同位置使用不同题号的影响。在 4,096 时有 24 个编号在首尾均可答对，放到中间却答错。512 和 1,024 的中间位置命中率没有随长度单调下降，且只有一种模板和填充规则。不要把这个结果泛化为固定的模型可用上下文长度。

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
