# W03 · 98M 参数 TinyStories 对话模型

W02 的结论是「参数不是瓶颈，1.0M 字符的语料才是」。W03 直接把数据和技术栈换掉：字符级 65 词表 + 1M 字符 → **byte-level BPE 8192 + TinyStories 536M tokens**，目标是单张 4090 上数小时内训出一个**能用简单英文对话**的模型（`Who are you?` 这类问题能答）。

- 阶段：PRETRAIN → SFT · P1
- 硬件：单卡 RTX 4090D 24GB
- 远程工作目录：`/root/data/llm_w03/`（数据盘；代码在 `code/02_minigpt_char_lm`，环境 `venv/`，语料 `raw/`，缓存 `data/`，产物 `runs/`）

## 1. 与 W02 的差异

| | W02 | W03 |
|---|---|---|
| 语料 | tiny_shakespeare 前 1.0M 字符 | TinyStoriesV2-GPT4 2.23GB（**536.2M** 训练 token） |
| 验证集 | 同语料 10% | 独立 `valid` 文件（5.41M token） |
| 分词 | 字符级，vocab 65 | byte-level BPE，**vocab 8192**，4 个特殊 token |
| 模型 | 25M / 49M | **98.03M**（d768 / 12 层 / 12 头 / ctx 512） |
| token 预算 | 20M（≈22 epoch） | **1.6B**（≈3 epoch） |
| 对话能力 | 无 | chat 模板 + SFT（含身份问答） |

## 2. 数据

| 文件 | 大小 | 用途 | token |
|---|---|---|---|
| `TinyStoriesV2-GPT4-train.txt` | 2.23 GB | 预训练 | 536,187,609 |
| `TinyStoriesV2-GPT4-valid.txt` | 22.7 MB | 验证 | 5,414,606 |
| `TinyStories-Instruct-train.txt` | 2.66 GB | SFT | 16,924,672（33,056 个 512 窗口） |

- 文档分隔符 `<|endoftext|>` 在编码时被显式映射成特殊 token id，不做字面切分。
- 全部编码成 `uint16 .bin`（1.07 GB）供 memmap 随机取样，训练时**不再重复 tokenize**；这是 2GB 语料能跑起来的前提。
- SFT 集：60,000 条故事指令（15.37M token）+ 177 条身份/闲聊问答重复 344 份（1.84M token，占 11%），共 16.92M token，监督 token 占 88.8%。

## 3. 吞吐实测（98M / ctx512 / bf16，4090D）

| 配置 | tok/s | 峰值显存 |
|---|---|---|
| batch 16 × accum 3，未编译 | 68.5k | 8.5 GB |
| batch 32 × accum 2，未编译 | 66.5k | 15.4 GB |
| **batch 16 × accum 3 + `torch.compile`** | **122k** | **7.07 GB** |

`torch.compile` 在这里是 1.8× 的白拿加速，且显存更低；batch 加大反而因为显存压力掉速，所以最终配置是 `batch 16 × accum 3 = 24,576 tok/step`。

## 4. 训练配置

**预训练**（`configs/w03_chat.yaml` + `--preset w03_90m`）

| 项 | 值 |
|---|---|
| 参数 | 98,032,128 总 / 91,347,456 非 emb |
| 结构 | d_model 768 / 12 层 / 12 头 / head_dim 64 / ctx 512 / dropout 0 |
| 步数 | 65,105 步 × 24,576 tok = 1.6B token（≈3 epoch） |
| 优化 | AdamW，lr 6e-4、warmup 500、余弦退火到 6e-5，wd 0.1，clip 1.0 |
| 预算 | `--max-tokens 1.6e9 --time-budget-min 250` 双闸 |
| 预计 | ≈3.7 h @122k tok/s |

**SFT**（`configs/w03_sft.yaml`）

| 项 | 值 |
|---|---|
| 起点 | 预训练 `ckpt.pt`（`--init-from`） |
| 预算 | 68M token（≈4 epoch） |
| 优化 | lr 1e-4、warmup 100、余弦到 5e-6，wd 0.0 |
| 损失 | **只在 assistant token 上算**（`loss_mask`），prompt 不监督 |

## 5. chat 模板

```
<|endoftext|><|user|>\n{question}\n<|assistant|>\n{answer}<|end|>
```

- `<|endoftext|>` 当 BOS/文档起点，`<|end|>` 当 EOS，生成时遇到 `<|end|>` 停。
- 训练和推理共用 `data.py::chat_ids`，避免模板漂移（这是「会答」和「答非所问」的常见分界线）。

## 6. 身份问答（SFT 里的关键一环）

177 条问答分 12 组：身份（19 种问法）、是不是人、谁做的、多大、会什么、说什么语言、寒暄、感谢、告别、有没有身体，加上 18 个简单词的定义和 13 条「做不到」的边界回答。核心答案只有一句：

```
I am MiniGPT, a small language model trained from scratch on simple English stories.
```

这一部分被刻意重复了 344 份（占 SFT token 的 11%）。**这是过拟合，属于设计意图**：`Who are you?` 能答出来靠的是格式与内容记忆，不是理解。要观察的副作用是它会不会污染故事生成——SFT 后必须同时检查「问它写故事还写不写」。

## 7. 代码改动

| 文件 | 改动 |
|---|---|
| `src/data.py` | 新增 `HFBpeTokenizer`（特殊 token 命名访问）、`BinDataset`（uint16 memmap + 向量化取样 + 可选 loss mask）、`chat_ids/chat_example/generate_chat` |
| `src/model.py` | `forward` 增加可选 `loss_mask`，SFT 只监督答案段；其余不变 |
| `src/train.py` | 新增 `--tokenizer-kind bpe`、`--data-bin/--val-bin/--mask-bin/--val-mask-bin`、`--init-from`、`--eval-prompts`；preset `w03_90m`/`w03_70m`；`torch.compile` 保存时剥掉 `_orig_mod.` 前缀 |
| `src/prepare_w03.py` | 新增：文档流式切分 → BPE 训练 → uint16 编码 → SFT 打包（含身份问答与 mask） |
| `src/chat.py` | 新增：多轮 REPL + 批量提问，遇 `<|end|>` 停 |
| `scripts/run_w03_chat.sh` | 新增：`prepare / profile / pretrain / sft / chat` 五段 |
| `scripts/chain_w03.sh` | 新增：无人值守接力（预训练结束 → SFT → 采样） |

W02 的字符级路径**完全不变**，所有新能力都走 `--data-bin` 分支。

## 8. 复现

```bash
bash scripts/run_w03_chat.sh prepare    # BPE + 编码 + SFT 集（约 20 min，只需一次）
bash scripts/run_w03_chat.sh profile    # 100 步，确认吞吐/显存
bash scripts/run_w03_chat.sh pretrain   # 1.6B tokens ≈ 3.7h
bash scripts/run_w03_chat.sh sft        # 68M tokens ≈ 10 min
bash scripts/run_w03_chat.sh chat       # 批量提问
python src/chat.py --ckpt runs/w03_chat_sft/ckpt.pt   # 交互
```

## 9. 结果

### 9.1 预训练

| 项 | 值 |
|---|---|
| 步数 | 65,105 / 65,105（`stopped_by = max_steps`，时间闸未触发） |
| 训练 token | 1,600,020,480 |
| 墙钟 | **220.4 min（3.67 h）**，对齐 121k tok/s 的实测吞吐 |
| val loss | 9.028 → **1.046**，最好 **1.0055**（step 62k） |
| 峰值显存 | 7,073 MB |

val 曲线：`9.028(0) → 1.585(2k) → 1.424(4k) → 1.283(10k) → 1.032(56k) → 1.0055(62k) → 1.046(65k)`。

前 2k 步就吃掉 82% 的下降（9.03 → 1.59），剩下 6 万步只再降 0.54，是 TinyStories 这种小语料的典型形状。末段 1.046 > 1.0055 不是发散：cosine 末端 lr 已到 6e-5，波动来自 batch 噪声，`65104→1.046` 与 `62000→1.0055` 属同一水平带。

### 9.2 SFT

| 项 | 值 |
|---|---|
| 步数 | 2,767 |
| token | 68,001,792（16.9M 数据 × 4 epoch） |
| 墙钟 | 9.93 min |
| val loss | 1.3735(0) → **1.089**(1k) → 1.1129(末) |
| train loss | 1.508(0) → 0.724(末) |

1k 步后 val 就开始回升而 train 继续掉，是 60k 条数据上 4 epoch 的典型过拟合。这里 val 是**只在 assistant token 上的 CE**，和预训练的下一个 token CE 不是同一个分布，两者数值不可直接比较。

### 9.3 对话实测

用 `src/chat.py --device cuda --max-new-tokens 70` 跑 7 个 prompt，temperature 0.8 / top_k 50：

| prompt | 回答（截断） | 判定 |
|---|---|---|
| `Who are you?` | `I am MiniGPT, a small language model trained from scratch on simple English stories.` + 该句复读 2 次 | 身份**命中**，尾部复读 |
| `What is your name?` | 同一句身份答案，随后漂移成"Children like to play with the train set…" | 命中后漂移 |
| `How are you today?` | `I am doing well, thank you!` + 同一段训练句复读 3 次 | 命中后复读 |
| `Tell me a story about a cat.` | Lily 去公园、遇到大狗、被吓跑，完整情节 | 正常 |
| `Write a story about a dragon.` | 山上的巨龙 + 小男孩鼓起勇气，完整开头 | 正常 |
| `What is two plus two?` | `I cannot do math well. I am a very small model. I only know simple English stories.` | 边界回答生效，尾部复读 |
| `What is a cat?` | `A cat is a small animal with soft fur and a long tail.` + Sara 养猫的小故事 | 定义正确 |

### 9.4 结论

1. **主目标达成**：`Who are you?` / `What is your name?` / `How are you?` 的首句都稳定落在身份答案上，1.6B token 预训练 + 10 分钟 SFT 做到了「能问答」。
2. **副作用可控**：问它写故事仍然照写，猫和龙都有完整的人物、动机、冲突开头。身份 SFT 没有把通用生成能力打坏——这是这次最需要验证的一条。
3. **主要缺陷是「不会停」而不是「答错」**：身份答案只有一句话且被重复 344 份，模型学到的是「这个输入 → 这句话」，没学到「说完就 `<|end|>`」，于是首句正确后继续按故事分布续写，表现为复读 + 漂移。
4. **边界样本按设计生效**：`2+2` 不硬算，回「我不会数学」；定义类问题给了可用的正确答案。

> **订正（W04 期间发现）**：第 3 条对「不会停」的归因不完整。真正的主因是一个
> **loss mask 位移 bug**：`chat_example()` 先把 mask 左移一位，`BinDataset` 又按
> target 位置取一次，净效果是 `<|end|>` **从未被监督**；另外 `pack()` 把超长故事
> 截断时也丢掉了结尾的 `<|end|>`。W03 用的正是这套代码，所以它不可能学会停止。
> 身份答案重复是次要因素。详见 `W04_scale_220m.md` 第 8.3 节。

改进方向（按性价比排序）：

- 身份答案**加长并多样化**（每人 2~3 句不同措辞），让同一问法下也有多种结尾，压掉复读；
- 提高 `<|end|>` 的采样确定性：对身份/寒暄类 query 降到 `temperature 0.3`，或加 `repetition_penalty`；
- SFT 步数从 4 epoch 降到 2 epoch（val 在 1k 步就触底），顺便省一半时间。

产物：`runs/w03_pretrain/`（`ckpt.pt` 在远程，392 MB）、`runs/w03_chat_sft/`；本地仓库已同步 `config.json / metrics.csv / sample.txt / summary.json`。
