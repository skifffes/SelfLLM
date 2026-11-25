# W02 · MiniGPT 字符级语言模型

手写一个 decoder-only GPT（字符级），把 Embedding → Attention → MLP → LayerNorm → 残差的每一步张量形状都写清楚，并用三组消融（因果掩码 / 位置编码 / 权重绑定）验证这些设计是否真的在起作用。

- 阶段：PRETRAIN · P0
- 硬件：单卡 RTX 4090 24GB（本地 8GB 也能跑 `--preset tiny`）
- 代码：纯 PyTorch，无 transformers 依赖

> **W03 分支**：同一套代码已扩展到 98.03M 参数 + byte-level BPE 8192 + TinyStories（536M 训练 token），并加了 chat 模板 SFT（含身份问答）。走 `--data-bin` 新分支，W02 的字符级路径不变。设计与实测见 `reports/W03_chat_90m.md`，入口 `scripts/run_w03_chat.sh`。

## 验收清单

| 项 | 产出 | 状态 |
|---|---|---|
| 模型可训练 | `runs/w02_main/metrics.csv` 中 val loss 单调下降 | ✅ 4.05 → 1.58（24M 档，20M tokens） |
| 张量形状说明 | `docs/tensor_shapes.md`（由 `src/shapes.py` 生成，含 causal 校验） | ✅ 上三角 attn 全 0 |
| 因果掩码单测 | `tests/test_mask.py`（4 项，含「探针能否发现泄漏」的反向验证） | ✅ 全部 PASS |
| 核心算子自测 | `tests/test_core_gpt.py`（student 实现 vs 参考实现逐元素对拍） | ✅ 参考实现 17 项全过（`core_gpt.py` 留给你写） |
| 因果掩码消融 | `runs/w02_nomask` vs `runs/w02_main` | ✅ 1.576 → 0.0054，泄漏被量化 |
| 位置编码消融 | `runs/no_pos` / `w02_nopos_24m` / `w02_nopos_49m` vs 各自对照 | ✅ 三档 +0.1078 / +0.1219 / +0.0437（中档最差，见第 3、8 条） |
| 权重绑定消融 | `runs/base_tied` / `w02_tie_24m` / `w02_tie_49m` vs 各自对照 | ✅ 三档 +0.0287 / +0.0014 / +0.0014（一律负收益，见第 4 条） |
| 生成样例 | `runs/*/sample.txt` | ✅ 7 组 |
| 精读笔记 | `notes/paper_attention.md`、`notes/paper_gpt2.md`（四问 + 推导 + 差异表，回答栏留给你） | ✅ 模板 |
| 失败分析 | `notes/failure_analysis.md`（8 条线索：现象→定位→根因；结论同步到文末「观察与失败分析」） | ✅ 8 条线索，前 7 条有实测数字，第 8 条留给你的实现 |

**主实验（对齐 `RTX4090_EXPERIMENT_UPGRADE.md` W02：20M–50M 参数、ctx 512、bf16）**
`--preset w02_24m`：8 层 / d_model 512 / 8 头 / ctx 512 → 25,253,376 非 emb 参数；batch 32 × grad_accum 2 × 512 = 32768 tok/step；lr 3e-4 + 100 步 warmup + 余弦、clip 1.0。

| run | tag | 非 emb 参数 | final / best val loss | tokens | 墙钟 | 峰值显存 | 吞吐 |
|---|---|---|---|---|---|---|---|
| `runs/w02_main` | main_24m | 25,253,376 | **1.5760** / 1.5760 | 20.0M | 3.07 min | 6.3 GB | 11.2 万 tok/s |
| `runs/w02_49m` | main_49m | 49,278,080 | **1.4949** / 1.4908 | 20.0M | 3.64 min | 6.8 GB | 9.5 万 tok/s |
| `runs/w02_nomask` | no_mask_24m | 25,253,376 | 0.0054 | 20.0M | 2.70 min | 6.3 GB | 12.4 万 tok/s |

**同预算 scale 对照（都是 20M tokens，`w02_49m` 为 10 层 / d_model 640 / batch 24 × grad_accum 2）**：非 emb 参数翻 1.95 倍，val 只从 1.5760 降到 1.4949（−0.081，相对 −5.1%），吞吐还掉了 15%。不过样本质量的主观差距大于 5%：`runs/w02_49m/sample.txt` 已经能稳定产出 `HENRY BOLINGBROKE:` 这种角色行、五步抑扬格的分行也更像原文，24M 则更容易塌成同一句反复。再把这个 49M 模型喂到 40M tokens（2 倍预算）时，train 降到 0.20 而 val 从 1.49 一路回升到 2.91（best 出现在 step≈650）——**参数量已经不是瓶颈，1.0M 字符的语料才是**，这条比「再加大模型」重要得多（该越界 run 的产物在复跑时被覆盖，只保留日志数字，见第 7 条）。

> 注意：`w02_main` / `w02_nomask` 实际各吃了 **20M tokens**（预算是 10M），原因是当时 `max_steps = tokens / (batch×block)` 漏乘了 `grad_accum`，已修复；`w02_49m` 是在修复后跑的（814 步 × 24576 = 20.0M）。数字不美化，照实记录。

**小档对照（`--preset small`，4 层 / d=256，600 步，用于消融，跑起来 20 秒一组）**

| run | tag | 非 emb 参数 | final val loss | 墙钟 | 峰值显存 |
|---|---|---|---|---|---|
| `runs/base` | full | 3,176,192 | **2.1317** | 0.29 min | 855 MB |
| `runs/no_pos` | no_pos_emb | 3,176,192 | 2.2395 | 0.28 min | 854 MB |
| `runs/no_mask` | no_causal_mask | 3,176,192 | 0.8874 | 0.27 min | 855 MB |
| `runs/base_tied` | tie_weights（`--tie`） | 3,159,552 | 2.1604 | 0.30 min | 855 MB |
| `runs/smoke` | smoke（tiny, 30 步） | 405,120 | 3.6501 | 0.02 min | 60 MB |

（`no_pos` 的「非 emb 参数」与 `base` 相同是正常的：`num_params(non_embedding=True)` 本来就把 `pos_emb` 扣掉了，位置编码的参数量要读 `params_total` 的差值——本档 65,536 = 256×256。）

小档吞吐 29.4 万 tok/s（8192 tok/step × 600 步 / 17.5 s）→ 说明 3M 模型对 4090 严重欠载；换到 24M 档后吞吐降到 11 万 tok/s、显存 6.3GB，仍只用了 24GB 的 26%，下一步该往上加 batch / ctx 或直接上 49M 档。

**tie / no_pos 大档消融（20M tokens，种子 1337，只改一个 flag；曲线见 `runs/w02_ablation_24m.png`、`runs/w02_ablation_49m.png`）**

| 档位 | 消融 | 对照 val | 消融 val | Δ | 参数差 |
|---|---|---|---|---|---|
| 24M（25.5M 总参 / 611 步） | `--tie`（`runs/w02_tie_24m`） | 1.5760 | 1.5774 | +0.0014（+0.09%） | −33,280 = 65×512 |
| 24M | `--no-pos-emb`（`runs/w02_nopos_24m`） | 1.5760 | 1.6979 | **+0.1219**（+7.7%） | −262,144 = 512×512 |
| 49M（49.6M 总参 / 814 步） | `--tie`（`runs/w02_tie_49m`） | 1.4949 | 1.4963 | +0.0014（+0.09%） | −41,600 = 65×640 |
| 49M | `--no-pos-emb`（`runs/w02_nopos_49m`） | 1.4949 | 1.5386 | **+0.0437**（+2.9%） | −327,680 = 512×640 |

两条结论：**tie 三档全是负收益，但小档（+0.0287 / +1.3%）比大档（+0.0014，已在 eval 噪声内）严重一个量级**；**no_pos 不是单调衰减，24M 档最不可替代（+0.1219），49M 档反而回落到 +0.0437**。机制与边界见文末第 3、4 条，跨档外推的教训见第 8 条。

## 核心代码留给你写（练习版）

`src/model.py` 只保留「组装」：Linear/Embedding 接线、残差网格、loss、采样。三个真正的核心算子抽到 `src/core_gpt.py`，现在是 `raise NotImplementedError` + 提示：

| 函数 | 要写什么 | 提示里的坑 |
|---|---|---|
| `build_causal_mask(n_ctx)` | 下三角 bool 掩码 | `tril` 的方向；bool 取反用 `~`，别写 `1 - mask` |
| `attention(q, k, v, n_head, mask, attn_drop)` | 拆头 → `q@k^T/sqrt(hd)` → `masked_fill(-inf)` → softmax → 合头 | 合头前 `.contiguous()`；mask 要切 `[:T, :T]`；填 `-inf` 不是 0 |
| `block_forward(x, ln1, attn, ln2, mlp)` | Pre-LN 两条残差 | 加法发生在 LayerNorm **外面** |

流程（沿用第一周 `core_bpe.py` 的范式）：

```bash
python tests/test_core_gpt.py    # 没写 -> SKIP；写完 -> 和参考实现逐元素对拍（atol 1e-6）
python tests/test_mask.py        # 行为级因果性：上三角为 0 / 前缀不变 / 反向探针
python src/shapes.py             # 重新生成 docs/tensor_shapes.md，确认 upper triangle = 0
python src/train.py --preset tiny --max-steps 60 --out-dir runs/my_smoke --tag my_smoke
```

`tests/test_core_gpt.py` 会把你的实现和 `src/core_gpt_reference.py` 对拍，所以「形状对、数值错」也能被抓出来（比如忘了除 `sqrt(head_dim)`、softmax 维度写成 `-2`、Pre-LN 写成 Post-LN）。

- 答案在 `src/core_gpt_reference.py`，建议写完再看，或者直接删掉。
- 想跳过练习、只复现本 README 的数字：`W02_CORE=reference bash scripts/run_w02_main.sh`（Windows：`$env:W02_CORE="reference"`）。默认 `W02_CORE=student`，即走你写的版本。
- 配套的笔记与第一周同构：`notes/paper_attention.md`、`notes/paper_gpt2.md` 是精读四问 + 推导 + 差异表（回答栏留空，写完再和 `core_gpt_reference.py` 对照）；`notes/failure_analysis.md` 是 8 条线索，前 7 条的数字都能在 `runs/` 里复现，第 8 条留给你的实现。

建议节奏（对齐第一周的 4 段式）：

| 时长 | 做什么 |
|---|---|
| 20min | 精读 `notes/paper_attention.md` / `paper_gpt2.md`，先把四个问题自己答一遍再动手（尤其「为什么除 `sqrt(d_k)`」） |
| 30min | 读 `docs/tensor_shapes.md`，写 `build_causal_mask` + `attention`，跑 `tests/test_core_gpt.py` 前 14 项 |
| 20min | 写 `block_forward`，跑到 17 项全绿 |
| 15min | 跑 `tests/test_mask.py`（4 项）与 `python src/train.py --preset tiny --max-steps 60`，看 loss 是否从 `ln(65)≈4.17` 往下走 |
| 15min | 回填本节「我踩的坑」与 `notes/failure_analysis.md` 的第 8 条，再和 `core_gpt_reference.py` 对答案 |

## 目录

```
02_minigpt_char_lm/
├── configs/base.yaml        # 小档模型与训练超参
├── configs/w02_4090.yaml    # 4090 主实验配置（24M/49M 档、token+墙钟双预算）
├── data/                    # 语料与词表（不入库）
├── docs/tensor_shapes.md    # 每层张量形状表
├── notes/
│   ├── paper_attention.md   # 精读四问：Vaswani 2017（缩放 / 多头 / 加性掩码）
│   ├── paper_gpt2.md        # 精读四问：Radford 2019（Pre-LN / 初始化 / 绑定 / 词表）
│   └── failure_analysis.md  # 8 条线索（含 7 条实测数字 + 你的实现踩坑），分析留给你填
├── reports/W02_summary.md   # 一页结论（4090 文档 §4.5 要求的交付物）
├── runs/<name>/             # config.json / metrics.csv / ckpt.pt / sample.txt / summary.json
├── runs/ablation.png        # 小档三消融曲线
├── runs/w02_curve.png       # 24M 档 mask on/off 曲线
├── runs/w02_scaling.png     # 24M vs 49M 同预算（20M tokens）对照曲线
├── runs/w02_ablation_24m.png # 24M 档 tie / no_pos 消融曲线
├── runs/w02_ablation_49m.png # 49M 档 tie / no_pos 消融曲线
├── scripts/
│   ├── prepare_data.sh
│   ├── smoke.sh             # 30 步冒烟，验证环境
│   ├── run_ablation.sh      # base / no_pos / no_mask 三连跑 + 出图（小档）
│   └── run_w02_main.sh      # 4090 主实验：单测 → 冒烟 → 24M 主跑 → mask 消融 → 曲线
├── tests/
│   ├── test_mask.py         # 因果掩码正确性单测（4 项，可在无 pytest 环境直接跑）
│   └── test_core_gpt.py     # 核心算子自测：你的实现 vs 参考实现（未实现则 SKIP）
└── src/
    ├── core_gpt.py          # ★ 练习：causal mask / attention / Pre-LN block 留给你写
    ├── core_gpt_reference.py# 参考答案 + W02_CORE=reference 的实现
    ├── model.py             # 只做组装：MultiHeadSelfAttention / Block / MiniGPT
    ├── data.py              # CharTokenizer + NextTokenDataset
    ├── prepare_data.py      # 语料下载（GitHub raw 优先，hf-mirror 兜底）或离线合成
    ├── train.py             # 训练主循环（bf16 + 余弦调度 + 梯度累积 + 双预算停止）
    ├── sample.py            # 加载 ckpt 采样
    ├── shapes.py            # 生成 docs/tensor_shapes.md
    └── compare.py           # 多 run 的 val loss 曲线
```

## 环境

云端 4090（Ubuntu 24.04 / Python 3.12）已建好独立 venv，环境与缓存全部落在数据盘：

```bash
# Python 解释器
/root/data/selfllm/envs/w02/bin/python

# 激活
export PATH=/root/data/selfllm/envs/w02/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com       # 国内直连 HuggingFace 用镜像
```

实测环境：`torch 2.8.0+cu128`（cu128 轮子覆盖 sm_89/4090 并自带全部 CUDA 运行时，不需要系统装 CUDA）、`numpy 2.x`、`matplotlib`、`pyyaml`、`tqdm`；`torch.cuda.is_available()=True`、bf16 可用、bf16 4096² matmul 通过、显卡识别为 `NVIDIA GeForce RTX 4090 D`（24GB）。

搭建踩坑记录（可复现）：

1. `uv` / `pip` 直连 pypi 解析 16 个大轮子（`nvidia-cublas/cudnn/cusparse` 等，共 3.7 GB）时会在依赖回溯阶段卡死十几分钟，且清华源对部分大文件只有 ~1 MB/s。
2. 可行做法是**先并行 `curl` 下轮子到本地目录，再 `pip install --no-index --find-links=<dir>`**；`pip` 同时给 `-i` 和 `--find-links` 时会重新从网络下载，务必用 `--no-index` 断网安装。
3. 轮子完整性用 `python -m zipfile -t` 校验，中断的半截包必须删掉，否则 `--no-index` 会报 `BadZipFile`。
4. 离线安装的缺包补法是循环执行「`--no-index` 安装 → 抓 `No matching distribution found for X` → `pip download --no-deps X` → 重试」。注意 `sympy` 依赖 `mpmath<1.4`，直接下 `mpmath` 会拿到 1.4.1 导致解析失败，要显式写 `"mpmath<1.4"`。

本地（Windows / 8GB 卡）自建：

```bash
python -m venv .venv && .venv/Scripts/activate    # Windows
pip install -r requirements.txt
```

## 用法

```bash
# 0. 冒烟：30 步 tiny，约 1 分钟，确认 GPU 与 AMP 正常
bash scripts/smoke.sh

# 1. 数据（tiny_shakespeare 依次试 GitHub raw / jsdelivr / hf-mirror；全失败回退合成语料）
bash scripts/prepare_data.sh

# 2. 张量形状文档
python src/shapes.py

# 3. 正式训练
python src/train.py --out-dir runs/base --tag full

# 4. 采样
python src/sample.py --ckpt runs/base/ckpt.pt --prompt "ROMEO:" --tokens 300

# 5. 三组消融 + 曲线（小档 base / no_pos / no_mask）
bash scripts/run_ablation.sh

# 6. 权重绑定对照（默认不绑，--tie 打开）
python src/train.py --out-dir runs/base_tied --tag tie_weights --tie

# 7. 4090 主实验：单测 → 冒烟 → 24M 主跑（10M tokens 预算）→ mask 消融 → 曲线
bash scripts/run_w02_main.sh
# 等价的手工命令（token 预算与墙钟预算先到先停）：
python src/train.py --preset w02_24m --config configs/w02_4090.yaml \
  --out-dir runs/w02_main --tag main_24m --max-tokens 10000000 --time-budget-min 45

# 8. 49M 档（同预算 scale 对照，20M tokens / 814 步）
python src/train.py --preset w02_49m --config configs/w02_4090.yaml \
  --out-dir runs/w02_49m --tag main_49m --max-tokens 20000000 --time-budget-min 20 \
  --eval-interval 50
```

## 关键实现点

- **Q/K/V**：一个 `Linear(d, 3d)` 切三段，再 `view(B, T, n_head, head_dim).transpose(1, 2)`；注意力矩阵形状 `(B, n_head, T, T)`（这几行留在 `model.py`，因为它们是接线不是算法）。
- **因果掩码**：`tril` 缓冲 + `masked_fill(-inf)`；`--no-causal-mask` 直接把这一步跳过，其余代码不变。实现位置：`core_gpt.py::build_causal_mask`、`core_gpt.py::attention`。
- **Pre-LN 残差**：`x = x + Attn(LN(x))`，`x = x + MLP(LN(x))`，训练更稳，不再需要 warmup 到极端小的 lr。实现位置：`core_gpt.py::block_forward`。
- **权重绑定**：默认关闭，`--tie` 可开（GPT-2 式 `lm_head.weight = tok_emb.weight`）。字符级小词表下绑定会拖慢收敛，见「观察与失败分析」第 4 条。
- **AMP**：`torch.autocast(bf16)`，4090 原生支持 bf16，无需 GradScaler。
- **初始化**：GPT-2 风格，残差投影 `std=0.02/sqrt(2*n_layer)`。
- **初始 loss 校验**：`shapes.py` 会打印初始 loss 与 `ln(vocab_size)` 对比，两者接近才说明 logits 初始化正常。

## 与论文的对应

| 论文 | 本实现对应 | 精读笔记 |
|---|---|---|
| Vaswani 2017 (Attention) | `MultiHeadSelfAttention`，缩放因子 `1/sqrt(head_dim)` | `notes/paper_attention.md` |
| Radford 2019 (GPT-2) | Pre-LN、`0.02/sqrt(2n)` 初始化、权重绑定（做成可选 `--tie`，默认关，理由见第 4 条） | `notes/paper_gpt2.md` |
| Brown 2020 (GPT-3) | 无（规模不符），只作为 ICL 讨论背景 |
| Karpathy nanoGPT | 训练循环与采样策略的工程参考 |

## 观察与失败分析

**1. base 的 loss 曲线是健康的，但远未收敛。**
600 步 val loss 4.31 → 2.13，eval 点（100/200/300/400/500/599）单调下降，没有发散也没有震荡。但 1M 字符的语料 + 3.1M 参数在 4090 上 17 秒就跑完了 600 步，`ln(65)=4.17` 的起点到 2.13 只学了「字符级 n-gram」，离能生成可读莎士比亚还有距离——`runs/base/sample.txt` 里是「莎士比亚形状的乱码」：

```
HDY ORINGARTE:
You shat ford healt mil; dill, ae miree,
Youch that Herid ove the the me
```

换行、逗号/分号/冒号、大写 + 冒号的说话人标签全都学到了（即 `\n\n[A-Z]+:\n` 这条模板），但单词是随机字母串。这恰好说明字符级 LM 在低步数下先学到的是**排版统计**而不是**词汇**。

**2. `no_mask` 的 loss 是「作弊下界」，不是改进。**
小档 2.1317 → 0.8874，24M 档 1.5760 → **0.0054**——模型规模一大，泄漏直接吃满：它能在位置 t 从 t+1 的 value 里读到答案，next-token 预测退化成「抄下一个字」。如果只看数字会得出「掩码有害」的错误结论。**这正是必须做掩码消融的价值：它给出一条任何正常模型都不可能跌到的下界；反过来，如果 mask 模型的 loss 逼近这条下界，几乎一定是掩码写错了（上三角没被 `-inf` 填满）。** 所以校验不能靠肉眼看 loss，得直接查注意力图：`src/shapes.py` 把 `causal check: upper triangle of attn is all zero -> True` 写进 `docs/tensor_shapes.md`，`tests/test_mask.py` 再用「改掉未来 token，前缀 logits 必须不变」做行为级验证，并反向验证「去掉 mask 后探针确实能发现差异」——否则这个测试是恒真的、等于没测。

**3. `no_pos` 的掉点不是单调的：24M 档最依赖显式位置信号（+0.1219 / +7.7%），49M 档回落到 +0.0437 / +2.9%。**
三档同预算对照：3.18M 2.1317 → 2.2395（+0.1078，+5.1%）、24M 1.5760 → 1.6979（+0.1219，+7.7%）、49M 1.4949 → 1.5386（+0.0437，+2.9%）。`pos_emb` 只占总参数 1.0% / 0.66%，所以这不是参数效率问题而是**信息**问题：因果掩码本身已经带一条隐式位置线索（第 t 个 token 能看到的 key 数恒为 t+1，可见长度随位置递增），`pos_emb` 补的是显式的位移维。3M 档主要吃局部 n-gram，用不上位移；24M 容量够了、开始依赖跨句/跨行结构，删掉损失最大；49M（10 层 / d 640）更深更宽，能把「可见长度 + 内容寻址」重新编码成位置信号，差距回落。
所以「位置编码有用」的证据强度是**分档的**：小档弱、中档强、大档中等；想谈 scaling 层面的结论要 3+ seed + 更长 ctx + 训练到平台期，现有单种子数据不够（详见 `notes/failure_analysis.md` 线索 7）。

**4. 权重绑定（tie）在小词表上是个坑，默认关掉；大档只是「几乎无损」，从不是正收益。**
一开始按 GPT-2 惯例把 `lm_head.weight` 绑到 `tok_emb.weight`，结果 **base 2.1317 → 2.1604，no_mask 0.8874 → 2.3976**——连泄漏基线都崩掉。大档补测后结论更明确：24M 1.5760 → 1.5774（+0.0014）、49M 1.4949 → 1.4963（+0.0014），都落在 eval 噪声（±0.001~0.002）内。原因：残差流里已经带着当前 token 的 embedding，绑定后输出投影必须用同一矩阵把 `h_t` 转到「下一个 token」的方向，等价于要求残差流主动抵消当前 token、再叠上目标 token；3.18M / 600 步学不出这个解耦（掉 1.3%），24M 以上有足够深度把两个方向分到不同子空间，损失被压平。绑定省下的参数只有 `65×d`（0.51% / 0.13% / 0.08%），换这点参数不值这条硬约束。所以默认 `tie_weights=False`，`--tie` 只作对照。

**5. 显存边界：24M/49M 都只吃 7/24 GB，但 batch 不能无脑堆。**
小档 0.86 GB、29 万 tok/s；24M 档 6.3 GB、11.2 万 tok/s；49M 档（batch 24）6.8 GB、9.5 万 tok/s。文档 §3 要求「峰值 ≤ 21GB」，看着还有 3 倍空间，于是实测了放大 batch 的边界：

| 49M 档 batch | 峰值显存 | 吞吐 | 结果 |
|---|---|---|---|
| 24（主实验） | 6.8 GB | 9.5 万 tok/s | ✅ |
| 64 | 16.6 GB | 10.3 万 tok/s | ✅ 只快 9%，显存涨 2.4 倍 |
| 96 | — | — | ❌ `torch.OutOfMemoryError`（23.5 GB 打满） |

结论：**显存不是这里的瓶颈，吞吐也不随 batch 线性涨**（batch 64 只比 24 快 9%，说明已经接近单卡算力上限）。真正卡住质量的是数据——见第 7 条。所以「把 batch 堆到 96」这条优化路线在 49M 档上不成立，96 直接 OOM，64 性价比也很低。

**6. token 预算算错过一次（照实记录）。**
第一版 `max_steps = max_tokens / (batch × block)` 漏乘了 `grad_accum`，标称 10M 实际跑了 20M（`train_tokens = 20,021,248`，正好 2×）。因此上表两个 24M run 的 tokens 列写的是真实值 20.0M；修复后 `max_steps` 会按 32768 tok/step 折算成 306 步。而且这个 bug 在第一次跑 49M 时又复现了一次——远端 `src/train.py` 还是旧版（修复只落在本地），于是「20M 预算」跑了 1628 步 / 40.0M tokens。**教训：改完脚本要么核对 md5、要么把 `planned_steps` 和 `train_tokens` 一起打进 summary 并当场对账**，否则远端静默用旧代码，实验结论全歪。

**7. 49M 在同预算下只赢 5%，2 倍预算直接过拟合。**
`w02_49m`：20.0M tokens → val 1.4949（24M 是 1.5760）。同一份 1.0M 字符语料喂到 40.0M tokens 时，train 掉到 0.20 但 val 从 1.49 反弹到 2.91，best 停在 step≈650。1.0M 字符 × 20~40 个 epoch，模型已经把语料背下来了。**这就是「参数不是瓶颈、数据是瓶颈」的直接证据**：在这个 corpus 上继续加参数或加步数都是负收益，下一步应该换 10M+ 字符的语料到 TinyStories 子集，而不是上 w02_49m 以上的档位。

**8. 单点消融会骗人：同一个 flag 在不同规模/预算下能给出方向相反的结论。**
把三组消融都补到 24M / 49M 之后，出现了三个「只测一档就会写反」的例子：

- `no_mask`：10M 预算（306 步）val 只有 2.4074，看起来「关掉掩码也没那么神」；同样配置喂到 20M（611 步）才塌到 0.0054——**作弊捷径要训得够久才学得会**，预算不足会误判成「掩码无用」。
- `tie`：小档 +0.0287（+1.3%）明确有害，24M/49M 只剩 +0.0014；只测大档会写成「tie 无害，可以默认开」。
- `no_pos`：小档 +0.1078、24M +0.1219、49M +0.0437；只测小档会写成「位置编码几乎没用」，只测 49M 会低估它在中档的作用。

所以本文每条消融都标了**规模 + 真实 token 数 + 单种子**；结论只在这个范围内成立，跨档外推是这次最容易被自己骗过去的地方（详见 `notes/failure_analysis.md` 线索 4 / 7）。

## 云端路径约定

| 用途 | 路径 |
|---|---|
| 代码 | `/root/data/selfllm/projects/02_minigpt_char_lm` |
| 环境 | `/root/data/selfllm/envs/w02` |
| HF 缓存 | `/root/data/selfllm/hf_cache`（`export HF_HOME=...`） |
| 训练日志 | `/root/data/selfllm/logs/` |
