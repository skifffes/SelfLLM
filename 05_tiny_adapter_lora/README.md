# W05 · Tiny Adapter：Qwen3-1.7B LoRA + 数据质量消融

冻结线性分类器，用低秩增量学习合成标签。比较基座、干净训练和污染训练，检查冻结权重逐元素不变。

## 本次进度

### H100 · 原模板测试

三个独立种子（1337、2026、3407）下，两个适配器在同一组 100 道保留题都得到 100/100，包含 12 个带前导零的订单号。基座在 64 个生成 token 内没有给出能被直接解析为指定对象的回答。100 个输出中有 84 个包含“步骤”，所以 0/100 主要反映生成格式与长度约束，不能据此认定模型不会复制数字。

| 组别 | 每个种子的严格正确数 | 其中前导零正确 | 三次运行平均生成时间 |
|---|---:|---:|---:|
| 未微调 | 0/100 | 0/12 | 1.010 s |
| 干净训练 | 100/100 | 12/12 | 0.208 s |
| 替换 10% 标签 | 100/100 | 12/12 | 0.208 s |

两组微调输出都较短，因此生成时间不同，不能直接推断模型吞吐提高。固定模板上已经达到上限，无法据此证明错误标签无害。

[分种子实测](reports/h100_sft.csv) · [训练日志](reports/h100_loss.csv) · [计时和峰值](reports/h100_metrics.json)。训练日志中的 last_loss 为该次累积最后一条样本的损失，不能当作整批均值。

### 设置

已生成 1,000 条干净指令、对应的 1,000 条对照指令和 100 条隔离测试。对照组只替换 100 条答案，输入与顺序不变。

短测只训练线性层低秩增量。正式任务为将四位订单号转为 JSON，保留前导零。Qwen3-1.7B 的 q_proj、v_proj 采用 r=8，两个训练分支分别从同一冻结基座开始。只监督答案与结束符，分别记录字段格式与值正确率。

## 复核协议

正式复跑为两个分支分别深拷贝未注入 LoRA 的基座，并逐张量检查初始适配器权重一致。首轮使用 unload 后重建适配器时，PEFT 报告配置残留。种子 1337 的独立复跑与首轮相比，300 条文本输出、250 个损失记录逐条一致。最终表格只纳入具有 `branch_isolation` 标记的独立复跑。

[额外措辞对照](../robust_sft.py) 保留同一组 100 个订单号，分别改写提示、在订单号之前及之后加入货架号。货架号与目标不同，额外记录误取货架号的次数。它检验模板敏感性，不能作为新的独立测试集。

[改写提示结果](reports/h100_transfer.csv) 在三种变体中，未微调模型分别答对 95、100、78 题。每个适配器在三个种子、三种提示下都答对 100/100。解码为贪心，未微调模型只评一次。与原提示的 0/100 相比，应特别关注基座的措辞敏感性。

## 动手练习

编辑 [src/core.py](src/core.py)。返回 W + (alpha/r) * B @ A。W[out,in]、A[r,in]、B[out,r] 为张量，不能原地修改 W。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w05_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 05_tiny_adapter_lora/tests/test_w05_core.py -v
python atlas.py 5 --reference --profile smoke
python atlas.py 5 --profile smoke
python prepare_tasks.py
python qwen_tasks.py 5  # 仅查看正式配置
# 单卡 H100 上准备好 PyTorch，参照根目录 H100_EXPERIMENTS.md 安装依赖 并准备对应模型后执行
python qwen_tasks.py 5 --profile h100 --weights /path/to/local/Qwen3
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 自制 100–200 条公开/合成短任务，划分训练与固定测试；加入少量故意低质量样本以做对照。
- [ ] 尝试 Qwen3-0.6B 短序列 LoRA（r=4/8，microbatch=1，sequence≤256），先做显存探测。
- [ ] 比较未训练、干净 SFT 和混入脏数据后的准确率与格式遵守率。

交付物为训练配置/Adapter + held-out 测试表 + 失败分析。同一个固定测试集比较；不能只靠几条对话样例证明模型变强。

## 精读

- Training Language Models to Follow Instructions with Human Feedback
- Direct Preference Optimization: Your Language Model is Secretly a Reward Model
