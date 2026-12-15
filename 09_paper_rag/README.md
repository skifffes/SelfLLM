# W09 · Paper RAG：带引用的离线知识问答

从计划页的真实论文目录建立词项索引。用 30 条人工查询检索原始 source_id，把召回与生成质量分开测。

## 本次进度

60 条论文笔记、30 条查询，BM25、词频余弦和倒数排名融合的 Recall@3 均为 30/30。首条来源命中分别为 30、29、30。

问题取自本仓库 V3 标题和导读，查询是人工编写的近义片段，存在明显用词重合。检索后读取年份并核对来源。词频余弦是稀疏向量基线，未加载神经嵌入或生成模型。

## 模型级检索与回答

[rag_qwen.py](../rag_qwen.py) 使用同一批 60 篇导读和 30 个手写查询。比较 BM25、冻结 Qwen3-1.7B 的末层均值向量与倒数排名融合。向量基线没有专门做对比学习。无证据组用于检查拒答，检索组只传前三条候选。位置对照显式加入正确证据，分别放在头、中、尾，不纳入检索排名。2K、4K、8K 是证据上限，报告另记实际 token 数。若资料不足以填满较长窗口，应按实际长度解释。

```bash
python rag_qwen.py --weights /path/to/Qwen3-1.7B --smoke
```

去掉 `--smoke` 后执行完整对照。

## 动手练习

编辑 [src/core.py](src/core.py)。按 BM25 给分词后的文档列表排序，返回前 k 个下标。使用 log(1+(N-df+0.5)/(df+0.5))，k1=1.5、b=0.75。同分保留原顺序，不返回零分文档。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w09_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 09_paper_rag/tests/test_w09_core.py -v
python atlas.py 9 --reference --profile offline
python atlas.py 9 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 准备 30–60 篇自己可合法使用的论文摘要或笔记；按 source_id 建立索引。
- [ ] 比较 BM25 与小 Embedding 模型的 Recall@K，并建立混合检索或轻量 rerank。
- [ ] 固定 30 道问答测证据命中、回答准确率和证据引用匹配；不可信检索文本不作为指令。

交付物为索引 + Retrieval/Answer Evaluation + 引用样例。有 Gold evidence、Recall@K、来源归属；不存在把检索结果当高优先级系统命令。

## 精读

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection
