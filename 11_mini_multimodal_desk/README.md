# W11 · Mini Multimodal Desk：图像检索 + 短音频转录

用手算向量检查图文匹配的归一化和排序。对照点积与余弦，定位特征范数对搜索的影响。

## 本次进度

合成特征的归一化与检索自测已通过。未使用真实照片或音频。

正式素材放在 data/ 下，记录文件名、授权、标签和转录文本。用 CLIP 做文本到图像的排序，Whisper 做短音频转写，另记错误归因。现有入口只接收合成特征，未实现模型解码。

## 动手练习

编辑 [src/core.py](src/core.py)。返回与 query 余弦相似度最高的候选下标，同分取最早。空候选、零向量或维度不匹配抛 ValueError。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w11_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 11_mini_multimodal_desk/tests/test_w11_core.py -v
python atlas.py 11 --reference --profile smoke
python atlas.py 11 --profile smoke
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 使用 12–20 张自己拍摄或可授权使用的图片，用 CLIP ViT-B/32 做零样本分类/文本搜索。
- [ ] 取 3 段每段 ≤30 秒的自录中文/英文音频，用 Whisper tiny/base 做 ASR。
- [ ] 对比纯文本描述、图文相似度和转录文本的误差；明确理解 vs 生成的区别。

交付物为可运行 demo + 每模态误差样例 + 耗时/显存记录。素材许可清晰、报告 CLIP 分类与 ASR 错误案例，不需要跑大型 VLM。

## 精读

- CLIP: Learning Transferable Visual Models From Natural Language Supervision
- Robust Speech Recognition via Large-Scale Weak Supervision
