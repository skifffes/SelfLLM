# W11 · Mini Multimodal Desk：图像检索 + 短音频转录

用手算向量检查图文匹配的归一化和排序。对照点积与余弦，定位特征范数对搜索的影响。

## 第二阶段实测

20 段英语朗读的词错率为 9.76%（41/420），字符错率为 4.52%（82/1,813）。同一批 100 张图片，CLIP 原始点积分类答对 82 张，余弦相似度答对 96 张，Qwen2.5-VL-3B 答对 99 张。

Whisper tiny 的 clean 和 other 子集各含一位说话人，词错误数分别为 9/251 和 32/169。比如 7902-96591-0007 的 23 个词中有 9 次编辑错误。花卉图片五类各 20 张。另做 100 道是非题，去首尾空白并转小写后严格命中 35 题，再规范字符并去标点后命中 97 题。公开材料无法代表个人录音环境。

[audio.csv](../reports/stage02/audio.csv) · [clip.csv](../reports/stage02/clip.csv) · [vqa.csv](../reports/stage02/vqa.csv) · [交互报告](../reports/stage02/index.html#w11) · [全部结果](../reports/stage02/README.md)

## 本次进度

合成特征自测已通过。CLIP 已测 100 张授权图片，公开英语音频已评估，自录音频待补。

正式素材放在 data/ 下，记录文件名、授权、标签和转录文本。用 CLIP 做文本到图像的排序，Whisper 做短音频转写，另记错误归因。合成特征练习与正式模型入口分开运行。

## 实测入口

本阶段按配置取 100 张有署名记录的图片。采用 [TF Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) 的五类花卉，各 20 张，不训练分类器。原始包的 `LICENSE.txt` 列出作者、链接与 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 授权。准备脚本核对哈希，使用种子 1337 从署名列表抽样，在 `data/image.json` 保存每张照片的作者与地址。原图与完整数据包都留在仓库外。

在项目根目录准备[原始压缩包](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)与[对应模型](../H100_EXPERIMENTS.md)。用以下命令运行。

```bash
python prepare_flowers.py /path/to/flower_photos.tgz
python media_h100.py image --weights-root /path/to/weights
python media_h100.py audio --weights-root /path/to/weights
```

图片入口使用 `a photo of a {label}.`，按图选类别、按文本检索前五张。批量 10，预热三批，GPU 同步计时只包含模型前向。正式音频入口要求本周 `data/audio.json` 为包含三条记录的数组，路径相对本周 `data/`。仅用自录且方便在个人服务器上处理的录音。单条格式如下。

```json
{"file":"voice/01.wav","license":"self-recorded","language":"zh","text":"今天是星期一"}
```

输入为单声道 16 kHz PCM16 WAV，每段最多 30 秒。语言可选 zh 或 en。按 NFKC 规范化、忽略大小写和非字母数字字符后计算字符编辑距离。总 CER 为总编辑次数除以参考字符数。原始转录仅保存于本周输出目录。

### 单卡 CLIP 结果

[分类与逐图署名](reports/h100_classification.csv) · [文本检索](reports/h100_retrieval.csv) · [逐批计时](reports/h100_timing.csv)

100 张图片中 96 张分类正确。蒲公英和郁金香各答对 20/20，向日葵和雏菊各 19/20，玫瑰 18/20。两张玫瑰被误分为郁金香，雏菊和向日葵各有一张被判为对方。按类别名检索，每类前五张全部命中。检索使用同一小图库，五个查询不代表开放检索效果。

每 10 张图片一次前向，中位耗时 6.28 ms，张量分配峰值 640.15 MiB。计时不含读盘、图像处理和输入搬运。第一阶段只验证了 Whisper tiny 加载及静音输入的解码路径。第二阶段公开样本的转写指标见上方报告。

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
