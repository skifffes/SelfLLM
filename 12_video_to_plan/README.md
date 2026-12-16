# W12 · Video-to-Plan：抽帧 + 目标检索 + 状态机动作规划

在模拟视频时间轴上依次识别目标事件，比较不同采样率下的漏检。所有动作仅输出离线日志。

## 第二阶段实测

10 条三段式序列中，等距抽 4 帧时有 9 条按顺序命中，8 帧、16 帧、1 fps 和 2 fps 均为 10 条。50 次倒序对照均未误通过。

将 Wikimedia Commons 的 30 段真实素材按类别组合为 10 条 18 秒序列，事件标签来自素材类别。2 fps 共 360 帧，CLIP 分类命中 347 帧。失败案例只采到一帧马，误判成风机。五种策略复用相同帧的分类结果，不能用总耗时比较采样速度。此处只验证粗粒度先后关系，连续操作和动作边界仍需单独标注。

[temporal.csv](../reports/stage02/temporal.csv) · [交互报告](../reports/stage02/index.html#w12) · [全部结果](../reports/stage02/README.md)

## 本次进度

模拟时间轴有 24 帧。取 4 或 8 帧时漏看 open，取 12 帧时漏看 place，完整序列才能完成。

上面的模拟测试只测确定性动作状态机。第二阶段另用公开素材验证了视觉模型和时序匹配，未连接实体设备。真实采样时须记录视频来源、时间戳与标注。

## 真实视频入口

[media_h100.py](../media_h100.py) 只读取明确列入本周 `data/video.json` 的 10 段本地视频。自录视频每段 15–30 秒、固定帧率，文件相对本周 `data/`。清单为 JSON 数组，单条记录示例适用于一段 20 秒的视频。

```json
{
  "file": "clips/01.mp4",
  "license": "self-recorded",
  "events": [
    {"label": "open", "start": 1, "end": 5, "caption": "an open box"},
    {"label": "place", "start": 6, "end": 10, "caption": "a hand puts a book in a box"},
    {"label": "close", "start": 12, "end": 18, "caption": "a closed box"}
  ]
}
```

事件标注用秒作单位，左闭右开，要求按时间顺序列出 3–5 个不同事件。每段分别以 1 fps、2 fps 和等距 4、8、16 帧取样，CLIP 在事件描述和空闲场景中选最高分。对每组同时记录标注轨迹、预测轨迹、预测逆序时状态机输出的下一目标。采样缺失和识别错误分开检查。这里只测视觉与离线动作计划，音频转录入口见 [W11](../11_mini_multimodal_desk/README.md)。

```bash
python media_h100.py video --weights-root /path/to/weights
```

帧时刻按帧号和帧率估算，变帧率视频需要先转为固定帧率。

## 动手练习

编辑 [src/core.py](src/core.py)。从按时间排列的观测值中依次匹配目标序列，允许插入无关帧。返回下一目标，全部完成时返回 None。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w12_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 12_video_to_plan/tests/test_w12_core.py -v
python atlas.py 12 --reference --profile offline
python atlas.py 12 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 使用自录 15–30 秒短视频，用 OpenCV 每秒抽 1 帧/2 帧，标记 3–5 个事件。
- [ ] 用 CLIP 计算片段与文本指令的匹配，比较时间顺序是否影响任务判断。
- [ ] 在模拟场景里用确定性状态机输出下一步动作，记录误检和延迟；不接真实机器人执行。

交付物为短视频/帧索引 + 时序检索 + 简单动作状态图。能够区分感知、预测、规划、控制；不声称复现 VLA 的真实策略训练。

## 精读

- RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
- World Models
