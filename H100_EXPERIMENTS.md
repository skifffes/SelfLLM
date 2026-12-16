# SelfLLM · 单卡实验运行说明

2026-12-16 更新。首选 8 卡节点上的一张空闲 H100 80GB。备用设备是单张 RTX 4090，只有显式选择后才会使用。本地 5060 和 CPU 用于调试与离线验证。

[16 周目录](README.md) · [第一阶段实测](reports/stage01.md) · [三种子基础结果](reports/h100_baseline.md) · [离线实验](reports/offline_20261215.md)

## 目录与环境

在自己的项目根目录中并排放置 `envs/`、`cache/`、`weights/` 和 `runs/<实验名>/`。每次运行使用新的实验目录。只同步项目代码、配置和获准使用的训练输入，连接文件、Git 历史和登录信息均无需上传。缓存与临时目录也放在个人目录。

实测环境使用 Linux、Python 3.10.12、服务器预装的 PyTorch 2.2.0a0+81ea7a4 和 CUDA 12.3。新环境可用较新稳定版 PyTorch。不要替换服务器系统包。额外依赖安装在自有虚拟环境中，见 [requirements_h100.txt](requirements_h100.txt)。

## 运行前检查

1. 用 `nvidia-smi` 检查显存、利用率和现有任务。只选择已获授权且空闲的设备。
2. 通过调度器或 `export CUDA_VISIBLE_DEVICES=<单一空闲卡编号>` 设置单张可见卡。任务不会自动更换设备。程序通过 PCI 总线号检查正在使用该设备的计算进程，分配上限 70 GiB，尽量预留 8 GiB。此检查无法锁定共享设备。
3. 使用已激活的 Python 环境，在本次实验根目录运行下列命令。需要 W01 的 `data/corpus/train.jsonl` 与 `data/fixtures/manifest.csv`，训练阶段不读取 W01 测试集。

```bash
python prepare_tasks.py
python stage_h100.py
python stage_h100.py --execute
python summarize_h100.py
```

基础队列对 W03、W04、W08 分别先短测，再串行运行三个种子。各组写入独立目录。W03 使用固定数据划分与验证样本，训练种子仅改变初始化及训练采样。W04 每组只切换一种设置。W08 单层注意力基准和模型服务指标分别记录。

## 扩展实验

`python study_h100.py 3 --seed 1337` 可预览扩展组。传入 `--case mixture` 才会执行指定组。扩展组包括 0%、50%、100% 的语料配比、以 25.61M 模型为基准的近似等 FLOPs 对照，以及固定每步 16,384 个 token 的三档宽度、三档上下文训练测量。

Qwen 采用本地 safetensors 权重。每个目录包含对应配置、分词器与权重。下载后校验文件哈希，再在对应模型目录放置空文件 `VERIFIED` 供队列识别。模型标识与本轮使用的版本如下。

| 周 | 模型 | 版本 |
|---|---|---|
| W05 / W06 / W08 / W09 / W10 / W13 | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| W07 / W15 | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |

W09 专用向量对照另用 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)，离线放置在 `weights/bge-small-zh-v1.5`。使用原生 safetensors 权重。

W11 与 W12 使用 [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) 和 [Whisper tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) 的模型、处理器与分词器文件。分别放入 `weights/clip-vit-base-patch32` 和 `weights/whisper-tiny`。CLIP 的原始权重在本地 PyTorch 2.10 上执行 `python convert_clip.py /path/to/clip-vit-base-patch32` 转为 safetensors。脚本校验指定版本的 SHA-256，仅加载权重。服务器只使用转换结果。Whisper 直接使用官方 safetensors。

在基础队列写入 `stage_logs/status.json` 后，只启动一次扩展队列。它等待基础任务完成后再占用同一张卡，按权重到位顺序穿插模型短测和正式实验。若权重未到位则先做其余扩展组。无可运行任务时只等待文件就绪，不持有 GPU 上下文。

```bash
python continue_h100.py --weights-root /path/to/weights
```

只跑某一周时，先执行 `python qwen_tasks.py 5 --profile h100 --weights /path/to/weights/Qwen3-1.7B --smoke`，确认生成和反向传播正常，再去掉 `--smoke`。W06 和 W07 按表替换周次与模型。仅指定周次时显示参数，不会下载模型。

## 模型级对照

扩展队列启动后，可在同一目录、同一可见卡设置下执行一次下列命令。控制器只在扩展队列成功结束后开始运行，共享原来的 270 分钟截止时间。

```bash
python finish_h100.py --weights-root /path/to/weights --execute
```

先复核 W05 适配器分支隔离、改写提示与 W06 三种子结果，随后按顺序进行 [可验证奖励对照](07_verifier_arena/README.md)、[论文检索与生成](09_paper_rag/README.md)、[双任务 LoRA](15_four_layer_update/README.md) 和 [HF 单卡推理](08_context_serving_bench/README.md)。最后一项逐个长度比较 eager、SDPA 的缓存开关，写入逐条延迟和准确率记录。各项先短测，子进程独立退出后才会开始下一项。

## 同一阶段的追加诊断

在模型级队列成功结束、预算仍有余额时，执行 `python diagnostics_h100.py --weights-root /path/to/weights`。每组单独保留配置，沿用最初的截止时间。此入口不参与基础对照。

- W06 每个高难度问题采样三条完整路径，对同一批 token 逐步截取 64、128、192、256、384 个位置。观察严格合规、数值复核和触顶率，单独标注总预算变化。
- W09 为 60 条资料补入 W01 训练集片段，按实际证据 token 数复核 2K、4K、8K。
- W05 以原有 10% 污染集合为起点，嵌套扩大污染范围。使用下一条样本答案或统一的 0000 两种错误标签，对照随机错配与集中偏差。只在剩余时间充足时启动新的种子。

## 模型决策与补充对照

追加诊断成功结束后，`python controls_h100.py --weights-root /path/to/weights` 预览剩余任务。加 `--execute` 后依次运行，时间仍从基础队列开始计。脚本不重复运行已创建的输出目录。

- W13 先验证单个沙箱任务，再在同一批 20 个任务上比较固定工作流和模型选择动作。
- W10 用 SQLite 合成记录复测四种上下文策略，W11 评估 CLIP。先按 [W11](11_mini_multimodal_desk/README.md) 准备图片。语音和视频使用单独入口，不随队列自动读取。
- W07 重新训练格式奖励分支，每个种子达到对应精确奖励的更新次数就停止。用独立题比较严格分数，同时报告实际采样组数。
- W06 保持题集、评分器、温度和输出预算，在提示词前增加一个格式示例。该题与答案均不在评测集中。
- W15 固定每步 32 条、200 次更新，补测 1、2、4、16、24、31、32 条回放。全回放组不接触新任务训练样本。

- W09 对比 BM25、BGE 及其倒数排名融合。W08 在同一编号上比较三种信息位置，独立于首次测速。

- W05 最后保持污染率为 50%，更换错误编号及污染样本集合，复用主实验中已跑过的对照。

## 预算与输出

基础与扩展队列共享从基础队列开始算起的 270 分钟上限，单个训练子进程最多 120 分钟。超时或错误会停止相应队列。服务器运行可用系统 timeout 包裹队列作外层保护。程序不会预约、释放或关闭服务器。每次启动前重新检查显卡，资源不足时保留日志并停下。

已完成组的指标保存在各周 `outputs/`，控制台记录和阶段状态位于 `stage_logs/`。中断后从未完成的组重新开始，不支持恢复一半的优化器状态。若最后的 controls_h100.py 中断，确认原进程已退出，保留失败日志和未完成的输出到其他目录，在原执行命令增加 `--start-at <active.json 中的任务名>` 即可从该组重跑。保留完整输出在个人目录，仓库只提交去除私人路径后的配置、指标和图表。

在包含已完成输出的项目目录中执行 `python summarize_study.py` 汇总 W03/W04 扩展结果。执行 `python summarize_qwen.py` 汇总已完成的模型级指标，W05 只取独立基座复跑。数据、输入清单和模型不入库，重新汇总图片评测时需保留准备阶段的 `11_mini_multimodal_desk/data/image.json`。运行 `python plot_qwen.py` 可从已提交的 CSV 重画 W05、W06、W08、W15 图表。

## 第二阶段

在同一个人项目目录下新建 `runs/stage02`，与 `runs/stage01` 并列。下列命令从新目录执行。沿用第一阶段的 W01 训练语料、注入样本清单、`outputs/toy_bpe_2000.json`、各周准备好的输入和 W11 图片清单。不要复制旧的训练输出和调度日志。权重只从 `../../weights/` 读取，使用 Qwen3-0.6B、Qwen3-1.7B、clip-vit-base-patch32、whisper-tiny 和 [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)。

公开素材可在能联网的准备机上获取。安装 requests、pyarrow、ffmpeg 和支持 AV1 的 OpenCV。脚本按 SHA-256 检验下载文件。把 W11、W12 的 `data/public` 原样放入新目录，服务器用 OpenCV 4.10.0.84。两段 AV1 片源可在准备机预解码为无损帧缓存。来源、作者和授权随 [视频清单](stage2/videos.json) 记录。语音源自 [LibriSpeech](https://www.openslr.org/12)，取 [固定版本的公开子集](https://huggingface.co/datasets/sanchit-gandhi/librispeech_asr_dummy/tree/0ecd59e6c3eb60bae5e124ec827f60d5f8e2a2d1)，CC BY 4.0。

```bash
python -m stage2.materials audio
python -m stage2.materials video --cache-av1
python -m stage2.tokens
python -m stage2.final_eval show
```

确认只有一张空闲 H100 可见，按顺序执行。去掉 `--execute` 可预览每项的参数与超时分钟数。完整队列由 [run.py](stage2/run.py) 和 [schedule.py](stage2/schedule.py) 定义。

```bash
set -e
for phase in scaling core systems regularization ablation followup diversity order; do
    python -m stage2.run "$phase" --execute
done
```

- scaling 跑三种子 × 三配比 × 三种模型，每组 12,000 步。保留其中一组的两个注意力快照。
- core 包含公开视听材料、偏好优化、推理搜索、过程奖励和整模型静态批处理。
- systems 包含检索路由、版本记忆、沙箱与策略评估、视觉问答、全参显存对照和新旧知识冲突。
- regularization 在 25.6M、1∶1 配比下单独改变 dropout 或权重衰减。
- ablation 沿用 W03 的字节级数据与模型设置，补做 W02 位置编码与掩码消融，输出放在 W03 的同一实验目录。
- followup 保留首次结果，增加三项解释失败原因的对照。W05 从同一个已保存的污染适配器出发，保持训练标签不变，换用四种提示。W06 尝试格式示例。W07 先用独立生成的 1,000 道题做监督学习，再应用两种奖励。
- diversity 用 W01 另外五本英文书替换每批 25%、50%、75% 的样本。原有两本书等比例，验证集不变。order 将 W05 同一道题中的字段顺序交换再测，依赖前面保存的适配器。
- W16 独立集已使用一次。仅查看 [已冻结结果](16_mini_evolution_v2/reports/stage02_study.md)，终测不在训练队列中。

各队列共享从 scaling 启动时计时的 270 分钟预算与单卡文件锁。每项成功后在 `stage_logs` 写入同名 .done 文件。中断后先检查日志与当前 GPU 占用，将失败任务的未完成目录单独存档，再从同一阶段启动。程序跳过已完成项，不延长时间。输出保存在各周 `outputs/stage02` 下。

运行 `python -m stage2.summarize` 从完成的任务提取汇总表，排除短测与模型原文。运行 `python -m stage2.plots` 绘制曲线，重画注意力热图还需要保留原始的 attn 文件。审核各项统计并同步修订 reports/stage02/weeks.json 后执行 `python -m stage2.publish`，更新报告和原计划页。结果摘要由人工核对，不会随训练自动改写。
