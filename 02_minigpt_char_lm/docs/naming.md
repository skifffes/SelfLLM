# 实验编号规则

`02_minigpt_char_lm` 内部原来用 `W02 / W03 / W04` 给实验编号，与仓库根目录 16 周计划里的
"第 2–4 周"（week 02–04）是两套完全不同的东西。为避免歧义，实验编号统一改为 `E`（Experiment）。

## 对照表

| 旧编号 | 新编号 | 内容 | 报告 |
|---|---|---|---|
| W02 | **E1** | 字符级 24M/49M 基线、mask / 位置编码消融、学生版对照 | `reports/E1_tiny_baselines.md` |
| W03 | **E2** | 98M 参数、BPE 8192、TinyStories + 对话 SFT | `reports/E2_chat_90m.md` |
| W04 | **E3** | 220M（L=16）、9 片 FineWeb-Edu 混合语料、SFT mask 修复 | `reports/E3_scale_220m.md` |
| — | **E4** | 336M（L=24, d=1024）、约 22B token、一周预算 | 待产出 |

配套改名：

| 类别 | 新名字 |
|---|---|
| 配置 | `configs/e1_4090.yaml`、`configs/e2_chat.yaml`、`configs/e2_sft.yaml` |
| 脚本 | `scripts/run_e1_main.sh`、`run_e2_chat.sh`、`chain_e2.sh`、`run_e3.sh` |
| preset | `e1_24m` / `e1_49m` / `e1_tie_*` / `e1_nopos_*`、`e2_90m`、`e3_220m`、`e3_320m` |
| 产物 | `runs/e1_*`、`runs/e2_*`、`runs/e3_*` |
| 数据脚本 | `src/prepare_sft.py`（原 `prepare_w03.py`）、`src/prepare_corpus.py`（原 `prepare_w04.py`） |

## 刻意保留旧名的位置

这些不是实验代号，改名会出错或丢掉记录，因此保持原样：

1. **仓库根目录的 `README.md`、`RTX4090_EXPERIMENT_UPGRADE.md`、`details.md`、16 周计划 HTML**
   里的 `W02–W04` 指 16 周日历计划的第 2–4 周，本来就是"真正的 week"。
2. **远程服务器目录**：`/root/data/llm_w03`（venv + E2 数据）、`/root/data/llm_w04`（E3 数据与权重）、
   `/root/data/selfllm/envs/w02`（旧 venv）。移动 venv 会破坏 `pyvenv.cfg` 与 `bin/*` 的 shebang，
   移动权重没有任何收益。新实验 E4 使用全新目录 `/root/data/llm_e4`，不再复用旧目录。
3. **`runs/*/summary.json` 的 `run` 字段**：记录的是当时实际写出的绝对路径，属于实验档案，
   不随目录改名而篡改。
4. **`requirements.lock`** 里生成环境快照时的 `envs/w02` 路径，同上。
5. **远程代码副本**（`/root/data/llm_w03/code/02_minigpt_char_lm`、`/root/data/llm_w04/code/02_minigpt_char_lm`）
   是目录拷贝而非 git 工作区，内部仍是旧文件名。E2 / E3 已经跑完，不再改动这份副本；
   E4 会把新代码放到 `/root/data/llm_e4/code`。若要复现 E2/E3，请以 git 里改名后的版本为准。
