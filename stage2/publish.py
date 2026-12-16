"""Publish the annotated second stage in the original Atlas and the offline detail view."""
import csv
import json
import re
from html import escape
from pathlib import Path
from atlas import ROOT, directory
from .summarize import DEST, read

CSS = """
.lab-second{background:#eef3fe;color:#304866;border-left-color:#4266b1}
.lab-second a,.lab-second strong{color:#274f9e}
.lab-link{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:12px 15px;margin:10px 0 16px;color:#233f72;background:#eef3fe;border:1px solid #cfdbf4;border-radius:10px;font-size:13px;line-height:1.6;text-decoration:none}
.lab-link:hover{border-color:#4266b1}
"""
BANNER = '<a class="lab-link" href="./reports/stage02/index.html"><b>第二阶段 · 单张 H100 与 CPU 实验</b><span>按周查看结果与交互曲线 ↗</span></a>'
CARD = '''${p.stage2?`<div class="lab-observation lab-second"><strong>第二阶段 · ${esc(p.stage2.title)}</strong><div>${esc(p.stage2.summary)}</div><a href="./reports/stage02/index.html#w${w.n}">查看方法与数据 ↗</a></div>`:""}
     ${p.stage2?.figure?`<details class="lab-plot lab-second"><summary>${esc(p.stage2.figure[0])} · 展开图表</summary><a href="./reports/stage02/${p.stage2.figure[1]}"><img loading="lazy" alt="${esc(p.stage2.figure[0])}" src="./reports/stage02/${p.stage2.figure[1]}"></a></details>`:""}'''


def atlas(weeks):
    path = next(ROOT.glob("LLM_Atlas*.html"))
    text = path.read_text(encoding="utf8")
    match = re.search(r'<script id="atlas-data".*?>(.*?)</script>',text,re.S)
    data = json.loads(match[1])
    assert len(data["papers"])==137
    for week in data["weeks"]:
        n = str(week["n"])
        project = week["project"]
        if n in weeks:
            project["stage2"] = {k:v for k,v in weeks[n].items() if k in ("title","summary","figure")}
    payload = json.dumps(data,ensure_ascii=False,separators=(",",":"))
    assert "</script>" not in payload
    text = text[:match.start(1)] + payload + text[match.end(1):]
    if "class=\"lab-link\"" not in text:
        text = text.replace("</style>",CSS+"</style>",1)
        anchor = '<div class="week-list" id="weekList">'
        assert anchor in text
        text = text.replace(anchor,BANNER+"\n      "+anchor)
        anchor = '<div class="project-detail"><b>交付物'
        assert anchor in text
        text = text.replace(anchor,CARD+"\n     "+anchor,1)
        text = text.replace('strong>${esc(p.observation.label)}','strong>第一阶段 · ${esc(p.observation.label)}')
    path.write_text(text,encoding="utf8",newline="\n")


def markdown(weeks):
    parts = ["# 第二阶段实验记录", "2026-12-16 · 单张 H100 80GB · 三种子训练与离线对照",
             "[课程总览](../../README.md) · [交互曲线](index.html) · [复现步骤](../../H100_EXPERIMENTS.md#第二阶段)",
             "在本地打开 index.html 可以切换训练配置和步数。GitHub 页面直接显示下列结果。每组数据的详细口径见对应实验脚本。",
             "重复运行采用种子 1337、2026、3407。同一套保留题上的重复评测按运行次数合计，不能当作等量的独立题目。时延不含排队和网络时间，吞吐按批次统计。原始素材、逐题模型文本和权重保存在个人目录。"]
    parts.append("W03 表中 ratio 指 A 在原有两本书中的百分比，extra_percent 指引入的五本书占所有训练样本的百分比。stage1 仅填写有直接对照的基线。best_loss 是单次运行的最低点，图上标记的是三条曲线先平均再取最低点。")
    if (DEST/"timing.csv").is_file():
        with (DEST/"timing.csv").open(encoding="utf8") as f:
            timing = list(csv.DictReader(f))
        from datetime import datetime
        start = datetime.fromisoformat(timing[0]["start"])
        end = datetime.fromisoformat(timing[-1]["end"])
        minutes = int((end-start).total_seconds()//60)
        tests = sum(int(r["check"]) for r in timing)
        parts.append(f"单卡队列从北京时间 {start:%H:%M:%S} 跑到 {end:%H:%M:%S}，约 {minutes//60} 小时 {minutes%60} 分钟。"
                     f"共 {len(timing)-tests} 项正式任务和 {tests} 项短测，串行执行。W01 和 W16 在队列外使用 CPU。"
                     "详见[运行时间表](timing.csv)。")
    for number,row in sorted(weeks.items(),key=lambda x:int(x[0])):
        n=int(number)
        parts.extend([f'## W{n:02} · {row["title"]}',row["summary"],row["detail"]])
        if "figure" in row:
            label,src = row["figure"]
            parts.append(f"![{label}]({src})")
        if n==3:
            parts.append("![等比例混合的三种子验证曲线](duration.png)")
        parts.append(" · ".join(f"[{Path(f).name}]({f})" for f in row["files"]))
    parts.extend(["## 公开材料与计时边界",
                  "语音取自 [LibriSpeech](https://www.openslr.org/12) 的[固定子集](https://huggingface.co/datasets/sanchit-gandhi/librispeech_asr_dummy/tree/0ecd59e6c3eb60bae5e124ec827f60d5f8e2a2d1)，按 CC BY 4.0 标注。图片来自 [TF Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers)，抽样及署名方式见[图片说明](../../11_mini_multimodal_desk/README.md)。[视频清单](../../stage2/videos.json)记录各片段来源、作者、许可与摘要。自录材料另有独立入口。",
                  "W08 的调度模拟固定 120 个请求，每隔 110 ms 到达一个。假设预填充耗时为 5 加输入长度除以 100 毫秒，解码每步为 12 加活跃请求数乘以 0.8 毫秒。队列逐个处理预填充。固定批次全部结束后才能补充请求，连续批处理每步可补位。模型参数为假设值，模拟结果单独存表。"])
    (DEST/"README.md").write_text("\n\n".join(parts)+"\n",encoding="utf8",newline="\n")


def site(weeks):
    cards, nav = [], []
    for number,row in sorted(weeks.items(),key=lambda x:int(x[0])):
        n = int(number)
        nav.append(f'<a href="#w{n}">{n:02}</a>')
        parts = [f'<article id="w{n}"><header><small>W{n:02}</small><h2>{escape(row["title"])}</h2></header>',
                 f'<p class="lead">{escape(row["summary"])}</p>',f'<p>{escape(row["detail"])}</p>']
        if n==3:
            parts.append(Path(__file__).with_name("explorer.html").read_text(encoding="utf8"))
        if "figure" in row:
            label,src = row["figure"]
            assert (DEST/src).is_file()
            parts.append(f'<a href="{src}"><img src="{src}" loading="lazy" alt="{escape(label)}"></a>')
        parts.append('<footer>')
        for file in row["files"]:
            assert (DEST/file).is_file()
            parts.append(f'<a href="{file}">{Path(file).name} ↗</a>')
        parts.append(f'<a href="../../{directory(n).name}/README.md">本周说明 ↗</a></footer></article>')
        cards.append("".join(parts))
    with (DEST/"curves.csv").open(encoding="utf8") as f:
        curves = {}
        for r in csv.DictReader(f):
            key = "/".join(r[k] for k in ["mode","width","ratio","seed"])
            curves.setdefault(key,[]).append([round(float(r[k]),5) for k in ("val_loss","train_loss")])
    if "3" in weeks:
        for width in (320,512,640):
            for ratio in (25,50,75):
                for seed in (1337,2026,3407):
                    assert len(curves[f"curve/{width}/{ratio}/{seed}"])==60
    template = Path(__file__).with_name("page.html").read_text(encoding="utf8")
    if (DEST/"timing.csv").is_file():
        template = template.replace('<a href="#top">','<a href="timing.csv">运行时间表</a>　<a href="#top">')
    output = template.replace("@nav","".join(nav)).replace("@cards","\n".join(cards))
    output = output.replace("@atlas",next(ROOT.glob("LLM_Atlas*.html")).name).replace("@curves",json.dumps(curves,separators=(",",":")))
    (DEST/"index.html").write_text(output,encoding="utf8",newline="\n")


if __name__=="__main__":
    rows = read(DEST/"weeks.json")
    markdown(rows)
    site(rows)
    atlas(rows)
