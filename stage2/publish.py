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
    output = template.replace("@nav","".join(nav)).replace("@cards","\n".join(cards))
    output = output.replace("@atlas",next(ROOT.glob("LLM_Atlas*.html")).name).replace("@curves",json.dumps(curves,separators=(",",":")))
    (DEST/"index.html").write_text(output,encoding="utf8",newline="\n")


if __name__=="__main__":
    rows = read(DEST/"weeks.json")
    site(rows)
    atlas(rows)
