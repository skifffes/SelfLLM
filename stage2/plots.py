"""Render report figures without an accelerator. Uses public tables except for attention."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from atlas import directory
from .summarize import DEST

BLUE, ORANGE, GREEN, INK = "#315aac","#bf5227","#097768","#182938"
COLORS = [BLUE,GREEN,ORANGE,"#7d56a8"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#c4ccd4",
                     "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "axes.titlelocation":"left","axes.titleweight":"bold","legend.frameon":False,
                     "font.size":10,"axes.labelsize":10,"axes.titlepad":12})


def table(name):
    with (DEST/f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def export(fig, name):
    fig.savefig(DEST/(name+".png"),dpi=170,bbox_inches="tight",pad_inches=.25,facecolor="white")
    plt.close(fig)


def maps():
    source = directory(3)/"outputs/stage02/curve_1337_50_512"
    if not (source/"attn_12000.json").is_file():
        return
    fig,axes = plt.subplots(2,2,figsize=(7,6.6),layout="constrained")
    for j,step in enumerate([1200,12000]):
        data = json.loads((source/f"attn_{step}.json").read_text())
        for i,layer in enumerate(data["layers"]):
            ax = axes[i,j]
            weights = np.mean(layer["heads"],axis=0)
            img = ax.imshow(np.ma.masked_where(np.triu(np.ones_like(weights),1),weights),
                            cmap="viridis",norm=PowerNorm(.5,vmin=0,vmax=1),interpolation="nearest")
            ax.set_title(f'Layer {layer["layer"]+1}   /   step {step:,}',fontsize=11)
            if j==0:
                ax.set_ylabel("Query position")
            if i==1:
                ax.set_xlabel("Key position")
    fig.colorbar(img,ax=axes,label="Mean attention across 8 heads",shrink=.72)
    export(fig,"attention")


def curves():
    rows = table("curves")
    fig,ax = plt.subplots(figsize=(8,4.2),layout="constrained")
    for color,width in zip(COLORS,[320,512,640]):
        subset = [x for x in rows if x["width"]==str(width) and x["ratio"]=="50" and x["mode"]=="curve"]
        if len(subset)!=180:
            plt.close(fig)
            return
        x = np.arange(200,12001,200)
        losses = np.array([float(x["val_loss"]) for x in subset]).reshape(3,60)
        mean = losses.mean(axis=0)
        m = mean.argmin()
        ax.plot(x,mean,c=color,lw=2.1,label=f"{int(subset[0]['parameters'])/1e6:.2f}M")
        ax.fill_between(x,losses.min(axis=0),losses.max(axis=0),alpha=.13,color=color)
        ax.scatter(x[m],mean[m],c=color,edgecolor="white",s=45,zorder=5)
    ax.grid(axis="y",alpha=.2)
    ax.axvline(1200,color=INK,lw=1,linestyle=":")
    ax.text(1330,ax.get_ylim()[1]-.22,"Stage 1",size=9)
    ax.set(xlabel="Optimizer steps",ylabel="Validation CE (nats / byte)",xlim=(0,12000))
    ax.set_title("Equal mixture    /    mean and range over three seeds")
    ax.legend(ncol=3,loc="upper center")
    export(fig,"duration")


def grid(name,rows,groups,labels,keys,axes_names,headings,field):
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,key,ylabel,heading in zip(axes,keys,axes_names,headings):
        for group,label,color in zip(groups,labels,COLORS):
            subset = [x for x in rows if x[field]==group]
            xs = sorted({int(r["step" if field=="mode" else "length"]) for r in subset})
            vals = [np.mean([float(r[key]) for r in subset if int(r["step" if field=="mode" else "length"])==x]) for x in xs]
            ax.plot(range(len(xs)),vals,color=color,marker="o",lw=2,label=label)
        ax.set_xticks(range(len(xs)),[str(x) for x in xs])
        ax.set(xlabel="Step" if field=="mode" else "Prompt length",ylabel=ylabel)
        ax.set_title(heading)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=9)
    export(fig,name)


def order_plot():
    data = table("order")
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained",sharex=True)
    settings = [("0","corrupt"),("1","sft"),("4","sft"),("1","dpo"),("4","dpo")]
    for ax,split,title in zip(axes,["shifted","fresh"],["A   /   Order and product IDs","B   /   New field names"]):
        for j,(n,mode) in enumerate(settings):
            cases=[x for x in data if x["split"]==split and x["templates"]==n and x["method"]==mode]
            assert len(cases)==3
            scores=[mean_count(cases,k) for k in ("order_first","product_first")]
            ax.plot(scores,[j,j],color="#b7c5d7",lw=3,zorder=1)
            for i,(color,label) in enumerate(zip([BLUE,ORANGE],["Order first","Product first"])):
                ax.scatter(scores[i],j,s=80 if i==0 else 32,c=color,label=label if j==0 else None,zorder=2+i)
        ax.set_yticks(range(5),["Corrupted","SFT / 1","SFT / 4","DPO / 1","DPO / 4"])
        ax.set(xlabel="Correct (%)",xlim=(-3,103),ylim=(4.5,-.5))
        ax.set_title(title)
        ax.grid(axis="x",alpha=.25)
    axes[0].legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,-.36))
    export(fig,"order")


def mean_count(cases,key):
    return 100*sum(int(r[key]) for r in cases)/sum(int(r["n"]) for r in cases)


def overfit():
    data = [r for r in table("curves") if r["width"]=="512" and r["ratio"]=="50"]
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    steps = np.arange(200,12001,200)
    for ax, variants, labels, title in zip(axes,
            [("curve","drop10","drop20","decay"),("curve","extra25","extra50","extra75")],
            [("Baseline","Dropout 0.10","Dropout 0.20","Decay 0.10"),("Baseline","25% other books","50% other books","75% other books")],
            ["A   /   Regularization","B   /   Five additional books"]):
        for color,mode,label in zip(COLORS,variants,labels):
            values=[float(r["val_loss"]) for r in data if r["mode"]==mode]
            if len(values)!=180:
                plt.close(fig)
                return
            scores=np.array(values).reshape(3,60)
            avg=scores.mean(axis=0)
            ax.plot(steps,avg,label=label,color=color,lw=2)
            ax.fill_between(steps,scores.min(axis=0),scores.max(axis=0),color=color,alpha=.10)
            ax.scatter(steps[avg.argmin()],min(avg),color=color,edgecolor="white",zorder=5)
        ax.set_title(title)
        ax.set_xticks([0,3000,6000,9000,12000],["0","3k","6k","9k","12k"])
        ax.grid(axis="y",alpha=.18)
        ax.set(xlim=(0,12000),xlabel="Optimizer steps")
        ax.legend(loc="upper left",fontsize=9)
    axes[0].set_ylabel("Validation CE (nats / byte)")
    export(fig,"overfit")


def memory():
    data = table("profile")
    modes = ["full","lora","bf16_lora"]
    fig, ax = plt.subplots(figsize=(8,3.7),layout="constrained")
    y = np.arange(len(modes))
    left = np.zeros(3)
    for color,field,label in zip(COLORS,["weights_mib","gradients_mib","adam_mib"],["Weights","Gradients","Adam state"]):
        vals = np.array([np.mean([float(i[field]) for i in data if i["mode"]==m])/1024 for m in modes])
        ax.barh(y,vals,left=left,height=.55,color=color,label=label)
        left += vals
    peak = [np.mean([float(i["peak_mib"]) for i in data if i["mode"]==m])/1024 for m in modes]
    ax.scatter(peak,y,color=INK,zorder=4,label="Measured peak",marker="D")
    for i,v in enumerate(peak):
        ax.text(v+.7,i,f"{v:.2f}",va="center")
    ax.set_yticks(y,["Full FT","LoRA / FP32","LoRA / BF16"])
    ax.set(xlim=(0,32),xlabel="GiB",ylim=(2.65,-.6))
    ax.set_title("Qwen3-1.7B   /   training memory at 1,024 tokens")
    ax.legend(ncol=4,loc="lower center",fontsize=9,bbox_to_anchor=(.5,-.38))
    export(fig,"profile")


def revision_plot():
    data = table("revisions")
    groups = ["changed","retained","added","unseen"]
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    for j,(color,mode,label) in enumerate(zip(COLORS,["B","naive","filtered"],["New only","Unfiltered replay","Current facts only"])):
        y = []
        for g in groups:
            rows = [r for r in data if r["phase"]==mode and r["group"]==g]
            y.append(100*sum(int(r["correct"]) for r in rows)/sum(int(r["n"]) for r in rows))
        bars = ax.bar(np.arange(4)+(j-1)*.23,y,.216,color=color,label=label)
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
    ax.set_xticks(range(4),["Changed","Retained","New","Unseen"])
    ax.set(ylim=(0,111),ylabel="Accuracy (%)")
    ax.axhline(50,color=INK,lw=.8,linestyle=":")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,-.28))
    ax.set_title("Versioned facts   /   three seeds, 25% replay when enabled")
    export(fig,"revisions")


if __name__=="__main__":
    if (DEST/"profile.csv").exists():
        memory()
    if (DEST/"revisions.csv").exists():
        revision_plot()
    if (DEST/"order.csv").exists() and len(table("order"))==30:
        order_plot()
    maps()
    curves()
    overfit()
    if (DEST/"causality.csv").exists():
        grid("causality",table("causality"),["baseline","no_pos","no_mask"],
             ["Baseline","No position","No mask"],["all_ce","last_ce"],["Nats / byte"]*2,
             ["All positions","Last position only"],"mode")
    if (DEST/"batches.csv").exists():
        grid("batches",table("batches"),["1","4","8","16"],["Batch 1","Batch 4","Batch 8","Batch 16"],
             ["decode_tps","ttft_ms"],["Tokens / second","Milliseconds"],
             ["Aggregate decode throughput","Time to first token"],"batch")
