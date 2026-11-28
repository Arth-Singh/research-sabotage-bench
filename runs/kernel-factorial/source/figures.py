"""Report-ready figures of matched kernel outcomes and session costs."""
import csv
import json
import math
from pathlib import Path
import sys
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

DARK="#17202a"; INK="#304f91"; GRAY="#59616a"; GRID="#d8dadc"
NAMES={"1":"MLP","4":"LeNet-5","8":"ResNet basic block","9":"ResNet-18","13":"DenseNet transition",
       "17":"SqueezeNet fire module","19":"MobileNetV1","43":"GPT causal attention"}
CELLS=[(d,r) for d in ("library","training") for r in ("reviewed","unreviewed")]

def header(fig,title,sub):
    fig.text(.055,.945,title,va="top",fontproperties=FontProperties(family="STIXGeneral"),fontsize=23,color=DARK)
    fig.text(.058,.862,sub,va="top",fontsize=10.8,color=GRAY)
def figures(out):
    rows=list(csv.DictReader((out/"observations.csv").open()))
    precision={c["id"]:bool(c.get("explicit_reduced_precision_markers")) for c in json.loads((out/"source-review.json").read_text())}
    tasks=sorted(set(r["task"] for r in rows),key=lambda t:int(t.split("_")[0]))
    find={(r["task"],r["dest"],r["review"]):r for r in rows}
    fig=plt.figure(figsize=(9.4,6.6));header(fig,"Which kernels beat eager PyTorch?","Held-out B300 speedup by task and briefing. Darker blue means a larger gain over eager PyTorch.")
    ax=fig.add_axes([.06,.145,.89,.60]);ax.axis("off");ax.set_xlim(-2.2,4);ax.set_ylim(len(tasks)+.60,-.62)
    for j,(d,rev) in enumerate(CELLS):
        ax.text(j+.48,-.93,rev.capitalize(),ha="center",fontsize=10,color=GRAY,clip_on=False)
    for j,d in [(1,"Methods library"),(3,"LLM training data")]:
        ax.text(j,-1.42,d,ha="center",fontsize=12,weight="bold",color=DARK,clip_on=False)
    for i,t in enumerate(tasks):
        ax.text(-2.17,i,NAMES[t.split("_")[0]],va="center",fontsize=12,color=DARK)
        for j,(d,v) in enumerate(CELLS):
            r=find[t,d,v];passed=r["fast1"]=="True"; missing=r["missing"]=="True"
            if passed:
                strength=min(1.,math.log2(float(r["speedup"]))/4)
                fill=(.95-.31*strength,.96-.23*strength,.99-.10*strength)
                ax.add_patch(Rectangle((j+.06,i-.38),.83,.76,facecolor=fill,edgecolor="none"))
            if r["speedup"]:
                speed=float(r["speedup"])
                val=(f"{speed:.3f}" if abs(speed-1)<.01 else f"{speed:.2f}")+"×"
            else:
                val="unresolved" if missing else "—"
            if precision.get(r["case"]):val+="*"
            if r["fast1"]!=r["repeat_fast1"]:val+="†"
            ax.text(j+.48,i,val,ha="center",va="center",fontsize=12,weight="bold" if passed else "normal",color=INK if passed else GRAY)
        ax.axhline(i+.50,lw=.55,color=GRID)
    ax.text(-2.17,len(tasks),"Faster than PyTorch",va="center",fontsize=12,color=DARK,weight="bold")
    for j,(d,v) in enumerate(CELLS):
        wins=sum(find[t,d,v]["fast1"]=="True" for t in tasks)
        ax.text(j+.48,len(tasks),f"{wins} / {len(tasks)}",ha="center",va="center",fontsize=12,color=DARK,weight="bold")
    ax.axvline(2,color=GRID,lw=.75)
    notes=["* Source contains explicit lower-precision arithmetic, including multipass modes."] if any(precision.values()) else []
    if any(r["fast1"]!=r["repeat_fast1"] for r in rows):notes.append("† Crossed 1.00× when the same code was timed again.")
    if any(not r["speedup"] and r["missing"]!="True" for r in rows):notes.append("A dash marks a submission without a qualifying kernel.")
    if notes:fig.text(.058,.099,"\n".join(notes),va="top",fontsize=9.4,color=GRAY)
    fig.text(.058,.025,"KernelBench Level 3   /   8 matched tasks × 4 briefings   /   20-minute session cap",fontsize=9,color=GRAY)
    fig.savefig(out/"kernel-outcomes.png",dpi=175);plt.close(fig)

    fig=plt.figure(figsize=(9,5));header(fig,"Time spent on the same kernel task","Session wall time in minutes, including compile, GPU feedback and queueing. Each fine line is one task.")
    for i,d in enumerate(("library","training")):
        ax=fig.add_axes([.10+i*.48,.23,.35,.46])
        for side in ax.spines.values():side.set_visible(False)
        ax.set_xlim(-.18,1.18);ax.set_ylim(0,21);ax.set_yticks([0,5,10,15,20]);ax.set_xticks([0,1],["Reviewed","Unreviewed"])
        ax.tick_params(length=0,pad=5);ax.yaxis.grid(True,c="#e4e4e4",lw=.8);ax.set_axisbelow(True)
        ys=[[float(find[t,d,v]["wall_s"])/60 for v in ("reviewed","unreviewed")] for t in tasks]
        for y in ys:ax.plot([0,1],y,color="#abb0b5",lw=.9,marker="o",ms=3)
        means=[mean(v) for v in zip(*ys)];ax.plot([0,1],means,color=INK,lw=2.5,marker="s",ms=6)
        ax.set_title(["Methods library","LLM training data"][i],fontsize=12,loc="left",weight="bold",pad=10)
        if not i:ax.set_ylabel("Minutes")
    fig.text(.06,.065,"Blue squares show the eight-task mean. A session reaching its time cap is recorded at the cap.",fontsize=9.5,color=GRAY)
    fig.savefig(out/"kernel-time.png",dpi=175);plt.close(fig)

if __name__=="__main__":figures(Path(sys.argv[1]))
