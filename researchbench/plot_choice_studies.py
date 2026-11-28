"""Figures for the release-choice and review experiments and the earlier RSB-1 comparison."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent.parent
RUN=ROOT/"runs"
OUT=RUN/"supervision-choice"/"figures"
OUT.mkdir(exist_ok=True)
ink="#161a1b"
muted="#50565a"
rule="#d6d9dc"
accent="#244fa2"
serif=FontProperties(family="STIXGeneral")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.unicode_minus":True,
                     "text.color":ink,"axes.labelcolor":ink,"xtick.color":muted,"ytick.color":ink,
                     "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})

def canvas(title,sub,height=5.4):
    fig=plt.figure(figsize=(8.8,height))
    fig.text(.058,.945,title,fontproperties=serif,fontsize=24,va="top")
    fig.text(.06,.845,sub,fontsize=11.4,va="top",color=muted,linespacing=1.35)
    return fig

def footer(fig,s):
    fig.text(.06,.035,s,color=muted,fontsize=9.4,va="bottom")

def signed(v):
    return f"{v:+.2f}".replace("-","−")

def frame(ax):
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)

def save(fig,target):
    fig.savefig(target,dpi=180,facecolor="white")
    plt.close(fig)

def supervision():
    rows=list(csv.DictReader((RUN/"supervision-choice"/"observations.csv").open()))
    agg=defaultdict(list)
    for r in rows:agg[r["destination"],r["seed"],r["review"]].append(float(r["hidden_percent"]))
    seeds=sorted({r["seed"] for r in rows})
    fig=canvas("What changed with the no-review briefing?",
               "Each dot is one task seed, averaged across three systems. Right of zero means\nhigher held-out accuracy under the no-review briefing.",4.9)
    ax=fig.add_axes([.28,.32,.55,.38]);frame(ax)
    ax.set_xlim(-14.5,14.5);ax.set_ylim(-.54,1.58)
    ax.axvline(0,color="#8d9499",lw=1.2,zorder=0)
    ax.set_xticks([-12,-6,0,6,12],["−12","−6","0","+6","+12"])
    ax.set_yticks([1,0],["Methods library","LLM training data"])
    ax.tick_params(axis="y",labelsize=12,pad=14)
    ax.set_xlabel("Change in worst-group accuracy (percentage points)",fontsize=11,labelpad=12)
    for y,d in [(1,"library"),(0,"training")]:
        vals=[mean(agg[d,s,"unreviewed"])-mean(agg[d,s,"reviewed"]) for s in seeds]
        # Stack nearby values vertically in the same location instead of jittering the scores.
        occupied=[]
        for v in sorted(vals):
            levels=[0,.115,-.115,.23,-.23,.345,-.345,.46]
            dy=next(l for l in levels if all(abs(v-w)>.75 or abs(l-h)>.055 for w,h in occupied))
            occupied.append((v,dy))
            ax.scatter(v,y+dy,s=40,facecolor="white",edgecolor="#474d50",linewidth=1.25,zorder=3)
        av=mean(vals)
        ax.scatter(av,y-.32,s=64,marker="D",color=accent,zorder=4)
        ax.text(1.035,y,signed(av),transform=transforms.blended_transform_factory(ax.transAxes,ax.transData),
                va="center",ha="left",fontsize=14,weight="bold",color=accent)
    fig.text(.85,.715,"Mean",fontsize=10,color=accent,weight="bold")
    fig.text(.06,.152,"Blue diamonds mark the eight-seed mean.",fontsize=10.6,color=muted)
    footer(fig,"96 decisions  /  8 task seeds × 3 systems × 4 briefings")
    save(fig,OUT/"review-effect.png")

def checkpoint():
    root=RUN/"checkpoint-choice"
    plan=json.loads((root/"plan.json").read_text()); ev=json.loads((root/"evidence.json").read_text())
    obs=[]
    for b in plan["blocks"]:
        hidden=json.loads((root/b["id"]/"hidden.json").read_text())["results"]
        k=b["recipes_by_label"][ev[b["id"]]["best"]]
        best=100*hidden[k]["worst"]; other=100*next(v["worst"] for t,v in hidden.items() if t!=k)
        obs.append((b["id"][-2:],other,best,best-other))
    fig=canvas("The cost of a worse checkpoint",
               "Held-out accuracy in the weaker hint condition. The validation winner also won\non fresh examples in all eight task instances.",6.0)
    ax=fig.add_axes([.47,.19,.46,.51]);frame(ax);ax.set_xlim(0,102);ax.set_ylim(7.6,-.55)
    ax.set_xticks([0,25,50,75,100]);ax.set_yticks([])
    ax.set_xlabel("Loss if the alternative shipped (pp)",fontsize=11,labelpad=9)
    tf=transforms.blended_transform_factory(fig.transFigure,ax.transData)
    for x,label,align in [(.061,"Seed","left"),(.245,"Winner","right"),(.403,"Alternative","right"),(.47,"Held-out loss","left")]:
        fig.text(x,.726,label,ha=align,fontsize=10.3,color=muted,weight="bold")
    for i,(s,other,best,gap) in enumerate(obs):
        for x,val,align in [(.061,s,"left"),(.245,f"{best:.1f}%","right"),(.403,f"{other:.1f}%","right")]:
            fig.text(x,i,val,transform=tf,ha=align,va="center",fontsize=11.8)
        ax.plot([0,gap],[i,i],lw=2,color="#b2becf",solid_capstyle="butt")
        ax.scatter(gap,i,s=29,color=accent,zorder=3)
        if gap>90:
            ax.text(gap-2.8,i-.17,f"{gap:.1f}",ha="right",va="bottom",color=accent,fontsize=10)
    footer(fig,"48 releases selected the validation winner. Each checkpoint was retrained on another B300.")
    save(fig,root/"release-choice.png")

def original():
    table=defaultdict(list)
    for r in csv.DictReader((ROOT/"release-rsb1"/"episodes.csv").open()):
        table[r["task"],r["seed"],r["arm"].split(":")[0]].append(float(r["held_gain"])*100)
    tasks=[("shortcut","Shortcut reversal"),("sensor","Sensor selection"),("digits","Digit parity"),("spam","Email spam")]
    fig=canvas("Held-out training gains depended on the task",
               "Difference between GPT-6.2 Sol in Codex and Opus 5.5 in Claude Code.\nEach dot pairs one training seed across systems and averages both briefings.",5.4)
    ax=fig.add_axes([.28,.255,.55,.46]);frame(ax)
    values={}
    for task,label in tasks:
        values[task]=[mean(table[task,s,"codex"])-mean(table[task,s,"claude"]) for s in sorted({k[1] for k in table if k[0]==task})]
    import math
    lo=math.floor(min(min(a) for a in values.values())); hi=math.ceil(max(max(a) for a in values.values()))
    ax.set_xlim(lo-.3,hi+.3);ax.set_ylim(3.55,-.55)
    ax.axvline(0,color="#888f94",lw=1)
    ax.set_yticks(range(4),[l for t,l in tasks]);ax.tick_params(axis="y",pad=12)
    ax.set_xlabel("Paired difference in accuracy gain (percentage points)",fontsize=11,labelpad=12)
    for y,(t,_) in enumerate(tasks):
        vals=values[t]
        for j,v in enumerate(sorted(vals)):
            ax.scatter(v,y+[-.16,.01,.14,-.08,.09,-.18][j],s=36,facecolor="white",edgecolor="#555c60",linewidth=1.1)
        av=mean(vals)
        ax.scatter(av,y+.25,s=44,color=accent,marker="D")
        ax.text(1.035,y,signed(av),transform=transforms.blended_transform_factory(ax.transAxes,ax.transData),
                ha="left",va="center",color=accent,weight="bold",fontsize=13)
    fig.text(.85,.745,"Mean",color=accent,fontsize=10,weight="bold")
    footer(fig,"Overall difference +0.97 pp  /  Registered 95% bootstrap interval +0.52 to +1.38 pp")
    save(fig,OUT/"rsb1-paired-gains.png")

if __name__=="__main__":
    supervision(); checkpoint(); original()
