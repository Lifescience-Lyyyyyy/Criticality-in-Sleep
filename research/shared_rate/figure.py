"""Animal summaries. Thin lines are mice, thick lines are equally weighted means."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

A=Path(__file__).parent
R=A/"results"
ink,blue,orange,green,ash="#17364a","#175b98","#be5718","#00786c","#738592"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.edgecolor":"#bfd0d8","axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":ink,"ytick.color":ink})


def frame(title,subtitle,titles):
    f,ax=plt.subplots(1,3,figsize=(13.8,4.9))
    f.subplots_adjust(left=.06,right=.98,top=.73,bottom=.23,wspace=.32)
    f.text(.025,.92,title,fontsize=16,weight="bold")
    f.text(.025,.848,subtitle,fontsize=10)
    for v,t in zip(ax,titles):
        v.set_title(t,loc="left",pad=10)
        v.axhline(0,color=ash,lw=.8,ls="--")
    return f,ax


def connect(ax,arr,labels,ylabel,colors=(blue,orange),heavy=True):
    for i,(q,c) in enumerate(zip(arr,colors)):
        x=np.arange(len(labels))+(i-(len(arr)-1)/2)*.16
        ax.plot(x,q.T,marker="o",ms=4,lw=1 if heavy else 2,alpha=.38 if heavy else .9,color=c)
        if heavy:ax.plot(x,q.mean(0),marker="o",ms=6,lw=2.6,color=c)
    ax.set(xticks=np.arange(len(labels)),xticklabels=labels,ylabel=ylabel,xlim=(-.34,len(labels)-.66))


def draw(f,name,colors,names):
    line=[Line2D([],[],color=c,lw=2,marker="o",ms=5) for c in colors]
    f.legend(line,names,loc="lower center",ncol=len(names),frameon=False,bbox_to_anchor=(.5,.008))
    f.savefig(A/(name+".png"),dpi=160,bbox_inches="tight",pad_inches=.18)


def ca():
    f,(a,b,c)=frame("CA3    /    Past CA1 activity accounts for a small part of the history gain",
        "NREM, 56 sessions. Thin lines are mice, thick lines are means. All models use only past activity. The last panel scores the last 2 s of each block.",
        ["A    CA3 gain from 2–10 s ago","B    Aligned vs mismatched CA1","C    Which past interval helps?"])
    t=pd.read_csv(R/"lag_animals.csv").query("ref=='CA1'").set_index(["cohort","animal","mode"]).left.unstack()
    x=pd.read_csv(R/"extra_animals.csv").query("mode=='main'").set_index(["cohort","animal"])
    u=pd.read_csv(R/"lag_animals.csv").query("ref=='CA1' and mode=='main'").set_index(["cohort","animal"])
    t=t.join(x[["after_peer"]]).join(u[["own"]])
    v=pd.read_csv(R/"time_animals.csv").query("source=='own'")
    def group(d,k):return [g[k].values for _,g in d.groupby("cohort")]
    connect(a,group(t,["own","main","after_peer"]),["CA3\nonly","+ CA1","+ CA1 &\nother CA3"],"Prediction gain (pp)")
    connect(b,group(t,["offset","main"]),["Mismatched","Aligned"],"Remaining gain (pp)")
    connect(c,group(v,["near","far","both"]),["2–10 s","10–18 s","Both"],"Gain with CA1 controlled (pp)")
    draw(f,"memory",[blue,orange],["001695  (4 mice)","001880  (8 mice)"])


def dg():
    f,(a,b,c)=frame("DG    /    Rate suppression and long silences are distinct measurements",
        "A and B show independent cortical firing troughs. C uses paired DG and CA3 in a separate NREM cohort. A long silence exceeds 400 ms.",
        ["A    NREM  /  RSC troughs","B    Unstaged  /  DG silence","C    NREM  /  DG rate boundaries"])
    v=pd.read_csv(R/"locked_animals.csv")
    d=pd.read_csv(R/"bridge_animals.csv").query("term=='adjusted'")
    connect(a,[100*(v[v.area=="RSC"][["CA1_ratio","CA3_ratio"]].values-1)],["CA1","CA3"],"Firing vs time controls (%)",[blue])
    p=v[v.area=="cortex"]
    connect(b,[p[["raw","adjusted"]].values],["Observed","Rate-adjusted"],"Occupancy difference (pp)",[orange],False)
    for k,x in zip(p.animal,p.adjusted):
        b.text(1.05,x,k[-3:],color=orange,va="center",size=9)
    b.set_ylim(-.37,.39)
    connect(c,[d[["actual","pred","residual"]].values],["Observed","Predicted\nby CA3","Residual"],"Rate-adjusted difference (pp)",[green])
    draw(f,"alignment",[blue,orange,green],["RSC, CA1 & CA3  (4 mice)","Cortex & DG  (2 mice)","DG & CA3  (7 mice)"])


if __name__=="__main__":
    ca()
    dg()
