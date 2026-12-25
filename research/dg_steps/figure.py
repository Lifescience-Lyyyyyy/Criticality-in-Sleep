"""Animal-level figures from verified tables, no refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A = Path(__file__).parent
R = A/"results"
INK,BLUE,GOLD,GREEN,GREY = "#17364a","#175b98","#c35918","#00786c","#718494"
plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,"axes.titleweight":"bold",
                     "axes.edgecolor":"#bfd0d8","axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":INK,"ytick.color":INK})


def axes3(title,caption,panels):
    f,ax=plt.subplots(1,3,figsize=(13.6,4.7))
    f.subplots_adjust(left=.067,right=.98,top=.715,bottom=.235,wspace=.35)
    f.text(.04,.918,title,fontsize=16,weight="bold")
    f.text(.04,.843,caption,fontsize=10)
    for b,t in zip(ax,panels):
        b.set_title(t,loc="left",pad=12)
        b.axhline(0,color=GREY,lw=.8,ls="--")
    return f,ax


def paired(ax,d,labels,ylabel):
    for j,(group,color) in enumerate([(0,BLUE),(1,GOLD)]):
        q=d[group]
        x=np.arange(q.shape[1])+(j-.5)*.16
        ax.plot(x,q.T,lw=.85,color=color,alpha=.32,marker="o",ms=3)
        ax.plot(x,q.mean(0),lw=2.5,color=color,marker="o",ms=6)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel=ylabel,xlim=(-.37,len(labels)-.63))


def legend(fig,names):
    h=[Line2D([],[],color=c,lw=2.6,marker="o",ms=5) for c in (BLUE,GOLD)]
    fig.legend(h,names,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.002))


def dg():
    s=pd.read_csv(R/"sensitivity.csv")
    a=s[s.scope=="all"].groupby("animal").mean(numeric_only=True)
    groups=pd.read_csv(R/"dg_animals.csv").query("direction=='both'").set_index("animal")["sample"]
    f,(b,c,d)=axes3("DG    /    Short and long silences change in opposite directions",
        "Low minus high firing side of a rate change during NREM.  Each thin line is one mouse.  Heavy marks show group means.",
        ["A    Silence after rate controls","B    Relative slow-wave power","C    Absolute power by band"])
    sets=[a.loc[groups[groups==group].index] for group in ("original","new")]
    paired(b,[q[["strict","relaxed","long"]].values for q in sets],
           ["OFF\n80–400 ms","Relaxed\n80–400 ms","Long\n>400 ms"],"Occupancy change (pp)")
    for j,(q,col) in enumerate(zip(sets,[BLUE,GOLD])):
        bxs=np.linspace(j-.12,j+.12,len(q))
        c.scatter(bxs,q.delta,s=26,color=col,alpha=.65)
        c.hlines(q.delta.mean(),j-.22,j+.22,color=col,lw=3)
    c.set(xticks=[0,1],xticklabels=["Original","New"],xlim=(-.55,1.55),ylabel="0.5–4 Hz share change (pp)")
    paired(d,[q[["logdelta","loghigher"]].values for q in sets],["0.5–4 Hz","4–30 Hz"],"Log power change")
    legend(f,["Original mice (7)","Additional mice (7)"])
    f.savefig(A/"dg.png",dpi=160,bbox_inches="tight",pad_inches=.2)


def ca3():
    d=pd.read_csv(R/"ca_animals.csv")
    r=pd.read_csv(R/"control_animals.csv")
    sets=["mouse1695","mouse1880"]
    f,(a,b,c)=axes3("CA3    /    Older firing history improves prediction in both external cohorts",
           "Each point or thin line is a mouse.  The models use fixed weights learned from seven other mice.  Gains are percentage points.",
           ["A    Older history gain","B    Does temporal order matter?", "C    Same-session comparison"])
    v=d[d["mode"]=="main"]
    for i,(name,col) in enumerate(zip(sets,[BLUE,GOLD])):
        g=v[v.cohort==name].older.to_numpy()*100
        a.scatter(np.linspace(i-.13,i+.13,len(g)),g,color=col,s=35,alpha=.75)
        a.hlines(g.mean(),i-.22,i+.22,color=col,lw=3)
    a.set(xticks=[0,1],xticklabels=["001695","001880"],xlim=(-.55,1.55),ylabel="Gain over recent history (pp)")
    q=[r[r.cohort==name] for name in sets]
    paired(b,[t[["ordered","reverse","trained_mean"]].values*100 for t in q],
           ["Original","Reversed","Mean only"],"Prediction gain (pp)")
    paired(c,[t[["ca3","ca1"]].values*100 for t in q],["CA3","CA1"],"Prediction gain (pp)")
    legend(f,["DANDI 001695 (4 mice)","DANDI 001880 (8 mice)"])
    f.savefig(A/"ca3.png",dpi=160,bbox_inches="tight",pad_inches=.2)


if __name__=="__main__":
    dg()
    ca3()
