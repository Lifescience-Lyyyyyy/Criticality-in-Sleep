"""Draw paired spectral summaries and distance attributions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent/"results"
DAYS = ("first","repeat")
INK, BLUE, TERRA = "#16354a","#007f7e","#bc512a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,
    "axes.labelcolor":INK,"axes.edgecolor":"#bdcbd1","axes.titleweight":"bold",
    "axes.spines.right":False,"axes.spines.top":False,"xtick.color":INK,"ytick.color":INK})


def draw():
    s = pd.read_csv(R/"spectral_means.csv").set_index(["day","area","state"])
    e = pd.read_csv(R/"effects.csv").query("target=='D'")
    c = pd.read_csv(R/"controls.csv").set_index(["day","metric","control"])
    fig, axes = plt.subplots(2,2,figsize=(13.4,9),gridspec_kw={"height_ratios":[1,1.17]})
    fig.subplots_adjust(left=.112,right=.973,top=.82,bottom=.105,hspace=.5,wspace=.31)
    fig.text(.042,.946,"What changes between DG and CA3 during sleep?",fontsize=18,weight="bold")
    fig.text(.042,.905,"Seven mice, two recording dates per mouse.  Positive contributions increase the DG − CA3 gap in REM relative to NREM.")
    for j,(metric,title) in enumerate([("theta","A    Rhythmic excess   /   5–10 Hz"),("slow","B    Slow excess   /   below 4 Hz")]):
        b = axes[0,j]
        b.set_title(title,loc="left",pad=12)
        for a,col in zip(["DG","CA3"],[BLUE,TERRA]):
            for i,day in enumerate(DAYS):
                pos = np.array([0,1])+i*1.8
                y = [100*s.loc[(day,a,z),metric] for z in ("NREM","REM")]
                b.plot(pos,y,marker="o" if a=="DG" else "s",lw=2.4,ms=7,color=col,label=a if i==0 else None)
        b.set(xticks=[0,1,1.8,2.8],xticklabels=["NREM","REM","NREM","REM"],xlim=(-.24,3.04),ylim=(0,30))
        b.axvline(1.4,color="#d1dde1",lw=1)
        b.set_ylabel("Population variance (%)")
        for x,day in [(.5,"Primary"),(2.3,"Other date")]:
            b.text(x,-5.8,day,ha="center",size=10,color="#556979")
        if not j:
            b.legend(frameon=False,loc="upper left",ncol=2)
    b = axes[1,0]
    b.set_title("C    Contribution to the interaction",loc="left",pad=13)
    terms = ["theta","slow","alignment","residual","total"]
    b.axvline(0,color="#758c9a",lw=1)
    for i,day in enumerate(DAYS):
        q = e[(e.day==day)&(e.metric=="AR5")]
        col = ["#274d83","#c48a25"][i]
        for j,term in enumerate(terms):
            y = j+(i-.5)*.34
            b.scatter(q[term],y+np.linspace(-.084,.084,len(q)),s=21,c=col,alpha=.36,edgecolors="none")
            b.scatter(q[term].mean(),y,marker="D",s=58,c=col,edgecolors="white",linewidths=.65,zorder=4,
                      label=["Primary","Other date"][i] if not j else None)
    b.set(yticks=range(5),yticklabels=["Rhythm","Slow power","Alignment","Remainder","Total"],
          xlabel="AR(5) contribution (bits/s)",ylim=(4.55,-.55))
    b.axhline(3.5,lw=.8,c="#cbd8df")
    b.legend(loc="lower center",bbox_to_anchor=(.5,-.38),ncol=2,frameon=False)
    b = axes[1,1]
    b.set_title("D    Interaction after each intervention",loc="left",pad=13)
    keys = ["noncircular","no_theta","no_slow","no_alignment","no_coherent"]
    b.axvline(0,color="#758c9a",lw=1)
    for i,day in enumerate(DAYS):
        for k,metric in enumerate(["AR5","AR10"]):
            col = ["#274d83","#c48a25"][i]
            y = np.arange(5)+(i-.5)*.34
            values = [c.loc[(day,metric,key),"after"] if j else e[(e.metric==metric)&(e.day==day)].total.mean() for j,key in enumerate(keys)]
            b.scatter(values,y+(k-.5)*.13,c=col,s=50,marker=["o","^"][k],edgecolors="white",lw=.55,
                      label=metric if not i else None)
    b.set(yticks=range(5),yticklabels=["All present","No rhythm","No slow excess","No alignment","Less coherence"],
          xlabel="Remaining interaction (bits/s)",ylim=(4.55,-.55))
    b.legend(loc="lower center",bbox_to_anchor=(.5,-.38),ncol=2,frameon=False)
    fig.savefig(R.parent/"mechanisms.png",dpi=160,bbox_inches="tight",pad_inches=.22)


def centering():
    indiv = pd.read_csv(R/"centered_animals.csv",dtype={"mask":str}).query("order==5")
    means = pd.read_csv(R/"four_summary.csv").query("model=='joint' and target=='D'")
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    fig.subplots_adjust(left=.075,right=.98,top=.75,bottom=.22,wspace=.42)
    fig.text(.04,.934,"Differences between 20-second blocks matter",size=18,weight="bold")
    fig.text(.04,.865,"The same seven animals contribute on both dates.  All distances refer to the change in the DG − CA3 gap from NREM to REM.")
    left,right = axes
    left.set_title("A    Subtract each block mean",loc="left",pad=12)
    right.set_title("B    Joint allocation of four factors",loc="left",pad=12)
    terms = ["theta","slow","alignment","between","residual"]
    for i,day in enumerate(DAYS):
        color = ["#274d83","#c48a25"][i]
        q = indiv[(indiv.day==day)&(indiv["mask"]=="111")]
        x = np.array([0,1])+1.8*i
        a = q[["before","after"]].to_numpy()
        left.plot(x,a.T,alpha=.32,lw=1.3,color=color)
        left.plot(x,a.mean(0),marker="o",lw=2.8,color=color)
        left.text(.5+1.8*i,-.215,["Primary","Other date"][i],ha="center",transform=left.get_xaxis_transform(),color=color)
        for k,p in enumerate([5,10]):
            h = means[(means.day==day)&(means.order==p)].iloc[0]
            y = np.arange(len(terms)) + (i-.5)*.36 + (k-.5)*.14
            vals = h[terms].to_numpy(float)
            right.hlines(y,0,vals,color=color,alpha=.42)
            right.scatter(vals,y,c=color,s=52,marker=["o","^"][k],edgecolors="white",lw=.6,
                          label=["Primary","Other date"][i]+f" AR({p})",zorder=4)
    left.axhline(0,color="#8794a1",lw=.9,ls="--")
    left.set(xticks=[0,1,1.8,2.8],xticklabels=["Full","Centered"]*2,ylabel="AR(5) interaction (bits/s)",xlim=(-.23,3.03))
    right.axvline(0,color="#8794a1",lw=1)
    right.set(yticks=range(5),yticklabels=["Rhythm","Slow power","Alignment","Block means","Remainder"],
              ylim=(4.55,-.55),xlabel="Mean contribution (bits/s)")
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,frameon=False,fontsize=9)
    fig.savefig(R.parent/"block_means.png",dpi=160,bbox_inches="tight",pad_inches=.23)


if __name__=="__main__":
    draw()
    centering()
