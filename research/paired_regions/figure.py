"""Rebuild the report figure from matched animal summaries."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent/"results"
INK, TEAL, RED = "#183145", "#007b79", "#b74221"
PAIRS = ["DG-CA3","hpc-ls","PoSub-ADN","CA1-BLA"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
    "axes.labelcolor":INK,"axes.edgecolor":"#c5cfd5","axes.titleweight":"bold",
    "axes.spines.right":False,"axes.spines.top":False,"xtick.color":INK,"ytick.color":INK})

def draw():
    ef = pd.read_csv(R/"effects.csv").query("model=='matched'")
    scores = pd.read_csv(R/"scores.csv").query("task=='sleep'").set_index(["pair","model"])
    fig, ax = plt.subplots(3,4,figsize=(14.2,9.3),gridspec_kw={"height_ratios":[1,1,.85]})
    fig.subplots_adjust(top=.8,left=.08,right=.977,bottom=.09,hspace=.46,wspace=.28)
    fig.text(.05,.941,"Regional contrasts in simultaneous sleep recordings",fontsize=18,weight="bold")
    fig.text(.05,.898,"Both regions use the same time windows and matched unit counts.  Each thin line represents one animal.")
    for x,label in [(.08,"NEW RECORDINGS"),(.545,"EARLIER COHORTS   /   INDEPENDENT OF CALIBRATION")]:
        fig.text(x,.855,label,color="#48657b",fontsize=10,weight="bold")
    t = np.arange(40,401,40)
    for j,pair in enumerate(PAIRS):
        e = ef[ef.pair==pair]
        for i,term,color,name in [(0,"stable",TEAL,"Mean regional gap"),(1,"interaction",RED,"Change in gap")]:
            b = ax[i,j]
            x = e.loc[e.term==term,["rho"+str(v) for v in t]].to_numpy()
            b.axhline(0,lw=.8,color="#82919f",ls="--")
            b.plot(t,x.T,color=color,alpha=.27,lw=1)
            b.plot(t,x.mean(0),color=color,lw=2.4,marker="o",ms=4)
            b.set(xticks=[40,120,200,280,360],xlim=(27,413))
            if not j:
                b.set_ylabel(name+" in ρ")
            if not i:
                b.set_title(pair.replace("hpc-ls","HPC-LS").replace("-"," − ")+f"   (n = {len(x)})",size=12,pad=9)
            else:
                b.set_xlabel("Lag (ms)",labelpad=1)
        b = ax[2,j]
        z = scores.loc[pair].loc[["shared","stable","interaction"]]
        for col,dx,c in [("d5",-.16,"#496a99"),("d10",.16,"#d39231")]:
            b.bar(np.arange(3)+dx,z[col],width=.3,color=c)
        b.set(xticks=np.arange(3),xticklabels=["Shared","+ Region","+ State\ninteraction"])
        b.tick_params(axis="x",labelsize=9)
        if not j:
            b.set_ylabel("Test MAE (bits/s)")
    for row in ax[:2]:
        limit = max(max(abs(y) for y in b.get_ylim()) for b in row)
        for b in row:
            b.set_ylim(-limit,limit)
    for b in ax[2]:
        b.set_ylim(0,max(a.get_ylim()[1] for a in ax[2]))
    fig.legend([Line2D([0],[0],lw=7,color=c) for c in ("#496a99","#d39231")],
               ["AR(5)","AR(10)"],frameon=False,loc="lower center",bbox_to_anchor=(.5,.002),ncol=2)
    fig.savefig(R.parent/"pairs.png",dpi=156)

if __name__ == "__main__":
    draw()
