"""Group curves and held-out changes in distance error, from the audited tables."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent/"results"
ROOT = R.parents[1]
INK, TEAL, RUST, BLUE = "#182e44","#007c76","#bd482d","#435d9f"
GROUPS = ("V1","PoSub","CA1")
COLORS = (BLUE,RUST,TEAL)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
    "axes.labelcolor":INK,"axes.edgecolor":"#bac8d2","axes.titleweight":"bold",
    "axes.spines.right":False,"axes.spines.top":False,"xtick.color":INK,"ytick.color":INK})


def draw():
    meta = json.loads((ROOT/"shared_timescales/results/components.json").read_bytes())
    acf = {r["id"]:np.array(r["gamma"])*r["bins"]/(r["bins"]-1)
           for r in json.loads((ROOT/"off_memory/results/off.json").read_bytes())}
    with (R/"scores.csv").open() as f:
        scores = {(r["order"],r["state"],r["model"]):r for r in csv.DictReader(f) if r["k"]=="2"}
    fig,axes = plt.subplots(2,2,figsize=(13.5,9.2))
    fig.subplots_adjust(top=.795,left=.106,right=.97,bottom=.10,hspace=.54,wspace=.24)
    fig.text(.05,.942,"Can a regional NREM profile predict sleep in other animals?",weight="bold",size=17)
    fig.text(.05,.899,"Calibration uses two sessions or mice.   Neither contributes to the test set.   Averages give each region equal weight.")
    lag = 40*np.arange(1,11)
    for j,state in enumerate(("NREM","REM")):
        ax = axes[0,j]
        for g,c,marker in zip(GROUPS,COLORS,("o","^","s")):
            v = np.array([acf[r["id"]] for r in meta if r["region"]==g and r["state"]==state])
            mean = v.mean(0)
            se = v.std(0,ddof=1)/np.sqrt(len(v))
            ax.fill_between(lag,mean-se,mean+se,color=c,alpha=.12,lw=0)
            ax.plot(lag,mean,marker+"-",ms=4.3,color=c,lw=1.9,label=f"{g}  ({len(v)})")
        ax.set(xlabel="Lag  (ms)",ylim=(-.075,.65),xticks=lag)
        ax.set_title("AB"[j]+f"    Observed {state} curves",loc="left",pad=10)
        ax.axhline(0,color="#8e9ead",lw=.75)
        ax.grid(axis="y",color="#e0e8ed",lw=.6)
    axes[0,0].set_ylabel("Population correlation")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.096,.878),
               ncol=3,frameon=False)
    fig.text(.588,.85,"Shading shows one standard error across recordings.",size=9)
    opts = [("NREM","nrem"),("REM","nrem"),("REM","rem")]
    for j,p in enumerate(("5","10")):
        ax = axes[1,j]
        for h,(g,c,symbol) in enumerate(zip((*GROUPS,"mae"),(*COLORS,INK),("o","^","s","D"))):
            gains = [100*(1-float(scores[p,t,m][g])/float(scores[p,t,"base"][g])) for t,m in opts]
            ax.scatter(gains,np.arange(3)[::-1]+(.18-.12*h),s=40,marker=symbol,color=c,zorder=3,
                       label=g if g!="mae" else "Equal mean")
        ax.set_yticks([2,1,0],["NREM → NREM","NREM → REM","REM → REM"])
        ax.set_ylim(-.46,2.46)
        ax.set_title("CD"[j]+f"    Reduction in AR({p}) distance error",loc="left",pad=10)
        ax.set_xlabel("Change vs. no calibration  (%)      better →")
        ax.axvline(0,color="#8595a0",lw=1)
        ax.axvline(5,color="#8292a0",lw=.9,ls="--")
        ax.grid(axis="x",color="#e0e8ed",lw=.65)
        ax.margins(x=.13)
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc="center left",bbox_to_anchor=(.098,.455),
               ncol=4,frameon=False,fontsize=9)
    fig.text(.588,.45,"Dashed line marks the 5% target.   Arrow labels show calibration → test.",size=9)
    fig.savefig(R.parent/"calibration.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    draw()
