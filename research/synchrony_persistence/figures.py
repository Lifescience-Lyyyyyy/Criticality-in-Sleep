"""Publication figures generated from the audited numeric tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from analyse_st import HERE,R,B,T,STATES,REGIONS,MODELS


def read(name):
    with (R/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


INK,SEA,RUST,BLUE,GOLD="#132d42","#007b75","#b84229","#465e9b","#af721a"
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK,"axes.titleweight":"bold",
    "axes.titlepad":12,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bdccd3"})
colors=[BLUE,RUST,SEA]


def experiments():
    grid=[r for r in read("grid") if r["order"]=="5"]
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.3,8.3))
    fig.subplots_adjust(left=.095,right=.975,top=.80,bottom=.10,wspace=.30,hspace=.60)
    fig.text(.057,.943,"Two ways to change the population distance",weight="bold",size=17)
    fig.text(.057,.896,"A–B   64 simulated cells, 40 ms bins.      C–D   Same recorded cells before and after independent circular shifts.      AR(5).")
    x=np.array([float(r["mean"]) for r in grid]).reshape(4,4)
    a.imshow(x,cmap=LinearSegmentedColormap.from_list("depth",["#e7f5f2","#55b5a9","#006c70",INK]),aspect="auto")
    for i,j in np.ndindex(x.shape):
        a.text(j,i,f"{x[i,j]:.2f}",ha="center",va="center",color="white" if x[i,j]>1.8 else INK,weight="bold")
    a.set_xticks(range(4),T)
    a.set_yticks(range(4),B)
    a.set(xlabel="Persistence  (ms)",ylabel="Cells sharing one signal")
    a.set_title("A    Simulated distance  (bits/s)",loc="left")
    for i,(tau,col) in enumerate(zip(T,[INK,BLUE,SEA,GOLD])):
        vals=[r for r in grid if int(r["tau"])==tau]
        b.plot(range(4),[float(r["exact"]) for r in vals],"-o",color=col,label=f"{tau} ms")
        b.plot(range(4),[float(r["matched"]) for r in vals],"--",color=col,alpha=.70)
    b.set_xticks(range(4),B)
    b.set(xlabel="Cells sharing one signal",ylabel="Analytic distance  (bits/s)")
    b.legend(ncol=2,fontsize=8.5,loc="lower left",frameon=False)
    b.set_ylim(-.32,3.3)
    b.set_title("B    Dashed lines hold Fano fixed",loc="left")
    summary=[r for r in read("alignment_summary") if r["order"]=="5"]
    for j,(state,col) in enumerate(zip(STATES,colors)):
        v=[next(r for r in summary if r["state"]==state and r["region"]==g) for g in REGIONS]
        at=np.arange(3)+(j-1)*.23
        c.bar(at,[float(r["share"]) for r in v],width=.22,label=state,color=col)
        m,l,h=(np.array([float(r[k]) for r in v]) for k in ("mean","low","high"))
        d.errorbar(at,m,[m-l,h-m],fmt="o",capsize=3,label=state,color=col)
    for ax in (c,d):
        ax.set_xticks(range(3),["V1  (13)","PoSub  (11)","CA1  (6)"])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dee7ec",lw=.65)
        ax.axhline(0,color=INK,lw=.75)
    c.set_ylim(0,1.06)
    c.set_ylabel("Fraction of total count variance")
    c.legend(loc="upper center",ncol=3,frameon=False,fontsize=9)
    c.set_title("C    Variance lost by breaking alignment",loc="left")
    d.set_ylabel("Separate − joint shift  (bits/s)")
    d.set_title("D    Distance change and 95% intervals",loc="left")
    fig.savefig(HERE/"experiment.png",dpi=185)
    plt.close(fig)


def validation():
    data=[r for r in read("predictions") if r["order"]=="5"]
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.6),sharey="row")
    fig.subplots_adjust(top=.78,left=.085,right=.975,bottom=.095,hspace=.33,wspace=.18)
    fig.text(.065,.94,"Can the same dynamics account for three states?",size=17,weight="bold")
    fig.text(.065,.89,"Group means   /   AR(5), 40 ms.   Each prediction excludes one entire session or animal, or all records of the target region.",size=10)
    labels=[("single","loo","observed","Recorded",INK,"o-"),
            ("single","loo","predicted","Single decay",RUST,"^-"),
            ("mixture","loo","predicted","Two components",SEA,"s-"),
            ("mixture","external","predicted","Two components, region held out",BLUE,"s--")]
    for j,g in enumerate(REGIONS):
        for i in range(2):
            ax=axes[i,j]
            for model,mode,key,name,color,style in labels:
                y=[]
                for s in STATES:
                    group=[r for r in data if (r["region"],r["state"],r["model"],r["mode"])==(g,s,model,mode)]
                    k=key if not i else ("rho200_obs" if key=="observed" else "rho200_pred")
                    y.append(np.mean([float(r[k]) for r in group]))
                ax.plot(range(3),y,style,label=name,color=color,lw=2 if key=="observed" else 1.4,ms=5)
            ax.set_xticks(range(3),STATES)
            ax.margins(x=.12,y=.12)
            ax.grid(axis="y",color="#dde5e9",lw=.7)
            if not i: ax.set_title(g,loc="left")
            if not j: ax.set_ylabel("Correlation at 200 ms" if i else "Distance  (bits/s)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.059,.873),
               ncol=4,frameon=False,fontsize=9)
    fig.savefig(HERE/"transfer.png",dpi=185)
    plt.close(fig)


if __name__=="__main__":
    experiments()
    validation()
