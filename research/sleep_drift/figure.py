"""Animal-level plots from verified CSVs; no new model fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent/"results"
INK, BLUE, GOLD = "#16354a","#205b95","#c3661a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":INK,
    "axes.edgecolor":"#bdcbd1","axes.titleweight":"bold","axes.spines.right":False,
    "axes.spines.top":False,"xtick.color":INK,"ytick.color":INK})

def plot():
    d = pd.read_csv(R/"summary.csv").set_index(["day","order","mode"]).sort_index()
    micro = pd.read_csv(R/"micro.csv")
    levels = ["state","bout","120","60","20","10","5","2"]
    fig,ax = plt.subplots(2,2,figsize=(13.7,8.8))
    fig.subplots_adjust(left=.09,right=.97,top=.81,bottom=.09,wspace=.27,hspace=.48)
    fig.text(.048,.943,"How much does the choice of baseline change the sleep contrast?",fontsize=17,weight="bold")
    fig.text(.048,.9,"D is the change in the DG − CA3 gap from NREM to REM.  Seven mice were each recorded on two dates.")
    for j,order in enumerate((5,10)):
        b = ax[0,j]
        b.set_title("AB"[j]+f"    Subtract local means   /   AR({order})",loc="left",pad=10)
        b.axhline(0,lw=.75,ls="--",color="#82919f")
        for day,col,label in [("first",BLUE,"Primary"),("repeat",GOLD,"Other date")]:
            y = d.loc[day,order].loc[levels,"D"].values
            b.plot(range(8),y,color=col,lw=2,marker="o",ms=6,label=label)
        b.set(xticks=range(8),xticklabels=["State","Bout","120 s","60 s","20 s","10 s","5 s","2 s"],
              ylabel="Interaction D (bits/s)",xlabel="Time used to estimate the mean")
        if not j:
            b.legend(loc="best",frameon=False)
    for b in ax[0]:
        b.set_ylim(min(q.get_ylim()[0] for q in ax[0]),max(q.get_ylim()[1] for q in ax[0]))
    b = ax[1,0]
    b.set_title("C    NREM firing rate and local markers",loc="left",pad=11)
    b.axvline(0,color="#82919f",lw=.85,ls="--")
    terms = ["delta","ds","edge","wake","off"]
    for i,day in enumerate(["first","repeat"]):
        for j,area in enumerate(["DG","CA3"]):
            subset = micro[(micro.day==day)&(micro.area==area)&(micro.state=="NREM")].set_index("term")
            b.scatter(subset.loc[terms,"mean"],np.arange(5)+(i-.5)*.34+(j-.5)*.135,
                      s=54,c=[BLUE,GOLD][i],marker=["o","^"][j],edgecolors="white",lw=.6,
                      label=area if not i else None)
    b.set(yticks=range(5),yticklabels=["LFP delta","Dentate spikes","Bout edge","Near wake","OFF time"],
          xlabel="Mean within-mouse Spearman correlation",ylim=(4.5,-.5))
    b.legend(frameon=False,loc="upper right",ncol=2)
    b = ax[1,1]
    b.set_title("D    Can fixed fast dynamics produce D?",loc="left",pad=11)
    for i,day in enumerate(["first","repeat"]):
        for j,order in enumerate([5,10]):
            values = [d.loc[(day,order,k),"D"] for k in ["state","ar5","ar8"]]
            b.bar(np.arange(3)+(i-.5)*.36+(j-.5)*.155,values,width=.15,color=[BLUE,GOLD][i],
                  alpha=[1,.5][j],label=["Primary","Other date"][i]+f" AR({order})")
    b.axhline(0,color="#82919f",lw=.85)
    b.set(xticks=np.arange(3),xticklabels=["Observed","Offset + φ = 0.5","Offset + φ = 0.8"],ylabel="Interaction D (bits/s)")
    b.legend(loc="best",ncol=2,frameon=False,fontsize=9)
    fig.savefig(R.parent/"drift.png",dpi=155,bbox_inches="tight",pad_inches=.2)


def controls():
    data = pd.read_csv(R/"detail_summary.csv")
    observed = pd.read_csv(R/"summary.csv")
    ds = pd.read_csv(R/"ds_animals.csv")
    fig,axes = plt.subplots(1,3,figsize=(14,4.8))
    fig.subplots_adjust(left=.074,right=.97,top=.73,bottom=.21,wspace=.35)
    fig.text(.04,.923,"Do the results survive stricter controls?",size=17,weight="bold")
    fig.text(.04,.845,"AR(5) estimates in bits/s.  The first two panels compare the change in the DG − CA3 gap.  The last panel changes only NREM.")
    for b,label in zip(axes,["A    Continuous 120 s records","B    Short windows","C    Remove dentate spikes"]):
        b.set_title(label,loc="left",pad=12)
        b.axhline(0,lw=.75,ls="--",color="#82919f")
    for j,(day,col,name) in enumerate([("first",BLUE,"Primary"),("repeat",GOLD,"Other date")]):
        x = data[(data.day==day)&(data.order==5)]
        y = x[x.model=="dense"].set_index("scale").loc[[120,60,20],"D"]
        axes[0].plot(range(3),y,marker="o",color=col,lw=2,label=name)
        y = x[x.model=="stationary"].set_index("scale").loc[[20,10,5,2],"D"]
        z = observed[(observed.day==day)&(observed.order==5)].set_index("mode").loc[["20","10","5","2"],"D"]
        axes[1].plot(range(4),z,marker="o",color=col,lw=2,label="Data" if not j else None)
        axes[1].plot(range(4),y,marker="s",color=col,lw=1.6,ls="--",label="Stationary" if not j else None)
        v = ds[(ds.day==day)&(ds.order==5)]
        xx = np.array([0,1])+j*1.65
        pairs = v[["D_sham","D_event"]].values
        axes[2].plot(xx,pairs.T,lw=1,color=col,alpha=.37)
        axes[2].plot(xx,pairs.mean(0),marker="o",color=col,lw=2.5)
    axes[0].set(xticks=range(3),xticklabels=["120 s","60 s","20 s"],ylabel="Interaction D (bits/s)",xlabel="Centering window")
    axes[1].set(xticks=range(4),xticklabels=["20 s","10 s","5 s","2 s"],xlabel="Centering window")
    axes[2].set(xticks=[0,1,1.65,2.65],xticklabels=["Shifted","Actual"]*2,xlabel="Excluded time bins")
    for b in axes[:2]:
        b.legend(loc="lower center",bbox_to_anchor=(.5,-.49),frameon=False,ncol=2)
    fig.savefig(R.parent/"controls.png",dpi=155,bbox_inches="tight",pad_inches=.22)


def localization():
    d = pd.read_csv(R/"window_changes.csv")
    fig,axes = plt.subplots(1,2,figsize=(11.5,4.65),sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.72,bottom=.17,wspace=.11)
    fig.text(.05,.925,"Which state drives the sensitivity to short windows?",size=16,weight="bold")
    fig.text(.05,.848,"Change in DG − CA3 when centering over 2 s instead of 20 s.  Each line joins one mouse.  Thick lines show means.")
    for b,day,title in zip(axes,["first","repeat"],["Primary date","Other date"]):
        b.set_title(title+"    /    AR(5)",loc="left",pad=10)
        b.axhline(0,lw=1,ls="--",color="#82919f")
        for x,source,col in [(0,"observed",BLUE),(1.7,"stationary",GOLD)]:
            sample = d[(d.day==day)&(d.order==5)&(d.source==source)]
            q = sample.pivot(index="animal",columns="state",values="gap")[["NREM","REM"]]
            b.plot([x,x+1],q.T.to_numpy(),color=col,lw=1,alpha=.36,marker="o",ms=3)
            b.plot([x,x+1],q.mean().values,color=col,lw=2.7,marker="o",ms=6)
            b.text(x+.5,-.19,"Data" if not x else "Stationary model",transform=b.get_xaxis_transform(),
                   ha="center",color=col,weight="bold")
        b.set(xticks=[0,1,1.7,2.7],xticklabels=["NREM","REM"]*2,xlim=(-.28,2.98))
    axes[0].set_ylabel("Change in regional gap (bits/s)")
    fig.savefig(R.parent/"location.png",dpi=155,bbox_inches="tight",pad_inches=.2)


if __name__=="__main__":
    plot()
    controls()
    localization()
