"""Plot archived mouse-level scores. Blue denotes the unequal-gain model."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A=Path(__file__).resolve().parent
R=A/"results"
ink,blue,orange,teal,grey="#142f43","#135e93","#bc501d","#00796b","#607487"
plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b4c6d1",
                     "xtick.color":ink,"ytick.color":ink,"axes.titlepad":12})


def heading(f,title,note):
    f.text(.032,.921,title,fontsize=16,weight="bold")
    f.text(.032,.853,note,fontsize=10,color=grey)


def predictors():
    s=pd.read_csv(R/"slow_animals.csv").query("tau_s==2 and model!='equal'")
    x=s.pivot(index=["day","animal"],columns="model",values=["joint","cross","blind"])
    f,axes=plt.subplots(1,3,figsize=(13.6,5.2),sharey=True)
    f.subplots_adjust(left=.106,right=.98,top=.685,bottom=.24,wspace=.15)
    heading(f,"Which model predicts the slow covariance more accurately?",
            "Each dot compares prediction errors for one mouse. A positive difference favors unequal gains. Both sets use previously studied mice.")
    limit=0
    for col,metric,ax in zip(["A   Joint error","B   Cross-region error","C   Cross-region, no X in fit"],
                             ["joint","cross","blind"],axes):
        p=np.sqrt(x[metric])*1000
        diff=p.local-p.gain
        limit=max(limit,abs(diff).max())
        for i,day in enumerate(["reserve","other"]):
            y=diff.loc[day].values
            points=i+np.linspace(-.14,.14,len(y))
            ax.vlines(points,0,y,color=np.where(y>0,blue,orange),alpha=.36,lw=1)
            ax.scatter(points,y,color=np.where(y>0,blue,orange),s=35,edgecolors="white",lw=.5)
        ax.axhline(0,lw=.9,color=grey)
        ax.set_title(col,loc="left")
        ax.set(xticks=[0,1],xticklabels=["Same dates\n7 mice","Other dates\n5 mice"],xlim=(-.42,1.42))
    axes[0].set_ylabel("DG-local RMSE − gain RMSE  (× 1,000)")
    axes[0].set_ylim(-limit*1.12,limit*1.12)
    f.legend([Line2D([],[],color=c,marker="o",lw=0) for c in (blue,orange)],
             ["Unequal gains lower error","Additional DG process lower error"],
             ncol=2,loc="lower center",bbox_to_anchor=(.5,.01),frameon=False)
    f.savefig(A/"covariance.png",dpi=165)



def predictions():
    d=pd.read_csv(R/"forecast.csv",dtype={"day":str,"window":str}).query("order==5")
    f,axes=plt.subplots(1,3,figsize=(14.5,5.5))
    f.subplots_adjust(left=.065,right=.984,top=.695,bottom=.263,wspace=.26)
    heading(f,"Window sensitivity on held-out animals",
            "Dots show mice and bars show group means. A and B compare matched regions. C compares sleep states in two single-region cohorts.")
    paired=["first","repeat","extra","other"]
    styles=[("obs",ink),("equal",grey),("gain",blue),("local",orange)]
    for j,(ax,title) in enumerate(zip(axes,["A   NREM   /   DG − CA3","B   NREM   /   DG − CA3","C   CA3   /   REM − NREM"])):
        if j<2:
            days=paired if j==0 else ["first","extra","other"]
            labels=["Primary","Repeat","Extra","Other"] if j==0 else ["Primary","Extra","Other"]
            target=d.query("area=='gap' and state=='NREM'")
            w="shift" if j==0 else "early"
        else:
            target=d.query("area=='CA3' and state=='interaction'")
            days=["001695","001880"]
            labels=["001695","001880"]
            w="shift"
        ax.axhline(0,color=grey,lw=.9,ls="--")
        for i,day in enumerate(days):
            g=target[(target.day==day)&(target.window==w)]
            for k,(name,c) in enumerate(styles):
                vals=g[name].values
                pos=i+.20*(k-1.5)
                ax.scatter(pos+np.linspace(-.052,.052,len(vals)),vals,color=c,s=15,alpha=.58,lw=0)
                ax.hlines(vals.mean(),pos-.088,pos+.088,color=c,lw=2.7)
        ax.set_title(title,loc="left")
        ax.set(xticks=range(len(days)),xticklabels=[f"{a}  ({len(target[(target.day==day)&(target.window==w)])})" for a,day in zip(labels,days)],
               xlim=(-.48,len(days)-.52),xlabel="20 s to 5 s" if j==1 else "20 s to 2 s")
        ax.tick_params(axis="x",labelsize=8,pad=7)
    axes[0].set_ylabel("Difference in response (bits/s)")
    f.legend([Line2D([],[],color=c,marker="o",lw=2) for _,c in styles],
             ["Observed","Equal gains","Unequal gains","Additional DG process"],
             loc="lower center",bbox_to_anchor=(.5,.015),ncol=4,frameon=False)
    f.savefig(A/"windows.png",dpi=165)


predictors()
predictions()
