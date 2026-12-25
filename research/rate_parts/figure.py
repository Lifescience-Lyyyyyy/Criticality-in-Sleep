"""Plot previously audited animal-level estimates, without estimating any distances."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A=Path(__file__).resolve().parent
R=A/"results"
ink,blue,gold,green,gray="#17364a","#175b98","#bc561a","#02776c","#788b97"
days=["first","repeat"]
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.edgecolor":"#bfd0d8","axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":ink,"ytick.color":ink})


def layout(title,caption,titles):
    f,ax=plt.subplots(1,3,figsize=(14.6,5.1))
    f.subplots_adjust(left=.062,right=.986,top=.728,bottom=.246,wspace=.30)
    f.text(.023,.921,title,fontsize=16,weight="bold")
    f.text(.023,.848,caption,fontsize=10)
    for v,t in zip(ax,titles):
        v.set_title(t,loc="left",pad=10)
        v.axhline(0,color=gray,lw=.8,ls="--")
    return f,ax


def draw(ax,g,columns,labels,ylabel,link=False):
    for j,(day,col) in enumerate(zip(days,[blue,gold])):
        t=g[g.day==day].sort_values("animal")[columns].values
        x=np.arange(len(columns))+(j-.5)*.26
        if link:
            ax.plot(x,t.T,color=col,lw=.95,alpha=.3,marker="o",ms=3)
            ax.plot(x,t.mean(0),color=col,lw=2.5,marker="o",ms=6)
        else:
            for i,v in enumerate(t.T):
                ax.scatter(x[i]+np.linspace(-.07,.07,len(v)),v,s=17,color=col,alpha=.55,edgecolors="none")
                ax.hlines(v.mean(),x[i]-.115,x[i]+.115,color=col,lw=3)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel=ylabel,xlim=(-.48,len(labels)-.52))
    ax.tick_params(axis="x",labelsize=9)


def save(f,name):
    h=[Line2D([],[],color=c,lw=2.6,marker="o",ms=5) for c in (blue,gold)]
    f.legend(h,["Primary session (7 mice)","Other date (same 7 mice)"],loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.01))
    f.savefig(A/(name+".png"),dpi=160,bbox_inches="tight",pad_inches=.18)


def main():
    t=pd.read_csv(R/"animals.csv")
    v=t.query("order==5 and state=='NREM'")
    f,(a,b,c)=layout("DG and CA3    /    Distance and sensitivity to the centering window",
        "Each point is one mouse. Heavy marks show means. The sensitivity gap G is the DG minus CA3 contrast at 2 s minus that at 20 s.",
        ["A    NREM regional contrast","B    Sensitivity by state","C    Remove shared rate changes"])
    draw(a,v,["d20","d2"],["20 s","2 s"],"DG minus CA3 distance (bits/s)",True)
    q=t[t.order==5].pivot(index=["day","animal"],columns="state",values="observed").reset_index()
    draw(b,q,["NREM","REM"],["NREM","REM"],"G (bits/s)",True)
    draw(c,v,["observed","no_shared","wrong"],["Observed","Aligned\nremoval","Mismatched\nremoval"],"NREM G (bits/s)")
    save(f,"windows")
    parts=["shared","unit","local","time"]
    labels=["Cross-\narea","Single\nunit","Within-\narea","Temporal\nstructure"]
    f,(a,b,c)=layout("NREM    /    Contributions to the window sensitivity gap",
        "A and B average over all orders of adding components. C removes one component at a time from the full model. Small dots show individual mice.",
        ["A    Order 5  /  Average contribution","B    Order 10  /  Average contribution","C    Order 5  /  Single removal"])
    draw(a,v,parts,labels,"Contribution to G (bits/s)")
    draw(b,t.query("order==10 and state=='NREM'"),parts,labels,"Contribution to G (bits/s)")
    draw(c,v,["drop_"+k for k in parts],labels,"Observed G minus reduced G (bits/s)")
    low=min(ax.get_ylim()[0] for ax in (a,b,c))
    high=max(ax.get_ylim()[1] for ax in (a,b,c))
    for ax in (a,b,c):ax.set_ylim(low,high)
    save(f,"contributions")
    z=pd.read_csv(R/"peer_animals.csv").query("order==5")
    rates=pd.read_csv(R/"peer_rates.csv").pivot(index=["day","animal"],columns="area",values="peer_gain").reset_index()
    rates[["DG","CA3"]]*=100
    f,(a,b,c)=layout("NREM    /    What do held-out neurons in the same region add?",
        "Two disjoint groups within each region, order 5. Each line or point represents one mouse. The same slopes are applied to both recording dates.",
        ["A    Extra prediction of 2 s rates","B    Gap after rate subtraction","C    Additional reduction in G"])
    draw(a,rates,["DG","CA3"],["DG","CA3"],"Gain beyond the other region (pp)",True)
    draw(b,z,["base","other","joint"],["Observed","Other\nregion","Both\nregions"],"G (bits/s)",True)
    draw(c,z,["peer_after_other","other_after_peer","wrong_drop"],["Add same\nregion","Add other\nregion","Mismatched\ncontrol"],"Reduction in G (bits/s)")
    save(f,"peers")


if __name__=="__main__":
    main()
