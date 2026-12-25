"""Render audited tables. No model fitting here."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

A=Path(__file__).resolve().parent
R=A/"results"
ink,blue,red,green,grey="#132e42","#185488","#bc492b","#017a70","#647a89"
days=["first","repeat","000003","001695","001880"]
names=["Paired · primary","Paired · repeat","DG · 000003","CA3 · 001695","CA3 · 001880"]
colors=[blue,red,green]
kinds=["obs","full","kernel"]
plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bccdd6",
                     "xtick.color":ink,"ytick.color":ink,"axes.titlepad":12})
animals=pd.read_csv(R/"animals.csv",dtype={"day":str,"window":str}).query("order==5")
err=pd.read_csv(R/"errors.csv",dtype={"day":str}).query("order==5")
lags=pd.read_csv(R/"lags.csv",dtype={"day":str})


def heading(f,title,note):
    f.text(.035,.92,title,fontsize=17,weight="bold")
    f.text(.035,.855,note,fontsize=10.5,color=grey)


def legend(f):
    handles=[Line2D([],[],lw=2.3,color=c,marker="o",ms=5) for c in colors]
    f.legend(handles,["Observed","Three parameters","Empirical covariance"],ncol=3,
             loc="lower center",bbox_to_anchor=(.5,.017),frameon=False)


def window_test():
    f,axes=plt.subplots(1,3,figsize=(13.5,5.3))
    f.subplots_adjust(top=.69,bottom=.24,left=.068,right=.98,wspace=.34)
    heading(f,"Can the model predict how DG and CA3 respond to a shorter window?",
            "A–B   Dots represent the same seven mice on two dates. Bars mark means.      C   Primary session, 20 s window.")
    for state,ax,letter in zip(["NREM","REM"],axes,"AB"):
        ax.set_title(f"{letter}   {state}   /   window contrast",loc="left")
        ax.axhline(0,color=grey,ls="--",lw=.9)
        g=animals.query("area=='gap' and window=='shift' and state==@state")
        for i,day in enumerate(days[:2]):
            for j,(k,c) in enumerate(zip(kinds,colors)):
                y=g.loc[g.day==day,k].values
                x=i+.23*(j-1)
                ax.scatter(x+np.linspace(-.06,.06,len(y)),y,c=c,s=22,alpha=.55,edgecolor="none")
                ax.hlines(y.mean(),x-.092,x+.092,color=c,lw=3)
        ax.set(xticks=[0,1],xticklabels=["Primary","Repeat"],xlim=(-.49,1.49))
    axes[0].set_ylabel("DG shift − CA3 shift  (bits/s)")
    low,high=zip(*(ax.get_ylim() for ax in axes[:2]))
    for ax in axes[:2]:
        ax.set_ylim(min(low),max(high))
    ax=axes[2]
    ax.set_title("C   REM   /   CA3 correlation",loc="left")
    data=lags.query("day=='first' and seconds==20 and area=='CA3' and state=='REM'").set_index("model")
    for k,c in zip(kinds,colors):
        ax.plot(np.arange(1,11)*40,data.loc[k,["lag"+str(i) for i in range(1,11)]],
                marker="o",ms=4,lw=2,color=c)
    ax.set(xlabel="Lag (ms)",ylabel="Normalized covariance",xticks=[40,120,200,280,360])
    legend(f)
    f.savefig(A/"windows.png",dpi=165,facecolor="white")


def transfer():
    f,axes=plt.subplots(1,3,figsize=(13.5,5.6),sharey=True)
    f.subplots_adjust(top=.665,bottom=.225,left=.162,right=.978,wspace=.14)
    heading(f,"Held-out prediction errors by cohort",
            "Mean absolute error in bits/s. The line joins the model and training mean for the same cohort. Lower is better.")
    for ax,letter,task,title in zip(axes,"ABC",["distance","window","state"],
                                    ["Distance","2 s − 20 s","REM − NREM"]):
        dat=err[err.task==task].pivot(index="day",columns="model",values="mae").loc[days]
        ax.set_title(letter+"   "+title,loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce4e9",lw=.8)
        ax.axhline(1.5,ls="--",lw=.9,color=grey)
        for i,(_,r) in enumerate(dat.iterrows()):
            ax.plot([r["mean"],r.full],[i,i],color="#afbec9",lw=2)
        for k,c,marker in zip(["mean","full","kernel"],[blue,red,green],["s","o","^"]):
            ax.scatter(dat[k],range(len(days)),s=62,c=c,marker=marker,edgecolor="white",linewidth=.7,zorder=3)
        ax.set_xlim(0,ax.get_xlim()[1]*1.04)
        ax.set_yticks(range(5),[f"{name}  (n={n})" for name,n in zip(names,[7,7,5,4,8])])
        ax.set_ylim(4.6,-.6)
    axes[-1].legend(handles=[Line2D([],[],lw=0,color=c,marker=m,ms=7) for c,m in zip([blue,red,green],"so^")],
                    labels=["Training mean","Three parameters","Empirical covariance"],ncol=3,
                    bbox_transform=f.transFigure,bbox_to_anchor=(.5,.03),loc="lower center",frameon=False)
    f.savefig(A/"transfer.png",dpi=165,facecolor="white")



def interaction():
    q=pd.read_csv(R/"interaction.csv",dtype={"day":str})
    q=q[q.day.isin(days[3:])].sort_values(["day","animal"])
    f,axes=plt.subplots(1,2,figsize=(11.2,5.3),sharey=True)
    f.subplots_adjust(left=.085,right=.98,top=.72,bottom=.25,wspace=.12)
    heading(f,"External CA3   /   does REM amplify the window response?",
            "Each column is one mouse. Positive values mean a larger shift in REM when shortening the window from 20 to 2 s.")
    for p,ax in zip(["5","10"],axes):
        ax.axvspan(-.6,3.5,color="#eff5f7")
        ax.axhline(0,color=grey,lw=1,ls="--")
        ax.set_title("Order "+p,loc="left")
        for c,k,m in zip(colors,kinds,"os^"):
            ax.scatter(np.arange(len(q))+(.19 if k=="kernel" else 0),q[k+p],color=c,marker=m,s=37,edgecolor="white",linewidth=.6,zorder=3)
        ax.set(xlim=(-.6,11.6),xticks=[1.5,7.5],xticklabels=["001695   (4)","001880   (8)"])
    axes[0].set_ylabel("REM shift − NREM shift  (bits/s)")
    handles=[Line2D([],[],lw=0,color=c,marker=m,ms=6) for c,m in zip(colors,"os^")]
    f.legend(handles,["Observed","Three parameters","Empirical covariance"],ncol=3,
             loc="lower center",bbox_to_anchor=(.5,.02),frameon=False)
    f.savefig(A/"ca3.png",dpi=165,facecolor="white")


window_test()
transfer()
interaction()
