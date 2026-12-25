"""Plot only audited summary and animal rows."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A=Path(__file__).resolve().parent
R=A/"results"
x=pd.read_csv(R/"forecast.csv",dtype={"day":str,"window":str}).query("order==5")
mix=pd.read_csv(R/"mechanism.csv").query("window=='shift'").set_index(["order","area"])
ink,blue,orange,teal,grey="#18334a","#175991","#ba5019","#007769","#687c8a"
plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bacbd4",
                     "xtick.color":ink,"ytick.color":ink,"axes.titlepad":12})


def heading(f,title,note):
    f.text(.035,.917,title,fontsize=16,weight="bold")
    f.text(.035,.85,note,fontsize=10,color=grey)


def legend(f,styles,labels):
    handles=[Line2D([],[],lw=2,color=c,marker=m,ms=5) for c,m in styles]
    f.legend(handles,labels,ncol=len(labels),loc="lower center",bbox_to_anchor=(.5,.012),frameon=False)


def validation():
    f,axes=plt.subplots(1,3,figsize=(14.1,5.25))
    f.subplots_adjust(left=.067,right=.986,top=.70,bottom=.229,wspace=.27)
    heading(f,"Do the predictions transfer across animals and dates?",
            "Points represent individual mice. Bars mark group means. The three dates on the right follow the same seven mice.")
    for j,(ax,area,state,title) in enumerate(zip(axes,["CA3","gap","gap"],["interaction","NREM","REM"],
                ["A   CA3   /   REM − NREM","B   NREM   /   DG − CA3","C   REM   /   DG − CA3"])):
        ax.axhline(0,lw=.95,color=grey,ls="--")
        ax.set_title(title,loc="left")
        days=["001695","001880"] if j==0 else ["first","repeat","extra"]
        for i,day in enumerate(days):
            data=x.query("day==@day and state==@state and area==@area and window=='shift'")
            for k,(name,c) in enumerate(zip(["obs","old","new"],[blue,orange,teal])):
                pos=i+(k-1)*.23
                y=data[name].values
                ax.scatter(pos+np.linspace(-.07,.07,len(y)),y,color=c,alpha=.61,edgecolors="none",s=21)
                ax.hlines(y.mean(),pos-.095,pos+.095,lw=3,color=c)
        ax.set(xticks=range(len(days)),xticklabels=["001695   (4)","001880   (8)"] if j==0 else
               ["Primary","Repeat","Additional"],xlim=(-.48,len(days)-.52))
    axes[0].set_ylabel("Difference in window responses (bits/s)")
    a,b=zip(*(ax.get_ylim() for ax in axes[1:]))
    for ax in axes[1:]:
        ax.set_ylim(min(a),max(b))
    legend(f,[(blue,"o"),(orange,"o"),(teal,"o")],["Observed","Previous model","Feedback and rhythm model"])
    f.savefig(A/"validation.png",dpi=165)


def decomposition():
    f,axes=plt.subplots(1,2,figsize=(11,5.3))
    f.subplots_adjust(left=.16,right=.97,top=.69,bottom=.25,wspace=.21)
    heading(f,"Which changes increase the REM window response?",
            "Model contrasts at 20 units and 30 blocks per state. The four contributions sum to the predicted REM − NREM difference.")
    labels=["Feedback strength","Feedback duration","Rhythm","Other parameters","Total"]
    values=["strength","duration","rhythm","background","I"]
    for ax,p in zip(axes,[5,10]):
        ax.set_title(f"Order {p}",loc="left")
        ax.axvline(0,color=grey,lw=.8)
        ax.axhline(3.5,color="#c4d0d7",lw=1,ls="--")
        for j,(area,c) in enumerate(zip(["DG","CA3"],[blue,teal])):
            v=mix.loc[(p,area),values].astype(float)
            y=np.arange(5)+(j-.5)*.35
            ax.barh(y,v,color=c,height=.30)
        ax.set(yticks=np.arange(5),yticklabels=labels if p==5 else [""]*5,ylim=(4.55,-.55),
               xlabel="Contribution (bits/s)")
    limit=max(abs(t) for ax in axes for t in ax.get_xlim())
    for ax in axes:
        ax.set_xlim(-limit,limit)
    legend(f,[(blue,"s"),(teal,"s")],["DG","CA3"])
    f.savefig(A/"decomposition.png",dpi=165)



def missing():
    loss=pd.read_csv(R/"loss.csv").query("state=='NREM' and span=='20-5'")
    data=loss.set_index(["day","animal","source","area"])[["own","pair"]]
    diff=data.xs("DG",level="area")-data.xs("CA3",level="area")
    f,axes=plt.subplots(1,3,figsize=(13.1,5.2))
    f.subplots_adjust(left=.068,right=.985,top=.69,bottom=.24,wspace=.36)
    heading(f,"The NREM mismatch is most visible between 20 s and 5 s",
            "DG minus CA3 in the same seven mice. Dots show individual mice. Bars mark means. Panels B and C use shares of 20 s variance.")
    z=x.query("area=='gap' and state=='NREM' and window=='early'")
    for j,(ax,title) in enumerate(zip(axes,["A   Distance response","B   Within-unit variance","C   Between-unit covariance"])):
        ax.axhline(0,color=grey,ls="--",lw=.9)
        ax.set_title(title,loc="left")
        for i,day in enumerate(["first","extra"]):
            for k,(kind,c) in enumerate([("obs",blue),("new",teal)]):
                y=z[z.day==day][kind].values if j==0 else 100*diff.xs((day,kind),level=["day","source"]).iloc[:,j-1].values
                pos=i+(k-.5)*.32
                ax.scatter(pos+np.linspace(-.08,.08,len(y)),y,color=c,s=27,alpha=.62,edgecolors="none")
                ax.hlines(y.mean(),pos-.12,pos+.12,lw=3,color=c)
        ax.set(xticks=[0,1],xticklabels=["Primary","Additional"],xlim=(-.45,1.45),
               ylabel="Difference (bits/s)" if j==0 else "Difference (percentage points)")
    a,b=zip(*(ax.get_ylim() for ax in axes[1:]))
    for ax in axes[1:]:
        ax.set_ylim(min(a),max(b))
    legend(f,[(blue,"o"),(teal,"o")],["Observed","Feedback and rhythm model"])
    f.savefig(A/"missing.png",dpi=165)


validation()
decomposition()
missing()
