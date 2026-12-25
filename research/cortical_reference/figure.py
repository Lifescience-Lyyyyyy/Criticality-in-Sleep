"""Plot archived results without opening recordings."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A=Path(__file__).resolve().parent
R=A/"results"
teal,blue,orange,ink,grey="#00746e","#236699","#bd5424","#172f42","#536a7c"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.spines.right":False,"axes.spines.top":False,
                     "xtick.color":grey,"ytick.color":grey,"axes.labelcolor":ink,"axes.edgecolor":"#b5c5d0"})
fig,ax=plt.subplots(2,2,figsize=(12.2,8.2))
fig.subplots_adjust(left=.09,right=.975,bottom=.11,top=.787,hspace=.58,wspace=.265)
fig.text(.035,.948,"Shared fluctuations in hippocampal populations",weight="bold",fontsize=18)
fig.text(.035,.906,"A–C   Thin lines show individual sessions in A and mice in B–C. Bold lines show means.",color=grey)
fig.legend(handles=[Line2D([],[],c=c,marker="o",label=label) for c,label in [(teal,"Same 5 s"),(orange,"1 s gap")]],
           ncol=2,frameon=False,loc="upper right",bbox_to_anchor=(.985,.964))
for p in ax.flat:
    p.axhline(0,c="#99adba",lw=.8)
    p.set_axisbelow(True)
    p.grid(axis="y",c="#e3ebef",lw=.8)
    p.tick_params(length=0,pad=6)

def heading(p,title,detail):
    p.text(0,1.16,title,transform=p.transAxes,fontsize=12,weight="bold")
    p.text(0,1.055,detail,transform=p.transAxes,color=grey,fontsize=9.5)

s=pd.read_csv(R/"control_sessions.csv")
a=pd.read_csv(R/"control_animals.csv")
for p,g,t,n in zip(ax.flat,["staged_field","staged_CA3","unstaged_DG"],
        ["A   Hippocampus and cingulate LFP","B   CA3 and retrosplenial firing","C   DG and cortical firing"],
        ["NREM, 1 rat across 4 days","NREM, 4 mice, adjusted for CA1","Unstaged, 2 mice, adjusted for CA1 and CA3"]):
    heading(p,t,n)
    field=g=="staged_field"
    data=s if field else a
    for metric,color in (("same",teal),("gap",orange)):
        d=data[data.group==g].pivot(index="asset" if field else "animal",columns="condition",values=metric)
        d=d[["base","one","both","wrong"]]
        p.plot(range(4),d.T,color=color,lw=1,alpha=.35)
        p.plot(range(4),d.mean(),marker="o",lw=2.4,color=color,mec="white",mew=.6)
    p.set(xticks=range(4),xticklabels=["Baseline","1 channel" if field else "Half","2 channels" if field else "All","Shifted"],ylabel="Correlation minus time shift",xlim=(-.28,3.27))
p=ax[1,1]
heading(p,"D   Single-source prediction in DG and CA3","NREM, 7 mice. One linear source predicts zero.")
d=pd.read_csv(R/"single_animals.csv").query("day=='combined'").pivot(index="animal",columns="window",values="delta")
p.plot([0,1],d[["same","gap"]].T,c="#bbcad3",lw=1.1)
for j,(k,c) in enumerate([("same",teal),("gap",orange)]):
    p.scatter([j]*7,d[k],s=24,color=c,zorder=4)
    p.hlines(d[k].mean(),j-.12,j+.12,color=c,lw=3)
    p.text(j+(-.16 if j==0 else .16),d[k].mean(),f"{d[k].mean():+.3f}",color=c,ha="right" if j==0 else "left",va="center",weight="bold")
p.set(xlim=(-.63,1.63),xticks=[0,1],xticklabels=["Same 5 s","1 s gap"],ylabel="Within minus cross-region products")
fig.text(.04,.026,"Shifted controls use the same cortical signal displaced by half the selected blocks. Panel D uses only DG and CA3 spikes.",color=grey,fontsize=9.5)
fig.savefig(A/"sources.png",dpi=180)
