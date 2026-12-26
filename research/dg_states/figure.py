"""Draw audited state, external reference and held-out prediction results."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

A = Path(__file__).resolve().parent
ink,teal,rust,gray,violet = "#142E44","#007B7F","#BD4B24","#7492A8","#73578F"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
                     "ytick.color":ink,"axes.edgecolor":"#B7C8D1","axes.spines.top":False,
                     "axes.spines.right":False})


def read(name):
    return pd.read_csv(A/"results"/(name+".csv"))


def lines(panel,frame,color):
    for _,v in frame.iterrows():
        panel.plot(np.arange(len(v)),v,color=gray,alpha=.6,lw=1,marker="o",ms=4)
    panel.plot(np.arange(frame.shape[1]),frame.mean(),color=color,lw=2.6,marker="o",ms=6)


fig,axes = plt.subplots(3,2,figsize=(11.6,10.8),layout="constrained")
for panel,title in zip(axes.flat,["A    DG residual slow activity","B    After matching DG spike counts",
             "C    Separate shanks, matched unit counts","D    Simultaneous references, unstaged",
             "E    Distance prediction in held-out mice","F    Window sensitivity in held-out mice"]):
    panel.set_title(title,loc="left",weight="bold",fontsize=12,pad=10)
    panel.yaxis.set_major_locator(MaxNLocator(nbins=5))
    panel.grid(axis="y",color="#E2E9ED",lw=.7)
    panel.set_axisbelow(True)
a,b,c,d,e,f=axes.flat
states=["WAKE","NREM","REM"]
labels=["Wake","NREM","REM"]
x=read("animals").query("area=='DG'").pivot(index="animal",columns="state",values="both")[states]
u=read("thinning").groupby(["animal","date","state"]).residual.mean().groupby(["animal","state"]).mean().unstack()[states]
for ax,table in ((a,x),(b,u)):
    lines(ax,table,teal)
    ax.set(xlim=(-.18,2.18),xticks=range(3),xticklabels=labels,ylabel="Residual similarity")
lo=min(0,x.min().min(),u.min().min())
hi=max(x.max().max(),u.max().max())
for ax in (a,b):
    ax.set_ylim(lo-.03,hi+.05)
z=read("regional").query("analysis=='balanced'").set_index("state").loc[states]
for name,dx,col in [("DG",-.17,teal),("CA3",.17,rust)]:
    c.bar(np.arange(3)+dx,z[name],width=.33,color=col,label=name)
c.set(xticks=range(3),xticklabels=labels,ylabel="Residual similarity")
c.legend(frameon=False,ncol=2,loc="upper right")
c.set_ylim(top=c.get_ylim()[1]*1.24)
v=read("external_mice").pivot(index="animal",columns="model",values="similarity")
lines(d,v[["none","CA3","plus_CA1","plus_cortex","all","shift"]],violet)
d.set(xticks=range(6),xticklabels=["None","CA3","+CA1","+Cortex","+Both","Shifted"],
      ylabel="Within-DG similarity",ylim=(0,.69))
d.tick_params(axis="x",labelsize=9)
q=read("mae").query("p=='high'")
for ax,key in ((e,"err_distance"),(f,"err_W")):
    for j,(model,label,col) in enumerate([("mean","State mean",gray),("base","Base",ink),("plus","+ Residual",teal)]):
        t=q[q.model==model].set_index("state").loc[states+["all"]]
        ax.bar(np.arange(4)+(j-1)*.245,t[key],width=.23,color=col,label=label)
    ax.set(xticks=np.arange(4),xticklabels=labels+["All"],ylabel="MAE (bits/s)")
    ax.set_ylim(top=ax.get_ylim()[1]*1.24)
    ax.legend(frameon=False,ncol=3,loc="upper right",fontsize=8.5)
fig.savefig(A/"states.png",dpi=200,facecolor="white")
