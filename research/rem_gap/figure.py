"""Render date and held-out estimates from the verified tables."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

A = Path(__file__).resolve().parent
ink,teal,rust,gray,purple = "#122F48","#007F82","#BB4B24","#7290A3","#795997"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
                     "ytick.color":ink,"axes.edgecolor":"#B8CAD3","axes.spines.top":False,
                     "axes.spines.right":False})


def table(name):
    return pd.read_csv(A/"results"/(name+".csv"))


fig,ax = plt.subplots(4,2,figsize=(11.5,13.2),layout="constrained")
for panel,title in zip(ax.flat,["A   Regional gap on successive REM dates",
                                "B   Repeatability of the regional gap",
                                "C   Observed and predicted gap by order",
                                "D   Slow cross-covariance prediction",
                                "E   High-order distance prediction error",
                                "F   High-order regional gap error",
                                "G   Prediction from the theta envelope",
                                "H   Residual similarity across shanks"]):
    panel.set_title(title,loc="left",weight="bold",fontsize=12,pad=11)
    panel.yaxis.set_major_locator(MaxNLocator(nbins=5))
    panel.grid(axis="y",color="#E2E9ED",lw=.7)
    panel.set_axisbelow(True)
a,b,c,d,e,f,g,h=ax.flat
x=table("predictions").query("model=='test' and p>=10").groupby(["animal","date","area"]).W.mean().unstack()
dates=(x.CA3-x.DG).rename("gap").reset_index()
mice=dates.animal.unique()
a.axhline(0,color=ink,lw=.75)
for i,(_,t) in enumerate(dates.groupby("animal")):
    a.plot(i+np.arange(len(t))*.18-.18,t.gap,color=gray,lw=1.4)
for j,name in enumerate(["First","Second","Third"]):
    u=dates[dates.groupby("animal").cumcount()==j]
    a.scatter([list(mice).index(v)+.18*j-.18 for v in u.animal],u.gap,s=41,color=[rust,teal,ink][j],
              edgecolor="white",linewidth=.6,label=name,zorder=3)
a.set(xticks=range(7),xticklabels=[v[-2:] for v in mice],xlabel="Mouse",ylabel="Late-block gap (bits/s)")
a.legend(frameon=False,ncol=3,fontsize=8,loc="upper left")
s=table("stability").query("target=='gap'")
for i,(name,label,color) in enumerate([("early","Early",gray),("late","Late",teal),("pooled","Pooled",rust)]):
    v=s[s.split==name]
    b.bar(np.arange(5)+(i-1)*.245,v.icc,width=.23,color=color,label=label)
b.axhline(0,color=ink,lw=.7)
b.set(xticks=range(5),xticklabels=["5","10","12","15","High"],ylabel="Signed repeatability",xlabel="AR order")
b.legend(frameon=False,fontsize=8,ncol=3,loc="upper right")

scores=table("errors")
same=scores[scores["mode"]=="same"]
for name,label,color,mark in [("mean","Data",ink,"o"),("slow","Separate",gray,"v"),("joint","Joint",rust,"s"),
                               ("gain","Gain",teal,"^"),("residual","Local",purple,"D")]:
    q=same[(same.model==name)&(same.p!="high")].copy()
    q["p"]=q.p.astype(int)
    q=q.sort_values("p")
    c.plot(q.p,q.observed if name=="mean" else q.predicted,color=color,marker=mark,lw=1.8,
           ls="--" if name in ("gain","slow","residual") else "-",label=label)
c.axhline(0,color=ink,lw=.6)
c.set(xticks=[5,10,12,15],ylabel="CA3 minus DG in W (bits/s)",xlabel="AR order")
c.legend(frameon=False,ncol=2,fontsize=8,loc="upper right")
cross=table("cross").set_index("model")
names=["equal","gain","residual","joint"]
labels=["Equal","Gain","Local","Joint"]
d.bar(labels,100*cross.loc[names].reduction,color=[gray,teal,purple,rust],width=.65)
d.axhline(0,color=ink,lw=.7)
d.set(ylabel="MSE reduction vs zero (%)",xlabel="Covariance model")
for panel,metric in [(e,"distance"),(f,"gap")]:
    for mode,dx,col,label in [("same",-.18,teal,"Same date"),("future",.18,rust,"Later dates")]:
        q=scores[(scores["mode"]==mode)&(scores.p=="high")].set_index("model")
        vals=q.loc[["mean","slow"]+names,metric]
        panel.bar(np.arange(6)+dx,vals,width=.345,color=col,label=label)
    panel.set(xticks=range(6),xticklabels=["Mean","Separate"]+labels,ylabel="Mean absolute error (bits/s)")
    panel.tick_params(axis="x",labelsize=9)
    panel.legend(frameon=False,ncol=2,fontsize=8,loc="upper right")
for panel in (a,b,c,e,f):
    low,high=panel.get_ylim()
    panel.set_ylim(low,high+.30*(high-low))
def paired(panel,values,offset=0):
    pos=np.arange(2)+offset
    for v in values.to_numpy():
        panel.plot(pos,v,"o-",color=gray,alpha=.64,lw=1,ms=4)
    panel.plot(pos,values.mean().to_numpy(),"o-",color=rust,lw=2.7,ms=6)
    panel.axhline(0,color=ink,lw=.6)
    panel.set_xlim(-.28,offset+1.28)

def average(z):
    return z.groupby(["animal","date"]).mean().groupby("animal").mean()[["CA3","DG"]]

env=table("envelope").pivot(index=["animal","date","asset"],columns="area",values="improvement")
paired(g,average(env)*100)
g.set(xticks=[0,1],xticklabels=["CA3","DG"],ylabel="MSE reduction (%)")
pair=table("shanks").pivot(index=["animal","date","asset"],columns="area",values="both").dropna()
paired(h,average(pair))
paired(h,average(table("balanced").set_index(["animal","date","asset"])),2.1)
h.set(xticks=[0,1,2.1,3.1],xticklabels=["CA3","DG","CA3","DG"],
      xlabel="All clean units                Matched counts",ylabel="Residual cosine similarity")
fig.savefig(A/"gap.png",dpi=200,facecolor="white")
