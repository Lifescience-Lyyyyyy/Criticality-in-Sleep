"""Animal-level DG gain and distance comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

A=Path(__file__).resolve().parent


def get(k):
    return pd.read_csv(A/"results"/(k+".csv"))


ink="#1a344c"
teal="#087e76"
rust="#b84d21"
blue="#527eae"
grey="#6a7d8d"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                    "axes.titleweight":"bold","axes.labelcolor":ink,"text.color":ink,
                    "axes.edgecolor":"#a3b4c1","xtick.color":ink,"ytick.color":ink})
fig,panels=plt.subplots(2,2,figsize=(11.6,7.8))
a,b,c,d=panels.ravel()
fig.subplots_adjust(hspace=.47,wspace=.29)
for ax,name in zip([a,b,c,d],["A   Reproducible DG gain dispersion","B   Change in the gain profile",
                              "C   DG response to shorter windows","D   DG prediction error by mouse"]):
    ax.set_title(name,loc="left",pad=14,fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dfebef",lw=.8)

s=get("contrasts").query("band=='fast' and term in ['NREM','REM']")
for j,(cut,color,title) in enumerate([("clean",teal,"All screened"),("rate",rust,"Rate-adjusted")]):
    q=s[s.cut==cut].pivot(index="animal",columns="term",values="value")[["NREM","REM"]]
    x=np.array([0,1])+j*2.6
    a.plot(x,q.T*1000,color=color,marker="o",ms=3,lw=1,alpha=.42)
    a.plot(x,q.mean()*1000,color=color,lw=2.5,marker="o",ms=6)
    a.text(x.mean(),1.01,title,transform=a.get_xaxis_transform(),color=color,ha="center",fontsize=9)
a.set(xticks=[0,1,2.6,3.6],xticklabels=["NREM","REM"]*2,xlim=(-.48,4.08),ylabel="Split covariance × 1,000")
u=get("scale_animals").query("kind=='standard'").set_index("animal")
v=get("time_animals")
t=v[v["sample"]=="paired"].pivot(index="animal",columns="state",values="change")
for i,p in enumerate([u.original,u.scaled,t.NREM,t.REM]):
    b.scatter(i+np.linspace(-.13,.13,7),p*1000,color=rust if i<2 else teal,s=24,alpha=.8)
    b.plot([i-.23,i+.23],[1000*p.mean()]*2,lw=2.5,color=ink)
b.axhline(0,color=ink,lw=.65)
b.set(xticks=range(4),xticklabels=["State","State after\nrescaling","Time in\nNREM","Time in\nREM"],ylabel="Difference cross-product × 1,000")
q=get("animals").query("order==5 and sample=='paired' and term=='DG_NREM'")
z=q[q.part=="late"].set_index("animal").sort_index()
x=np.arange(len(z))
c.plot(x,z.clean,"o",color=ink,ms=6,label="Observed")
c.plot(x,z.combined,"s",markerfacecolor="white",markeredgewidth=1.6,color=blue,ms=7,label="Previous")
c.plot(x,z.halves,"x",color=rust,ms=7,mew=1.8,label="Half-specific")
c.set(xticks=x,xticklabels=[m[-2:] for m in z.index],ylabel="5 to 2 s effect (bits/s)",xlabel="Held-out mouse")
c.set_ylim(top=c.get_ylim()[1]+.14*np.ptp(c.get_ylim()))
c.legend(loc="upper center",ncol=3,frameon=False,fontsize=9)
e=get("errors").query("order==5 and sample=='paired' and term=='DG_NREM'")
for j,(name,title,color) in enumerate([("combined","Previous",grey),("fastonly","Fast only",blue),
                                    ("stationary","Both bands",teal),("halves","Half-specific",rust)]):
    h=e[e.model==name].set_index("part").mae
    d.bar(np.arange(3)+.19*(j-1.5),h.loc[["early","late","total"]],width=.17,color=color,label=title)
d.set(xticks=range(3),xticklabels=["20 to 5 s","5 to 2 s","20 to 2 s"],ylabel="Mouse MAE (bits/s)",xlabel="NREM, AR(5)")
d.set_ylim(0,d.get_ylim()[1]*1.32)
d.legend(loc="upper left",ncol=2,frameon=False,fontsize=9)
fig.savefig(A/"gain.png",dpi=190,bbox_inches="tight",pad_inches=.22)
