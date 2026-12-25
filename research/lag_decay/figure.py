"""Draw individual animals and keep model errors on a common scale."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

A=Path(__file__).resolve().parent
def get(name):
    return pd.read_csv(A/"results"/(name+".csv"))

ink="#183249"
teal="#067d72"
orange="#b74d1c"
slate="#576b7d"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#b2c3ca","axes.labelcolor":ink,"text.color":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold"})
fig,panels=plt.subplots(2,2,figsize=(11.6,7.75))
fig.subplots_adjust(left=.093,right=.973,bottom=.093,top=.916,wspace=.32,hspace=.52)
a,b,c,d=panels.ravel()
titles=["A   Shared power in the 0.20–0.50 Hz band","B   Timing of DG and CA3 fluctuations",
        "C   Removing within-region shared power","D   Held-out error in window effects"]
for ax,title in zip(panels.ravel(),titles):
    ax.grid(axis="y",color="#e1ebee",lw=.8,zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",pad=12,fontsize=12)

power=get("power_animals").query("sample=='paired' and cut=='clean'")
timing=get("timing").query("sample=='paired' and link=='DG_CA3'")
for i,(state,color) in enumerate([("NREM",teal),("REM",orange)]):
    p=power[power.state==state].pivot(index="animal",columns="area",values="fraction")[["DG","CA3"]]*100
    x=np.array([0,1])+i*2.5
    a.plot(x,p.T,color=color,alpha=.35,lw=1,marker="o",ms=3.6)
    a.plot(x,p.mean(),color=color,lw=2.7,marker="o",ms=7)
    a.text(x.mean(),1.01,state,ha="center",transform=a.get_xaxis_transform(),color=color,fontsize=9)
    v=timing[timing.state==state].groupby("animal").mean(numeric_only=True)
    y=v[["c"+str(j) for j in range(11)]]
    b.plot(np.arange(-5,6)*.2,y.mean(),color=color,marker="o",ms=4,lw=2,label=state)
a.set(xticks=[0,1,2.5,3.5],xticklabels=["DG","CA3"]*2,ylabel="Shared fraction (%)",xlim=(-.45,3.95))
b.axvline(0,color=ink,lw=.8,ls="--",zorder=0)
b.axhline(0,color=ink,lw=.6,zorder=0)
b.set(xlabel="Lag (s)     + means CA3 later",ylabel="Band-limited correlation",xticks=[-1,-.5,0,.5,1])
b.legend(loc="upper right",frameon=False,fontsize=9)

animals=get("animals").query("sample=='paired' and order==5 and part=='late'")
terms=["DG_NREM","CA3_NREM","CA3_REM","G","I"]
c.axhline(0,color=ink,lw=.8,zorder=0)
for i,term in enumerate(terms):
    q=animals[animals.term==term]
    v=q.full-q.remove
    c.scatter(i+np.linspace(-.12,.12,len(v)),v,color=slate,s=21,alpha=.63)
    c.plot([i-.22,i+.22],[v.mean()]*2,color=ink,lw=2.7)
c.set(xticks=range(5),xticklabels=["DG\nNREM","CA3\nNREM","CA3\nREM","G","I"],ylabel="Full − removed (bits/s)")
c.set_xlabel("5 to 2 s window effect, AR(5)")
errors=get("errors").query("sample=='paired' and order==5")
points=[("G","late"),("G","total"),("I","total")]
for j,(model,name,color) in enumerate([("gain","Prior",slate),("amplitude","Amplitude","#88b9cc"),
                                     ("decay","+ Decay",teal),("lag","+ Lag",orange)]):
    h=errors[errors.model==model].set_index(["term","part"]).mae
    d.bar(np.arange(3)+(j-1.5)*.19,h.loc[points],width=.17,label=name,color=color)
d.set(xticks=range(3),xticklabels=["G, 5 to 2 s","G, 20 to 2 s","I, 20 to 2 s"],ylabel="Mouse MAE (bits/s)")
d.set_ylim(0,d.get_ylim()[1]*1.28)
d.legend(loc="upper center",ncol=2,frameon=False,fontsize=9)
d.set_xlabel("Seven held-out mice, AR(5)")
fig.savefig(A/"lag.png",dpi=190,bbox_inches="tight",pad_inches=.22)
