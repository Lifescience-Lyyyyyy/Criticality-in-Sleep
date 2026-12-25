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
fig,panels=plt.subplots(2,2,figsize=(11.4,7.5))
fig.subplots_adjust(left=.093,right=.973,bottom=.093,top=.916,wspace=.34,hspace=.51)
a,b,c,d=panels.ravel()
titles=["A   Response to a 10-point power decrease","B   Change in gain per SD of background",
        "C   Held-out distance contrasts","D   Effect on prediction error"]
for ax,title in zip(panels.ravel(),titles):
    ax.grid(axis="y",color="#e1ebee",lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_title(title,loc="left",pad=14,fontsize=12)
slopes=get("mouse_slopes").query("variant=='main' and phase=='NREM'")
b.axhline(0,color=ink,lw=.85)
for i,(area,color) in enumerate([("DG",teal),("CA3",orange)]):
    g=slopes[slopes.area==area]
    p=g[g["sample"]=="reserve"][["low","high"]]
    x=np.array([0,.64])+1.48*i
    a.plot(x,p.values.T,"-o",ms=3,color=color,alpha=.48,lw=1)
    a.plot(x,p.mean(),"-o",ms=4.5,color=color,lw=2.8,label=area)
    for j,sample in enumerate(["reserve","paired","other"]):
        v=g[g["sample"]==sample].interaction
        pos=j+.31*(i-.5)
        b.scatter(pos+np.linspace(-.066,.066,len(v)),v,color=color,s=24,alpha=.75,label=area if j==0 else None)
        b.plot([pos-.1,pos+.1],[v.mean()]*2,lw=2.5,color=ink)
a.set_xticks([0,.64,1.48,2.12],["−1 SD","+1 SD","−1 SD","+1 SD"])
a.set_xlim(-.32,2.44)
a.set_ylabel("Rate response (Hz per unit)")
a.set_xlabel("Preceding 20-s relative slow power")
a.legend(frameon=False,ncol=2,fontsize=9,loc="upper right")
a.set_ylim(top=a.get_ylim()[1]*1.19)
b.set_xticks([0,1,2],["Reserve (7)","Paired (7)","Other dates (5)"])
b.set_ylabel("Change in response (Hz per unit)")
b.legend(frameon=False,ncol=2,fontsize=9,loc="upper right")
b.set_ylim(top=b.get_ylim()[1]+.045)
scores=get("errors").query("sample=='paired' and part=='total' and order==5")
for i,(term,color,label) in enumerate([("G",teal,"NREM regional contrast"),("I",orange,"CA3 state contrast")]):
    rows=scores[scores.term==term].set_index("model")
    q=rows.loc[["gain","fixed","vary","shift"],"mae"]
    c.bar(np.arange(4)+.18*(2*i-1),q,width=.329,color=color,label=label)
c.set_ylabel("Mean absolute error (bits/s)")
c.set_xticks(range(4),["Prior","Fixed","Varying","Shifted"])
c.set_ylim(0,c.get_ylim()[1]*1.32)
c.legend(fontsize=9,frameon=False,loc="upper left")
t=get("animals").query("sample=='paired' and order==5")
d.axhline(0,color=ink,lw=.9)
for j,(term,part,label) in enumerate([("G","early","G, 20→5 s"),("G","total","G, 20→2 s"),("I","total","I, 20→2 s")]):
    p=t[(t.term==term)&(t.part==part)]
    v=1000*((p.vary-p.clean).abs()-(p.fixed-p.clean).abs())
    d.scatter(j+np.linspace(-.11,.11,len(v)),v,color=teal if j<2 else orange,s=29,alpha=.78)
    d.plot([j-.14,j+.14],[v.mean()]*2,lw=2.6,color=ink)
d.set_xticks([0,1,2],["G, 20→5 s","G, 20→2 s","I, 20→2 s"])
d.set_xlim(-.42,2.42)
d.set_ylabel("Varying − fixed MAE (10⁻³ bits/s)")
d.set_xlabel("Negative values favour varying gain")
fig.savefig(A/"depth.png",dpi=220)
