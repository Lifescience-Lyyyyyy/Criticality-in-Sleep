"""Render the audited summary tables. No source recordings required."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

A = Path(__file__).resolve().parent
dark, blue, orange, gray = "#162D44", "#007F86", "#C55625", "#697D90"
plt.rcParams.update({"font.size": 10, "text.color": dark, "axes.labelcolor": dark,
                     "xtick.color": dark, "ytick.color": dark, "axes.edgecolor": "#BDCAD5",
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    return pd.read_csv(A/"results"/(name+".csv"))


fig, axs = plt.subplots(2, 2, figsize=(11.3, 7.5),layout="constrained")
a,b,c,d = axs.ravel()
for ax,label in zip(axs.ravel(),["A    REM power in the 5–10 Hz band",
                                "B    CA3 window effect by fitted history",
                                "C    CA3 gain from balancing first-date blocks",
                                "D    Repeatability of W across REM dates"]):
    ax.set_title(label,loc="left",weight="bold",pad=12,fontsize=12)
    ax.grid(axis="y",color="#E2E9EF",linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axhline(0,color=dark,lw=.65)
names = ["raw","sham","residual","peak"]
labels = ["Original","Sham","Phase\nresidual","Peak\nattenuated"]
x = np.arange(4)
power = read("power")
for area,col,dx in [("DG",blue,-.18),("CA3",orange,.18)]:
    vals = power[power.area==area].set_index("signal").loc[names,"band"].values
    a.bar(x+dx,100*vals/vals[0],.34,color=col,label=area)
a.set(xticks=x,xticklabels=labels,ylabel="Power relative to original (%)",ylim=(0,140))
a.legend(frameon=False,ncol=2,loc="upper right")

t = read("order_dates").query("area=='CA3' and signal in ('raw','residual')")
for i,(name,col) in enumerate([("raw",dark),("residual",blue)]):
    v = t[t.signal==name].groupby("animal")[["5","projected","10"]].mean()
    pos = np.arange(3)+i*3.75
    b.plot(pos,v.values.T,color=col,lw=.9,alpha=.33,marker="o",ms=3)
    b.plot(pos,v.mean(),color=col,marker="o",lw=2.3,ms=5)
b.set_xticks([0,1,2,3.75,4.75,5.75],["5","5→10","10"]*2)
b.set(ylabel="Window effect W (bits/s)",xlabel="Original                              Phase residual")

scores = read("mae").query("area=='CA3' and target=='same' and history=='measured'")
for p,col,dx in [(5,dark,-.18),(10,blue,.18)]:
    v = scores[scores.order==p].set_index("signal").loc[names,"gain"]
    c.bar(x+dx,v,.34,color=col,label=f"Order {p}")
c.set(xticks=x,xticklabels=labels,ylabel="Reduction in MAE (bits/s)")
lo,hi = c.get_ylim()
c.set_ylim(lo,hi+.24*(hi-lo))
c.legend(frameon=False,ncol=2,loc="upper right")

s = read("repeatability").query("history=='measured'")
for i,(area,col) in enumerate([("DG",blue),("CA3",orange)]):
    for j,order in enumerate((5,10)):
        z = s[(s.area==area)&(s.order==order)].set_index("signal").loc[names]
        d.plot(x,z.icc,lw=1.8,marker="o" if j==0 else "s",ms=5,label=f"{area}  {order}",
               color=col,ls="-" if j==0 else "--")
d.set(xticks=x,xticklabels=labels,ylabel="Signed repeatability")
lo,hi = d.get_ylim()
d.set_ylim(lo,hi+.37*(hi-lo))
d.legend(frameon=False,ncol=2,loc="upper left",fontsize=9)
fig.savefig(A/"theta.png",dpi=200,facecolor="white")
