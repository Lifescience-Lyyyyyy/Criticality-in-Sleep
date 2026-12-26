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
    return pd.read_csv(A/"results"/(name+".csv")).query("rule=='first'")


fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.2), layout="constrained")
a,b,c,d = axs.ravel()
for ax,label in zip(axs.ravel(),["A    Candidate phasic time across REM dates",
                                "B    Firing during candidate events",
                                "C    DG repeatability across dates",
                                "D    Predicting later DG window effects"]):
    ax.set_title(label, loc="left", weight="bold", pad=12, fontsize=12)
    ax.grid(axis="y", color="#E2E9EF", linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
q = read("dates").query("area=='DG' and order==5")
for i,(mouse,g) in enumerate(q.groupby("animal")):
    x = np.linspace(i-.27,i+.27,len(g))
    a.plot(x,100*g.fraction,"o-",ms=5,color=blue,lw=1.5)
    a.scatter(x[0],100*g.fraction.iloc[0],color=dark,zorder=3)
a.set_xticks(range(7),[s[-2:] for s in sorted(q.animal.unique())])
a.set(xlabel="Mouse   /   dark dot = first REM date",ylabel="Share of scored time (%)",ylim=(0,None))
v = read("dynamics").groupby(["metric","animal","date"])[["tonic","phasic"]].mean().groupby(["metric","animal"]).mean()
for i,(area,col) in enumerate(zip(["DG","CA3"],[blue,orange])):
    x = [i*2,i*2+.85]
    values = v.loc[area+"_Hz"]
    b.plot(x,values.values.T,color=col,alpha=.5,lw=1,marker="o",ms=3)
    b.plot(x,values.mean(),color=dark,lw=2.3,marker="o",ms=5)
b.set_xticks([0,.85,2,2.85],["DG\ntonic","DG\nphasic","CA3\ntonic","CA3\nphasic"])
b.set(ylabel="Mean firing rate (Hz)",xlim=(-.35,3.2))
z = read("stability").query("area=='DG' and order==5")
labels = ["Raw","Time-adjusted","Raw","50:50 mix"]
vals = [z[(z.cohort==g)&(z.measure==k)].icc.iloc[0] for g,k in [
    ("all","observed"),("all","adjusted"),("matched","observed"),("matched","equal")]]
c.bar([0,1,2.5,3.5],vals,width=.72,color=[gray,blue,gray,orange])
c.set_xticks([0,1,2.5,3.5],labels,fontsize=9)
c.axhline(0,color=dark,lw=.7)
c.set(ylabel="Signed repeatability",xlabel="All 7 mice                            Matched 6 mice")
c.axvline(1.75,color=gray,lw=.7,ls=":")
e = read("errors").query("area=='DG' and order==5").set_index("method")
values = e.loc[["mean","raw","balanced","conditional"],"mae"].values
bars = d.bar(range(4),values,width=.68,color=[gray,dark,orange,blue])
d.bar_label(bars,fmt="%.4f",padding=4,fontsize=9)
d.set_xticks(range(4),["Mean","Raw first\ndate","50:50 first\ndate","With later\nLFP"])
d.set(ylabel="Mean absolute error in W",ylim=(0,values.max()*1.24))
fig.savefig(A/"substates.png",dpi=200,facecolor="white")
