"""Plot equal-weight animal summaries without using the recordings."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A = Path(__file__).resolve().parent
R = A/"results"
ink,grey = "#162e40","#536e82"
colors = {"DG":"#006e74","CA3":"#c05a25"}
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":grey,"ytick.color":grey,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#aec0ce"})
m = pd.read_csv(R/"animals.csv").query("day=='combined' and subset=='all'")
a = pd.read_csv(R/"aligned_animals.csv").query("day=='combined' and subset=='all'")
z = pd.read_csv(R/"fields_animals.csv").query("day=='combined'")
fig,axes = plt.subplots(2,2,figsize=(12,8.6))
fig.subplots_adjust(left=.092,right=.976,bottom=.126,top=.835,wspace=.275,hspace=.56)
fig.text(.039,.937,"DG and CA3 responses to a slow-wave reference in NREM",fontsize=17,weight="bold")
fig.text(.04,.895,"38 simultaneous recordings   /   7 mice   /   20 s blocks   /   Thin lines show mice, bold marks show means",color=grey,fontsize=10.5)
fig.legend(handles=[Line2D([],[],lw=3,marker="o",label=k,c=c) for k,c in colors.items()],
           loc="upper right",bbox_to_anchor=(.98,.967),frameon=False,ncol=2)
for ax,title in zip(axes.flat,["A   Response to lower relative delta power",
        "B   Split populations in the same 5 s interval","C   Controls across a 1 s gap","D   Residual correlation over time"]):
    ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=11)
    ax.grid(axis="y",color="#e5edf2",lw=.8)
    ax.set_axisbelow(True)
    ax.axhline(0,color="#879eae",lw=.8)
    ax.tick_params(length=0,pad=6)

ax = axes[0,0]
g = m[m.reference=="relative"].pivot(index="animal",columns="area",values="scaled")[list(colors)]*1000
ax.plot([0,1],g.T,color="#b0bfc8",lw=1.2)
for i,(area,color) in enumerate(colors.items()):
    ax.scatter([i]*len(g),g[area],color=color,s=22,zorder=3)
    ax.hlines(g[area].mean(),i-.12,i+.12,color=color,lw=3,zorder=4)
    ax.text(i+(-.17 if not i else .17),g[area].mean(),f"{g[area].mean():.2f}",
            ha="right" if not i else "left",va="center",weight="bold",color=color)
ax.set(xlim=(-.57,1.57),xticks=[0,1],xticklabels=list(colors),ylabel="Normalized slope  ×  1,000",ylim=(-.8,30))

for area,color in colors.items():
    raw = m[m.area==area].pivot(index="animal",columns="reference",values="net")
    aligned = a[a.area==area].pivot(index="animal",columns="model",values="net")
    fields = z[z.area==area].set_index("animal")
    panels = [raw[["raw","relative","joint"]].join(aligned.both_full),
              aligned[["original","joint","both"]].join(fields.both.rename("aligned")),
              aligned[["gap0","gap1","gap2","gap3"]]]
    for ax,values in zip(axes.flat[1:],panels):
        xx = np.arange(4)+(-.038 if area=="DG" else .038)
        ax.plot(xx,values.T,lw=.9,color=color,alpha=.23)
        ax.plot(xx,values.mean(),marker="o",lw=2.25,ms=5.7,markeredgecolor="white",markeredgewidth=.6,c=color)
        ax.set(xlim=(-.3,3.3),xticks=range(4),ylabel="Correlation minus shifted control")
axes[0,1].set_xticklabels(["Raw","Field","Field +\nother area","Both field\nfeatures + area"])
axes[1,0].set_xticklabels(["5 s controls","Area split","Area split\n+ log power","All split\n+ log power"])
axes[1,1].set(xticklabels=["0","1","2","3"],xlabel="Gap between two 1 s intervals (s)")
fig.text(.04,.046,"Field = relative delta power. Panel C uses two 2 s intervals. Panel D controls only the other area's simultaneous firing.",color=grey,fontsize=9.8)
fig.savefig(A/"reference.png",dpi=185)
