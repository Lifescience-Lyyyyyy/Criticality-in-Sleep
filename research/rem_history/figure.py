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


fig,axs = plt.subplots(3,2,figsize=(11.2,10),layout="constrained")
colors = {"test":dark,"short":gray,"feedback":"#A65888","slow":blue,"both":orange,"mean":"#616949"}
models = ["short","feedback","slow","both"]
labels = ["Short","Delay","Slow","Both"]
for ax,title in zip(axs.flat,["A    CA3 excess over AR(5)","B    DG excess over AR(5)",
                             "C    Held-out correlation error, 240–400 ms","D    Held-out window response by order",
                             "E    Distance prediction error","F    Window response prediction error"]):
    ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y",lw=.7,color="#E2E9EF")
    ax.set_axisbelow(True)

shape = read("shape")
for ax,area in zip(axs[0],["CA3","DG"]):
    g = shape[shape.area==area]
    for s,color in [(5,blue),(2,orange)]:
        z = g[(g.correction=="none")&(g.seconds==s)]
        x = z.lag*40
        ax.plot(x,z.early,"o-",color=color,lw=2,ms=4,label=f"{s} s early")
        ax.plot(x,z.late,"s--",color=color,lw=1.5,ms=4,label=f"{s} s late")
        null = g[(g.correction=="expected")&(g.seconds==s)]
        ax.plot(x,(null.early+null.late)/2,":",color=color,lw=1.7,label=f"{s} s null")
    ax.axhline(0,lw=.6,color=dark)
    ax.set(xticks=x,xlabel="Lag (ms)",ylabel="Excess autocorrelation")
    lo,hi=ax.get_ylim()
    ax.set_ylim(lo,hi+.45*(hi-lo))
    ax.legend(frameon=False,ncol=3,fontsize=8.5,loc="upper left",columnspacing=1)

c,d=axs[1]
lag = read("lag_errors")
for area,col,offset in [("CA3",blue,-.18),("DG",orange,.18)]:
    z=lag[lag.area==area].set_index("model").loc[models]
    c.bar(np.arange(4)+offset,z.late_mse*1000,.35,color=col,label=area)
c.set_xticks(np.arange(4),labels)
c.set(ylabel="Mean squared error (× 10⁻³)")
c.legend(frameon=False)
mean = read("averages")
for area,style in [("CA3","-"),("DG","--")]:
    for name,marker in [("test","o"),("both","s")]:
        z=mean[(mean.area==area)&(mean.model==name)].sort_values("p")
        d.plot(z.p,z.W,lw=1.8,color=colors[name],marker=marker,ms=5,ls=style,
               label=area+(" data" if name=="test" else " combined"))
d.set(xlabel="AR order",xticks=[5,10,12,15],ylabel="Mean W (bits/s)")
d.legend(frameon=False,ncol=2,loc="upper right",fontsize=8)
lo,hi=d.get_ylim()
d.set_ylim(lo,hi+.35*(hi-lo))
score = read("errors_multi").groupby(["model","order"])[["distance","window"]].mean()
for ax,metric in zip(axs[2],["distance","window"]):
    for name,label in zip(["mean","short","slow","both"],["Other mice","Short","Slow","Combined"]):
        y=score.loc[name,metric]
        ax.plot(y.index,y,color=colors[name],lw=1.9,ls="--" if name in ("mean","slow") else "-",
                marker="o" if name!="slow" else "s",ms=4,label=label)
    ax.set(xticks=[5,10,12,15],xlabel="AR order",ylabel="MAE (bits/s), areas averaged")
    lo,hi=ax.get_ylim()
    ax.set_ylim(0,hi*1.34)
    ax.legend(frameon=False,ncol=2,loc="upper right",fontsize=8)
fig.savefig(A/"history.png",dpi=200,facecolor="white")
