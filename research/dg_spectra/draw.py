"""Render the released summaries from the directory containing the CSV files."""
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ink="#18324a"
dark="#086a75"
orange="#bd591b"
plum="#6d5595"
grey="#a3b3bf"
mpl.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
    "xtick.color":ink,"ytick.color":ink,"axes.edgecolor":"#a2b3be","axes.spines.right":False,
    "axes.spines.top":False,"axes.titlelocation":"left","axes.titlepad":12,"axes.titleweight":"bold"})
fig,ax=plt.subplots(2,3,figsize=(13.6,8.1))
fig.subplots_adjust(top=.835,left=.073,right=.983,bottom=.17,hspace=.65,wspace=.34)
fig.text(.035,.947,"Dentate gyrus   /   Spectral changes and out-of-sample forecasts",fontsize=20,weight="bold")
fig.text(.035,.903,"Seven test mice in A–D     /     NREM minus wake     /     5 s centring in B     /     Orders 10, 12 and 15 averaged in C–F",fontsize=11)
for a in ax.ravel():
    a.grid(axis="y",color="#dce4ea",lw=.7)
    a.set_axisbelow(True)
    a.yaxis.set_major_locator(MaxNLocator(nbins=5))

def pairs(a,labels,series):
    for j,(y,c,name) in enumerate(series):
        a.bar(np.arange(len(y))+(j-.5)*.37,y,.35,color=c,label=name)
    a.set_xticks(np.arange(len(labels)),labels)
    a.axhline(0,color=ink,lw=.8)
    a.legend(loc="lower center",bbox_to_anchor=(.5,-.367),frameon=False,ncol=2,borderaxespad=0,columnspacing=1.2,fontsize=9)

a=ax[0,0]
a.set_title("A    Per-spike spectrum")
b=pd.read_csv("single_bands.csv").query("group=='test'").pivot(index="term",columns="model",values="mean")
b=b.loc[["slow","fast","ratio"]]
pairs(a,["Slow","Fast","Ratio"],[(b.raw,grey,"Original"),(b.matched,dark,"Matched counts")])
a.set_ylabel("Mean log change")

a=ax[0,1]
a.set_title("B    Cross-shank prediction")
b=pd.read_csv("band_changes.csv").query("group=='test' and source=='5s'").set_index("term")
b=b.loc[["slow_excess","fast_excess","upper_excess"]]
pairs(a,["Slow","Fast","Above 2 Hz"],[(b.wake,orange,"Wake"),(b.nrem,dark,"NREM")])
a.set_ylabel("Explained share above shift")

a=ax[0,2]
a.set_title("C    Distance decomposition")
ms=[("distance",ink,"Distance"),("W",plum,"Window")]
b=pd.read_csv("contributions.csv").query("group=='test' and order=='high'").pivot(index="term",columns="metric",values="mean")
b=b.loc[["observed","rate","residual","shared"]]
pairs(a,["Total","Rate","Residual","Shared"],[(b[k],c,s) for k,c,s in ms])
a.set_ylabel("Change and contributions")

a=ax[1,0]
a.set_title("D    Gain for each test mouse")
b=pd.read_csv("errors.csv").query("order=='high' and group=='test'").copy()
b["gain"]=b["mean"]-b.ratio
g=b.pivot(index="animal",columns="metric",values="gain")
pairs(a,[q[-2:] for q in g.index],[(g[k],c,s) for k,c,s in ms])
a.set_ylabel("Reduction in absolute error")

a=ax[1,1]
a.set_title("E    Where the ratio generalizes")
z=pd.read_csv("scores.csv").query("order=='high' and model=='ratio'").pivot(index="group",columns="metric",values="gain")
z=z.loc[["test","extra_dates","challenge","single"]]
pairs(a,["Test","New dates","38","45"],[(z[k],c,s) for k,c,s in ms])
a.set_ylabel("Reduction in absolute error")

a=ax[1,2]
a.set_title("F    New mouse 45 by day")
z=pd.read_csv("forecasts.csv").query("order=='high' and group=='single'")
z=z.pivot(index=["date","metric"],columns="model",values="error")
u=(z["mean"]-z.ratio).unstack()
pairs(a,[x[-5:] for x in u.index],[(u[k],c,s) for k,c,s in ms])
a.set_ylabel("Reduction in absolute error")
fig.text(.035,.023,"Slow 0.05–0.50 Hz    •    Fast 0.55–2.00 Hz    •    Positive gains favor the frozen ratio model over the training mean. New dates are a subset of the test group.",fontsize=10)
fig.savefig("spectra.png",dpi=170)
fig.savefig("preview.png",dpi=90)
