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
fig,ax=plt.subplots(2,3,figsize=(14.4,8.5))
fig.subplots_adjust(top=.835,left=.073,right=.983,bottom=.16,hspace=.65,wspace=.34)
fig.text(.035,.947,"Dentate gyrus   /   What carries over to another day?",fontsize=20,weight="bold")
fig.text(.035,.903,"7 held-out mice     /     17 later dates     /     Changes are NREM minus wake     /     High-order measures average orders 10, 12 and 15",fontsize=11)
for a in ax.ravel():
    a.grid(axis="y",color="#dce4ea",lw=.7)
    a.set_axisbelow(True)
    a.yaxis.set_major_locator(MaxNLocator(nbins=5))


def bars(a,labels,q,r,names,colors):
    for j,(v,c,name) in enumerate(zip((q,r),colors,names)):
        a.bar(np.arange(len(v))+(j-.5)*.37,v,.35,color=c,label=name)
    a.set_xticks(np.arange(len(labels)),labels)
    a.axhline(0,color=ink,lw=.75)


def leg(a):
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,frameon=False,
             fontsize=9,handlelength=1.3,columnspacing=1.15)


a=ax[0,0]
a.set_title("A    Across-mouse correlation")
z=pd.read_csv("repeatability.csv").set_index(["metric","order","term"])
u=z.loc[[("bands","5s","residual_tilt"),("bands","5s","both"),("distance","high","observed"),("W","high","observed")]]
bars(a,["D ratio","Sharing","Distance","Window"],u.same_r,u.r,["Same date","First to later"],[grey,ink])
a.set(ylim=(-1,1),ylabel="Pearson r")
leg(a)

v=pd.read_csv("predictions.csv").query("order=='high' and sample=='B'")
for a,metric,title in zip(ax[0,1:],["distance","W"],["B    Distance on later dates","C    Window effect on later dates"]):
    t=v[v.metric==metric].groupby("animal").mean(numeric_only=True)
    bars(a,[i[-2:] for i in t.index],t.residual,t.shared,["Residual D","Shared H"],[dark,orange])
    a.plot(np.arange(len(t)),t.observed,"o",ms=5,color=ink,label="Total")
    a.set_title(title)
    a.set_ylabel("Mean change per mouse")
    leg(a)

a=ax[1,0]
a.set_title("D    Repeatability of contributions")
u=z.loc[[(m,"high",k) for m in ["distance","W"] for k in ["residual","shared"]]]
bars(a,["D dist.","H dist.","D win.","H win."],u.same_r,u.r,["Same date","First to later"],[grey,ink])
a.set(ylim=(-1,1),ylabel="Pearson r")
leg(a)

a=ax[1,1]
a.set_title("E    Cancellation within dates")
q=pd.read_csv("cancellation.csv").query("order=='high'").pivot(index="sample",columns="metric",values="fraction")
q=q.loc[["A","B","forecast","signed"]]
bars(a,["Old","New","Dual","Signed"],100*q.distance,100*q.W,["Distance","Window"],[ink,plum])
a.set_ylabel("Share cancelled (%)")
leg(a)

a=ax[1,2]
a.set_title("F    Error on new blocks")
q=pd.read_csv("scores.csv").query("order=='high' and sample=='B'").pivot(index="model",columns="metric",values="mae")
q=q.loc[["mean","direct","dual","signed"]]
bars(a,["Mean","Direct","Dual","Signed"],q.distance,q.W,["Distance","Window"],[ink,plum])
a.set_ylabel("Mean absolute error")
leg(a)
fig.text(.035,.026,"A, D   Same-date estimates use disjoint blocks.     B, C   Total includes rate weighting.     E, F   Dual constrains slopes to [0, 1]. Signed retains negative slopes.",fontsize=10)
fig.savefig("repeat.png",dpi=170)
fig.savefig("preview.png",dpi=90)
