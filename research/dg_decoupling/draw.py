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
fig.text(.035,.947,"Dentate gyrus   /   Synchrony rises as history predicts less",fontsize=20,weight="bold")
fig.text(.035,.903,"Seven held-out mice    •    Matched wake and NREM duration    •    Date averages within each mouse    •    Changes are NREM minus wake",fontsize=11)
for a in ax.ravel():
    a.grid(axis="y",color="#dce4ea",lw=.7)
    a.set_axisbelow(True)
    a.yaxis.set_major_locator(MaxNLocator(nbins=5))

z=pd.read_csv("observations.csv").query("group=='test'").groupby(["animal","date","state"])[["sync","own_r2"]].mean().groupby(level=["animal","state"]).mean()
for a,term,title,unit in zip(ax[0],["sync","own_r2"],["A    Simultaneous firing","B    Predicting later firing"],["Between-group correlation","Held-out history $R^2$"]):
    q=z[term].unstack()[["WAKE","NREM"]].values
    a.plot([0,1],q.T,"o-",color=grey,ms=4,lw=1.2,alpha=.8)
    a.plot([0,1],q.mean(0),"o-",color=ink,lw=3,ms=6,label="Mean")
    a.set(xticks=[0,1],xticklabels=["Wake","NREM"],xlim=(-.28,1.28),ylabel=unit)
    a.set_title(title)
    a.legend(frameon=False,loc="upper left" if term=="sync" else "upper right")
a=ax[0,2]
p=pd.read_csv("past_changes.csv").query("group=='test'").set_index("term")
lag=np.array([0,1,2,3,5,10])
for key,c in [("wake",orange),("nrem",dark)]:
    a.plot(.4*lag,p.loc[["c"+str(i) for i in lag],key],"o-",lw=2,ms=5,label=key.capitalize() if key=="wake" else "NREM",color=c)
a.set(xlabel="Absolute lag (s)",ylabel="Centred cross-correlation",xticks=[0,1,2,3,4])
a.set_title("C    Coactivity within 20 s")
a.legend(frameon=False)
a=ax[1,0]
a.axhline(0,color=ink,lw=.8)
for j,(key,c) in enumerate([("wake",orange),("nrem",dark)]):
    a.bar(np.arange(3)+(j-.5)*.36,p.loc[["full","between","within"],key],.34,color=c)
a.set(xticks=np.arange(3),xticklabels=["Total","Block mean","Within block"],ylabel="Contribution to history $R^2$")
a.set_title("D    Where prediction changes")
e=pd.read_csv("effects_summary.csv").query("group=='test' and order=='high'")
s=pd.read_csv("scores.csv").query("group=='test' and order=='high'")
for a,q,cat,keys,labels,title,unit in [
    (ax[1,1],e,"term",["actual","self_effect","gain_effect"],["Observed","Unit power","Shared gain"],"E    Spectral contributions","Mean change"),
    (ax[1,2],s,"model",["mean","sync","time","joint"],["Mean","Sync","Lags","Both"],"F    Early to late prediction","Mean absolute error")]:
    for i,(metric,c,label) in enumerate([("distance",ink,"Distance"),("W",plum,"Window")]):
        v=q[q.metric==metric].set_index(cat).loc[keys,"mean" if cat=="term" else "mae"]
        a.bar(np.arange(len(v))+(i-.5)*.36,v,.34,label=label,color=c)
    a.set(xticks=np.arange(len(keys)),xticklabels=labels,ylabel=unit)
    a.axhline(0,color=ink,lw=.8)
    a.set_title(title)
    a.legend(loc="lower left",bbox_to_anchor=(0,-.365),frameon=False,ncol=2,borderaxespad=0)
fig.text(.035,.025,"A–B  Each line is one mouse, with the mean in navy.      C–D  Post hoc diagnostics.      E–F  Orders 10, 12, 15 averaged. Window = distance at 2 s minus distance at 5 s.",fontsize=10)
fig.savefig("decoupling.png",dpi=170)
fig.savefig("preview.png",dpi=90)
