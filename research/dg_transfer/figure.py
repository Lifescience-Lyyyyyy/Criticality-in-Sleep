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
fig,ax=plt.subplots(2,3,figsize=(13.3,7.8))
fig.subplots_adjust(top=.835,left=.073,right=.983,bottom=.12,hspace=.63,wspace=.34)
fig.text(.035,.947,"Do within-mouse changes predict critical distance?",fontsize=20,weight="bold")
fig.text(.035,.902,"NREM minus waking    /    7 training mice    /    7 different test mice    /    Orders 10, 12 and 15 averaged",fontsize=11)
for a in ax.ravel():
    a.grid(axis="y",color="#dce4ea",lw=.7)
    a.set_axisbelow(True)
    a.yaxis.set_major_locator(MaxNLocator(nbins=5))
comp=pd.read_csv("components.csv")
z=comp.groupby(["group","animal","date","state"]).mean(numeric_only=True).groupby(
    level=["group","animal","state"]).mean()
a=ax[0,0]
a.set_title("A   Residual DG similarity",fontsize=12)
q=z.loc["test"].late.unstack()[["WAKE","NREM"]]
for _,r in q.iterrows():
    a.plot([0,1],r.values,"o-",color=grey,lw=1.3,ms=4)
a.plot([0,1],q.mean().values,"o-",color=dark,lw=3,ms=7)
a.set(xticks=[0,1],xticklabels=["Wake","NREM"],xlim=(-.27,1.27),ylabel="Late cosine, test mice")

dates=pd.read_csv("dates.csv").query("order=='high' and model=='reduced'")
for i,(metric,title) in enumerate([("distance","B   Distance change"),("W","C   Window change")]):
    a=ax[0,i+1]
    d=dates[dates.metric==metric]
    v=d.groupby("animal").mean(numeric_only=True)
    a.set_title(title,fontsize=12)
    a.axhline(v.null.mean(),ls="--",color=orange,lw=1.7,label="Training mean")
    t=d.sort_values("x")
    a.plot(t.x,t.forecast,color=dark,lw=2.2,label="Prediction")
    a.scatter(d.x,d.value,s=20,fc=grey,alpha=.55,ec="none")
    a.scatter(v.x,v.value,s=45,color=ink,ec="white",lw=.7,zorder=4,label="Mouse mean")
    a.set_xlabel("Early change in residual similarity")
    a.set_ylabel("Observed change (bits/s)")
    a.xaxis.set_major_locator(MaxNLocator(5))
a=ax[1,0]
a.set_title("D   Prediction error",fontsize=12)
v=pd.read_csv("transfer_scores.csv").query("order=='high' and model=='reduced'").set_index("metric").loc[["distance","W"]]
for j,(k,c,lab) in enumerate([("base",orange,"Mean"),("error",dark,"Prediction")]):
    b=a.bar(np.arange(2)+(j-.5)*.35,v[k],.32,color=c,label=lab)
    a.bar_label(b,fmt="%.3f",fontsize=9,padding=3)
a.set_xticks([0,1],["Distance","Window"])
a.set_ylim(0,max(v.base.max(),v.error.max())*1.27)
a.set_ylabel("Mean absolute error (bits/s)")

a=ax[1,1]
a.set_title("E   Measured vs residual",fontsize=12)
v=pd.read_csv("changes.csv").pivot(index="group",columns="metric",values="change").loc[["train","test","external"]]
labels=["DG\ntrain","DG\ntest","CA3\nexternal"]
a.axhline(0,c=ink,lw=.9)
for j,(x,c,label) in enumerate([(v['first']+v.second,plum,"Measured"),(v.remaining,dark,"Residual")]):
    a.bar(np.arange(3)+(j-.5)*.33,x,.30,color=c,label=label)
a.set_xticks(np.arange(3),labels)
a.set_ylabel("Normalized cross-product change")
a.legend(frameon=False,fontsize=9,ncol=2,loc="upper center",bbox_to_anchor=(.5,1.05),handlelength=1)
lo,hi=a.get_ylim()
a.set_ylim(lo,hi+.18*(hi-lo))

a=ax[1,2]
a.set_title("F   Added history information",fontsize=12)
h=pd.read_csv('history_mice.csv')
a.axhline(0,c=ink,lw=.8)
for j,g in enumerate(["train","test","external"]):
    u=h[h.group==g].pivot(index='animal',columns='state',values='peer')*100
    for _,r in u.iterrows():
        a.plot([j-.17,j+.17],[r.WAKE,r.NREM],"-o",c=grey,lw=.9,ms=3)
    a.plot([j-.17,j+.17],[u.WAKE.mean(),u.NREM.mean()],"o-",color=dark,lw=2.6,ms=6)
a.set_xticks(np.arange(3),labels)
a.set_ylabel("Incremental R² (percentage points)")
a.set_xlim(-.5,2.5)
fig.text(.035,.041,"B–D   Orange = training mean, teal = prediction. Small dots = dates, dark dots = mice.     F   Wake (left) to NREM (right) within each group.",fontsize=10)
fig.text(.035,.014,"References differ by group. External CA3 comes from four mice with simultaneous CA1 and retrosplenial cortex recordings.",fontsize=9,color="#536d80")
fig.savefig("transfer.png",dpi=165)
fig.savefig("preview.png",dpi=90)
