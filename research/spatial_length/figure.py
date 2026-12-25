"""Rebuild the figure from the animal-level tables."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A=Path(__file__).resolve().parent
def get(name):
    return pd.read_csv(A/"results"/(name+".csv"))

ink="#19374b"
teal="#087f77"
rust="#bf5728"
muted="#778995"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#b2c3ca","axes.labelcolor":ink,"text.color":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold"})
fig,panels=plt.subplots(2,2,figsize=(11,7.25))
fig.subplots_adjust(top=.90,left=.095,bottom=.10,right=.972,wspace=.33,hspace=.56)
a,b,c,d=panels.ravel()
for ax in panels.ravel():
    ax.grid(axis="y",color="#e1ebee",lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
for ax,s in zip(panels.ravel(),["A   Separating CA3 groups by shank","B   CA3 correlations in 5-s windows",
                               "C   One unit per shank at matched size","D   Prediction in held-out mice"]):
    ax.set_title(s,loc="left",pad=14)
t=get("tetrad_animals").query("window=='same'")
for name,color,label in [("raw",muted,"All"),("clean",teal,"Screened"),("strict",rust,"Strict")]:
    r=t[t.cut==name][["neither","DG","CA3","both"]]
    a.plot(range(4),r.mean(),"-o",color=color,ms=5,label=label,lw=2)
a.set_xticks(range(4),["Random","DG only","CA3 only","Both"])
a.set_ylim(0,.10)
a.set_ylabel("Four-group discrepancy")
a.legend(frameon=False,ncol=3,loc="upper center",fontsize=9)
t=get("gradients").query("date=='paired' and area=='CA3' and cut=='clean' and window=='same'")
b.axhline(0,lw=1,color=muted)
for i,term in enumerate(["same","near"]):
    for j,(state,color) in enumerate([("NREM",teal),("REM",rust)]):
        q=t[(t.state==state)&(t.term==term)].groupby("animal").value.mean()
        k=i+.29*(j-.5)
        b.scatter(k+np.linspace(-.055,.055,len(q)),q,color=color,alpha=.68,s=27,label=state if i==0 else None)
        b.plot([k-.087,k+.087],[q.mean()]*2,color=ink,lw=2.5)
b.set_xticks([0,1],["Same − cross-shank (7)","200 − ≥400 µm (3)"])
b.set_ylabel("Difference in correlation")
b.set_xlim(-.45,1.45)
b.set_ylim(-.055,.107)
b.legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
p=get("controls_by_mouse").query("date=='paired' and order==5 and test=='shank'")
c.axhline(0,color=muted,lw=1)
for i,(term,color,label) in enumerate([("G",teal,"NREM regional contrast"),("I",rust,"CA3 state contrast")]):
    x=np.array([0,.67])+1.45*i
    q=p[p.term==term][["before","after"]]
    c.plot(x,q.values.T,"o-",color=color,lw=1,ms=3.4,alpha=.48)
    c.plot(x,q.mean(),"o-",color=color,lw=2.6,ms=5.2)
    c.text(x.mean(),.432,label,ha="center",color=color,fontsize=9)
c.set_xticks([0,.67,1.45,2.12],["Random","Separate","Random","Separate"])
c.set_xlim(-.38,2.5)
c.set_ylim(-.06,.47)
c.set_ylabel("Observed contrast (bits/s)")
x=get("mae").query("date=='paired' and part=='W' and order==5")
for j,(term,color,label) in enumerate([("G",teal,"NREM regional contrast"),("I",rust,"CA3 state contrast")]):
    v=x[x.term==term].set_index("model").loc[["flat","step","space","gain"],"mae"]
    d.bar(np.arange(4)+.18*(2*j-1),v,width=.335,color=color,label=label)
d.set_xticks(np.arange(4),["Uniform","Shank","Length","Prior gain"])
d.set_ylabel("Mean absolute error (bits/s)")
d.set_ylim(0,d.get_ylim()[1]*1.28)
d.legend(loc="upper right",frameon=False,fontsize=9)
fig.savefig(A/"spatial.png",dpi=220)
