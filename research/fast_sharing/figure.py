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
fig,panels=plt.subplots(2,2,figsize=(11.6,7.75))
fig.subplots_adjust(left=.093,right=.973,bottom=.093,top=.916,wspace=.32,hspace=.52)
a,b,c,d=panels.ravel()
titles=["A   Synchronous firing at 0.55–4 Hz","B   Residual autocorrelation at 120–400 ms",
        "C   Cross-spectrum error at 0.55–4 Hz","D   Error in window effects, AR(5)"]
for ax,title in zip(panels.ravel(),titles):
    ax.grid(axis="y",color="#e1ebee",lw=.8,zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",pad=13,fontsize=12)
for ax in (a,b):
    ax.axhline(0,color=ink,lw=.75)
v=get("sharing_animals").query("sample=='paired' and band=='fast' and cut=='clean'")
m=get("memory_animals").query("sample=='paired' and cut=='clean' and lag=='mid'")
for i,(state,color) in enumerate([("NREM",teal),("REM",orange)]):
    x=np.array([0,1])+i*2.6
    g=v.loc[v.state==state,["shifted","aligned"]]
    a.plot(x,g.T,color=color,alpha=.4,lw=1,marker="o",ms=3.5)
    a.plot(x,g.mean(),color=color,lw=2.7,marker="o",ms=6)
    for j,area in enumerate(["DG","CA3"]):
        y=m[(m.state==state)&(m.area==area)].bias
        b.scatter(x[j]+np.linspace(-.12,.12,len(y)),y,color=color,s=27,alpha=.78)
        b.plot(x[j]+np.array([-.24,.24]),[y.mean()]*2,lw=2.6,color=ink)
    for ax in (a,b):
        ax.text(x.mean(),1.01,state,transform=ax.get_xaxis_transform(),color=color,ha="center",fontsize=9)
        ax.set_xlim(-.53,4.13)
        ax.set_xticks([0,1,2.6,3.6])
a.set(xticklabels=["Shifted","Aligned"]*2,ylabel="Band-limited correlation")
b.set(xticklabels=["DG","CA3"]*2,ylabel="Previous model − observed")
s=get("spectral_summary").query("band=='fast'")
for j,(model,name,color) in enumerate([("lag","Previous",slate),("sharing","Sharing only",teal),
                                      ("combined","Combined",orange)]):
    h=s[s.model==model].set_index(["sample","state"]).cross
    vals=h.loc[[("paired","NREM"),("paired","REM"),("other","NREM")]]
    c.bar(np.arange(3)+(j-1)*.24,vals,width=.22,label=name,color=color)
c.set(xticks=range(3),xticklabels=["NREM","REM","Other NREM"],ylabel="RMSE × 1,000")
e=get("errors").query("sample=='paired' and order==5")
for j,(model,name,color) in enumerate([("gain","Gain","#93b9cd"),("lag","Previous",slate),
                                      ("population","Population",teal),("residual","Residual","#9567a1"),
                                      ("combined","Combined",orange)]):
    h=e[e.model==model].set_index(["term","part"]).mae
    vals=h.loc[[("G","late"),("G","total"),("I","total")]]
    d.bar(np.arange(3)+(j-2)*.16,vals,width=.15,label=name,color=color)
d.set(xticks=range(3),xticklabels=["G, 5 to 2 s","G, 20 to 2 s","I, 20 to 2 s"],ylabel="Mouse MAE (bits/s)")
for ax in [c,d]:
    ax.set_ylim(0,ax.get_ylim()[1]*1.34)
    ax.legend(loc="upper center",ncol=3,frameon=False,fontsize=8.5,columnspacing=1)
fig.savefig(A/"fast.png",dpi=195,bbox_inches="tight",pad_inches=.23)
