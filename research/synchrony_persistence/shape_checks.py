"""Post-hoc checks of moment inequalities for positive mixtures of exponential decays."""
import json

import numpy as np

from analyse_st import R,O,table,REGIONS,STATES
from figures import INK,SEA,RUST,plt


def checks():
    original={r["id"]:np.array(r["gamma"])*r["bins"]/(r["bins"]-1)
              for r in json.loads((O/"off.json").read_bytes())}
    rows=json.loads((R/"transfer.json").read_bytes())
    meta={r["id"]:r for r in json.loads((O/"states.json").read_bytes())}
    results=[]
    fig,axes=plt.subplots(3,3,figsize=(12,8.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.975,top=.80,bottom=.095,wspace=.15,hspace=.23)
    fig.text(.057,.944,"Where the decay models miss the data",size=17,weight="bold")
    fig.text(.057,.897,"Training uses zero, 40 and 80 ms moments. Shading marks lags excluded from calibration. Curves average leave-one-out predictions.",size=10)
    for i,g in enumerate(REGIONS):
        for j,t in enumerate(STATES):
            block=[r for r in rows if r["region"]==g and r["magnitude"]==t]
            actual=[r for r in block if r["mode"]=="joint"]
            x=np.stack([original[r["original"]] for r in actual])
            a=np.array([1-1/r["fano"] for r in actual])
            rate=np.array([meta[r["original"]]["mean_count"] for r in actual])
            fano=np.array([r["fano"] for r in actual])
            ids=np.random.default_rng(320).integers(len(x),size=(5000,len(x)))
            first,second,third=x[ids,:3].mean(1).T
            r1,r2,r3=x[:,:3].mean(0)
            tests=[("shot",r1**2-a.mean()*r2,first**2-a[ids].mean(1)*second,x[:,0]**2-a*x[:,1]),
                   ("free",r1**2-r2,first**2-second,x[:,0]**2-x[:,1]),
                   ("rebound",r3-r2,third-second,x[:,2]-x[:,1])]
            for name,d,draws,each in tests:
                lo,hi=np.quantile(draws,[.025,.975])
                results.append(dict(region=g,state=t,test=name,n=len(x),estimate=d,low=lo,high=hi,
                                    positive=sum(each>0),above_fixed_gain=sum(fano>1+.9**2*rate)))
            ax=axes[i,j]
            ax.axvspan(100,410,color="#edf3f6")
            ax.axhline(0,color="#a6b4bf",lw=.7)
            ax.set_xlim(30,410)
            ax.set_xticks([40,120,200,280,360])
            lag=40*np.arange(1,11)
            ax.plot(lag,x.mean(0),"o-",ms=3,color=INK,label="Recorded",lw=1.9)
            for mode,col,label in [("single",RUST,"Single decay"),("mixture",SEA,"Two components")]:
                pred=[r["gamma"] for r in block if r["mode"]=="loo" and r["model"]==mode]
                assert len(pred)==len(x)
                ax.plot(lag,np.mean(pred,axis=0),ls="--" if mode=="single" else "-",color=col,label=label)
            if not i: ax.set_title(t)
            if not j: ax.set_ylabel(g+"   /   correlation",weight="bold")
    axes[2,1].set_xlabel("Lag  (ms)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc="upper left",
               bbox_to_anchor=(.05,.879),fontsize=9)
    fig.savefig(R.parent/"decays.png",dpi=180)
    plt.close(fig)
    table("shape_checks.csv",results,R)


if __name__=="__main__":
    checks()
