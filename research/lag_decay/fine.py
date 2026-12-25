"""Exploratory interpolation of the frozen DG/CA3 timing curves; no distance refit."""
import numpy as np
import pandas as pd
from spectra import corr,read,label,BAND,F
from assess import flip

MS=np.arange(-1000,1001,10)
ROT=np.exp(2j*np.pi*MS[:,None]/1000*F)


def curves():
    units=pd.read_csv("units.csv").query("clean")
    rows=[]
    for r in read("verified"):
        uid=r["asset"]
        with np.load(uid+"_"+r["key"]+".npz") as z:
            for link,cut in [("DG_CA3","clean"),("strict","strict")]:
                series=[]
                for a in ("DG","CA3"):
                    mask=units[(units.asset==uid)&(units.area==a)][cut].values
                    series.append(np.fft.rfft(z[a][:,:,mask].mean(2),axis=1)[:,BAND])
                x,y=series
                for control,v in [("aligned",y),("shifted",np.roll(y,len(y)//2,axis=0))]:
                    rows.append(dict(label(r),link=link,control=control,
                                     **{str(t):c for t,c in zip(MS,(ROT@corr(x,v)).real)}))
    d=pd.DataFrame(rows)
    k=["asset","sample","state","link"]
    prior=pd.read_csv("timing.csv").set_index(k)
    g=d[d.control=="aligned"].set_index(k)
    assert np.allclose(g[MS[::20].astype(str)],prior.loc[g.index,["c"+str(i) for i in range(11)]],atol=1e-12,rtol=0)
    return d


if __name__=="__main__":
    keys=["sample","state","link","control"]
    t=curves().groupby(keys+["animal"])[MS.astype(str)].mean()
    out=[]
    summary=[]
    for key,g in t.groupby(keys):
        sample,state,link,control=key
        ref="reserve" if state=="NREM" else "paired"
        train=t.loc[ref,state,link,"aligned"]
        rows=[]
        for i,s in g.iterrows():
            mouse=i[-1]
            tr=train.drop(index=mouse)
            assert len(tr)==6
            best=tr.mean().idxmax()
            rows.append(dict(zip(keys,key),animal=mouse,test_ms=int(s.idxmax()),train_ms=int(best),
                             gain=s[best]-s["0"],asym=s["400"]-s["-400"]))
        out.extend(rows)
        f=pd.DataFrame(rows)
        summary.append(dict(zip(keys,key),n=len(f),peak_ms=int(g.mean().idxmax()),
                       train_min=f.train_ms.min(),train_max=f.train_ms.max(),
                       mean_gain=f.gain.mean(),wins=(f.gain>0).sum(),asym=f.asym.mean(),
                       positive=(f.asym>0).sum(),p_flip=flip(f.asym.values)))
    pd.DataFrame(out).to_csv("fine_animals.csv",index=False)
    s=pd.DataFrame(summary)
    s.to_csv("fine_summary.csv",index=False)
    print(s.query("link=='DG_CA3'").round(5).to_string(index=False))

    # Compare only recording dates with both regions available for each statistic.
    power=pd.read_csv("power.csv")
    paired=[]
    for cut,part in power.groupby("cut"):
        for stat in ["shared","across","fraction"]:
            if cut=="strict" and stat=="fraction":
                continue
            m=part.pivot(index=["sample","state","animal","asset"],columns="area",values=stat).dropna()
            for (sample,state),g in m.groupby(["sample","state"]):
                f=g.groupby("animal").mean()
                v=(f.DG-f.CA3).values
                paired.append(dict(sample=sample,state=state,cut=cut,stat=stat,n=len(f),dates=len(g),
                        DG=f.DG.mean(),CA3=f.CA3.mean(),diff=v.mean(),positive=(v>0).sum(),p_flip=flip(v)))
    pd.DataFrame(paired).to_csv("paired_power.csv",index=False)
    tests=pd.read_csv("spectral_animals.csv").query("band=='target'")
    for key,v in tests.groupby(["sample","state"]):
        q=v.pivot(index="animal",columns="model",values="cross")
        print(key,len(q),"cross wins vs decay",sum(q.lag<q.decay),"vs amplitude",sum(q.lag<q.amplitude))

    p=pd.read_csv("parameters.csv")
    p["rho"]=p.X/np.sqrt(p.D*p.C)
    print(p.groupby(["model","state"]).rho.agg(["min","max",lambda x:sum(x>=1-1e-9)]).round(6))

    # What lag does the fitted response kernel actually predict in this frequency band?
    from joint import GRID,kernels
    pk=[]
    for r in p.itertuples():
        j,=np.flatnonzero((GRID==[r.tau_DG,r.tau_CA3,r.lag_s]).all(axis=1))
        z=kernels()[j,2,3:]*r.X
        curve=(ROT@z).real
        pk.append(MS[curve.argmax()])
    p["band_peak_ms"]=pk
    p[["test","state","model","rho","band_peak_ms"]].to_csv("kernel_timing.csv",index=False)
