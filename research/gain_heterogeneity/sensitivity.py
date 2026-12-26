"""Exploratory checks of gain scaling, rate differences and profile stability."""
import numpy as np
import pandas as pd
from unitslope import read,label,times,BANDS,inner,two,T


def residual(g,r):
    r=r-r.mean()
    return g-np.outer(g@r,r)/(r@r) if r@r>0 else g


def main():
    old=pd.read_csv("loadings.csv").query("band=='fast'").set_index(["asset","sample","state"]).sort_index()
    paired,drift=[],[]
    gain={}
    for r in read("verified"):
        uid=r["asset"]
        ix=np.argsort(times(r))
        with np.load(uid+"_"+r["key"]+".npz") as z:
            y=z["DG"][ix].astype(float)
            x=z["CA3"][ix].mean(2)
        band=BANDS["fast"]
        a=np.fft.rfft(y,axis=1)[:,band,:]/T
        b=np.fft.rfft(x,axis=1)[:,band]/T
        p=2*(abs(b)**2).sum(1)
        cy=2*np.einsum("nb,nbk->nk",b.conj(),a).real
        sd=np.sqrt(np.var(y-y.mean(1,keepdims=True),axis=2,ddof=1).mean())
        scale=np.sqrt(p.mean())/sd
        idx=np.arange(len(y))
        halves=np.array_split(idx,2)
        g=two(cy*scale,p,idx)
        assert np.allclose(g,old.loc[(uid,r["sample"],r["state"]),["a","b"]].values.T)
        h=[two(cy*scale,p,t) for t in halves]
        blockrate=[y[t].mean((0,1)) for t in halves]
        local=[residual(w,q) for w,q in zip(h,blockrate)]
        dr=dict(label(r),change=inner(*(h[0]-h[1])),local_rate=inner(*(local[0]-local[1])))
        # Equal-gain null versus a centred gain learned on the opposite temporal half.
        early,late=[w.mean(0) for w in h]
        dr["transfer"]=2*inner(early,late)-.5*(inner(early,early)+inner(late,late))
        drift.append(dr)
        if r["sample"]=="paired":
            gain[uid,r["state"]]={"standard":g,"physical":g/scale,
                                    "rate":residual(g,y.mean((0,1)))}
    for r in read("verified"):
        if r["state"]!="REM":
            continue
        uid=r["asset"]
        for kind,a in gain[uid,"NREM"].items():
            b=gain[uid,"REM"][kind]
            paired.append(dict(asset=uid,animal=r["animal"],kind=kind,nrem=inner(*a),rem=inner(*b),
                           cross=(inner(a[0],b[1])+inner(a[1],b[0]))/2,original=inner(*(a-b))))
    d=pd.DataFrame(paired).groupby(["kind","animal"]).mean(numeric_only=True).reset_index()
    # Scale the NREM profile using the other six animals. Deviation is a cross-product, not an MSE.
    for i,r in d.iterrows():
        tr=d[(d.kind==r.kind)&(d.animal!=r.animal)]
        assert len(tr)==6
        k=tr.cross.mean()/tr.nrem.mean()
        d.loc[i,"scale"]=k
        d.loc[i,"scaled"]=r.rem+k*k*r.nrem-2*k*r.cross
    d.to_csv("scale_animals.csv",index=False)
    g=pd.DataFrame(drift).groupby(["sample","state","animal"]).mean(numeric_only=True)
    g.to_csv("time_animals.csv")
    print(d.groupby("kind").mean(numeric_only=True).round(7).to_string())
    print(g.groupby(["sample","state"]).mean().round(7).to_string())


if __name__=="__main__":
    main()
