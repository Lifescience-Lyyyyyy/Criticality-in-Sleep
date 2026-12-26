"""Only historical estimates are used to train and freeze the first-day models."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from redistribute import read,digest,phase,parts,tilt,correlation,population,gamma,STATES
from segments import regress

TERMS=["observed","rate","residual","shared"]
ID=["order","metric","animal"]


def freeze():
    a=pd.read_csv("attribution.csv")
    a=a[a.group.isin(["train","test"])].sort_values("date")
    rows,coefs=[],[]
    for (order,metric),v in a.groupby(["order","metric"]):
        train=v[v.group=="train"]
        x=train.groupby("animal")[TERMS].first()
        y=train[train.duplicated("animal")].groupby("animal")[TERMS].mean()
        first=v[v.group=="test"].drop_duplicates("animal").set_index("animal")
        assert len(x)==len(y)==len(first)==7 and x.index.equals(y.index)
        assert not set(x.index)&set(first.index)
        dx=x-x.mean()
        slope=(dx*(y-y.mean())).sum()/(dx**2).sum()
        gain=slope.clip(0,1)
        for k in TERMS:
            coefs.append(dict(order=order,metric=metric,term=k,initial=x[k].mean(),
                later=y[k].mean(),slope=slope[k],transfer=gain[k]))
        for mouse,q in first.iterrows():
            z=q[TERMS].astype(float)-x.mean()
            base=y.observed.mean()
            d=z.residual*gain.residual
            h=z.shared*gain.shared
            rows.append(dict(order=order,metric=metric,animal=mouse,initial_date=q.date,
                mean=base,direct=base+z.observed*gain.observed,D=base+d,H=base+h,dual=base+d+h,
                full=base+z.residual+z.shared,half=base+.5*(z.residual+z.shared),
                predicted_D=y.residual.mean()+d,predicted_H=y.shared.mean()+h,rate_mean=y.rate.mean()))
    f=pd.DataFrame(rows)
    assert np.allclose(f.dual,f.predicted_D+f.predicted_H+f.rate_mean)
    pd.DataFrame(coefs).to_csv("coefficients.csv",index=False)
    f.to_csv("frozen.csv",index=False)
    print("Frozen first-date predictions",len(f))


def build():
    design,signals,entries=[],[],[]
    for q in read("replicate"):
        with np.load(q["asset"]+".npz") as f:
            x,field=f["DG"],f["field"]
        assert digest(x)==q["DG"] and digest(field)==q["field"]
        meta={k:q[k] for k in ("animal","date","asset")}
        z=[regress(v.astype(float),phase(p),np.arange(20)%2==1) for v,p in zip(x,field)]
        truth=[population(t,6).mean(0) for t in z]
        r=x.mean((1,2))
        active=(r>0).all(0)
        for index,sec in enumerate((5,2),1):
            d,h,g,info=map(list,zip(*(parts(z[i],r[i],sec,np.array(q["shank"])) for i in range(2))))
            for i in range(2):
                off=r[i]==0
                d[i][:,off]=d[1-i][:,off]
                h[i][:,off]=h[1-i][:,off]
                signals.append(dict(meta,state=STATES[i],seconds=sec,**info[i],
                        residual_tilt=tilt(d[i][:,active].mean(1))))
            shared=[g[i][:,None]/(1-h[i]) for i in range(2)]
            for a,b,c in product(range(2),repeat=3):
                mix="".join("WN"[i] for i in (a,b,c))
                power=(r[a]*d[b]*shared[c]).mean(1)
                vec=correlation(power,np.ones_like(power),20)
                if a==b==c:
                    assert np.allclose(vec,gamma(truth[a][index],20)[:15],atol=1e-11,rtol=0)
                for p,t in ((5,10),(12,15)):
                    k="repeat"+str(len(entries))
                    design.append(dict(meta,id=k,seconds=sec,mix=mix))
                    entries.append(dict(id=k,bins=10000,width_ms=40,gamma=vec.tolist(),order=p,
                        alternate_order=t,residual_5=None,residual_10=None,residual_12=None,residual_15=None))
    entries.extend(dict(v,id="check_"+v["id"]) for v in read("spectra")[:8])
    assert len(entries)==808
    pd.DataFrame(design).to_csv("layout.csv",index=False)
    pd.DataFrame(signals).to_csv("markers.csv",index=False)
    Path("retest.json").write_text(json.dumps(entries,allow_nan=False,separators=(",",":"))+"\n")
    print("Verified both states at 2/5 s through 15 lags. Total fits",2*len(entries))


if __name__=="__main__":
    freeze()
    build()
