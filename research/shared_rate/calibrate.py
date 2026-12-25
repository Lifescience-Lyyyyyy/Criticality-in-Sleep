"""Compare animal transfer and within-session calibration on identical later DG blocks."""
import json
import numpy as np
import pandas as pd
from bridge import prepare, align


def held(d,ref):
    n=len(d["ca"])//2
    assert n==24
    x=d["ca"]
    cuts=np.quantile(x[:n],[.2,.4,.6,.8])
    idx=np.digitize(x,cuts)
    out=[]
    for j,term in enumerate(["raw","adjusted"]):
        def alignment(v):
            return np.mean([align(v,k[n:],s[n:]) for k,s,z in d["reps"]])
        a,b=[np.mean([align(z[j,t],k[t],s[t]) for k,s,z in d["reps"]]) for t in (slice(0,n),slice(n,None))]
        early,late=np.split(d["curve"][j],2)
        own=np.array([early[idx[:n]==i].mean() for i in range(5)])
        assert np.isfinite(own).all()
        for model,v in [("trained_elsewhere",ref[j]+early.mean()),("calibrated",own)]:
            pred=v[idx[n:]]
            shift=np.roll(pred.reshape(-1,6,10),3,axis=1).reshape(pred.shape)
            def skill(p):
                return 100*(1-np.mean((late-p)**2)/np.mean((late-early.mean())**2))
            out.append(dict(asset=d["asset"],animal=d["animal"],term=term,model=model,early=a,late=b,
                            pred=alignment(pred),remaining=b-alignment(pred),shift=alignment(shift),
                            skill=skill(pred),shift_skill=skill(shift)))
    return out


if __name__=="__main__":
    rows=[r for r in json.load(open("pairs.json")) if r["area"]=="DG" and "CA3" in r["units"]]
    data=[]
    for r in rows:
        data.append(prepare(r))
        print("Prepared",len(data),flush=True)
    means={a:np.mean([d["profile"] for d in data if d["animal"]==a],axis=0) for a in sorted({r["animal"] for r in rows})}
    out=[]
    for d in data:
        ref=np.mean([v for a,v in means.items() if a!=d["animal"]],axis=0)
        out.extend(held(d,ref))
    z=pd.DataFrame(out)
    original=pd.read_csv("bridge_sessions.csv").set_index(["asset","term"])
    assert np.allclose((z.early+z.late)/2,original.loc[list(zip(z.asset,z.term)),"actual"])
    by=z.groupby(["term","model","animal"]).mean(numeric_only=True)
    print(by.groupby(level=[0,1]).mean().round(4).to_string())
    print(by.xs(("adjusted","calibrated")).round(4).to_string())
    print((by>0).groupby(level=[0,1]).sum())
    z.to_csv("calibration.csv",index=False,float_format="%.12g")
