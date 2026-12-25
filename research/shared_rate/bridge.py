"""Transfer synchronous CA3 quintile profiles to DG boundaries in another mouse."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from steps import aligned, BASIS, CUTS, jitter
from sensitivity import silence


def quantity(v):
    return 100*v.reshape(len(v),10,50).mean(2)


def align(v,k,s):
    cuts=np.stack([v[:,i:i+2].mean(1)-v[:,i-2:i].mean(1) for i in CUTS],axis=1)
    a,b=aligned(cuts,k,s)
    return (a-b).mean()


def prepare(r):
    with np.load(r["asset"]+".npz") as z:
        x=z["DG"]
        ca=z["CA3"].reshape(len(x),10,-1).mean(2)/.04
    quint=np.minimum(4,((rankdata(ca,method="average")-1)*5/ca.size).astype(int)).reshape(ca.shape)
    assert np.bincount(quint.ravel(),minlength=5).min()>0
    h=min(12,x.shape[2]//3)
    rng=np.random.default_rng(2501+int(r["asset"][:8],16))
    reps=[]
    for _ in range(12):
        groups=rng.permutation(x.shape[-1])[:3*h].reshape(3,h)
        for j in range(3):
            ai,_,ci=np.roll(groups,j,axis=0)
            coef=x[:,:,ai].sum(2).reshape(len(x),10,50).mean(-1)@BASIS.T
            k=np.abs(coef).argmax(1)
            s=np.sign(coef[np.arange(len(x)),k])
            c=x[:,:,ci]
            obs=quantity(silence(c.sum(2))[-1])
            null=np.mean([quantity(silence(jitter(c,rng))[-1]) for _ in range(16)],axis=0)
            reps.append((k,s,np.stack([obs,obs-null])))
    curve=np.mean([v for k,s,v in reps],axis=0)
    mean=curve.mean((1,2))
    profile=np.stack([curve[:,quint==i].mean(1)-mean for i in range(5)],axis=1)
    return dict(profile=profile,reps=reps,quint=quint,ca=ca,curve=curve,asset=r["asset"],animal=r["animal"])


def session(d,ref):
    def signed(v):
        return np.mean([align(v,k,s) for k,s,_ in d["reps"]])
    for j,term in enumerate(["raw","adjusted"]):
        outcome=d["curve"][j]
        pred=ref[j,d["quint"]]
        sham=np.roll(pred.reshape(-1,6,10),3,axis=1).reshape(pred.shape)
        actual=np.mean([align(v[j],k,s) for k,s,v in d["reps"]])
        aligned_pred=signed(pred)
        def explained(x):
            z=outcome-outcome.mean()
            return 100*(1-np.mean((z-(x-x.mean()))**2)/np.mean(z**2))
        yield dict(asset=d["asset"],animal=d["animal"],term=term,actual=actual,pred=aligned_pred,
                   residual=actual-aligned_pred,shift=signed(sham),r2=explained(pred),sham_r2=explained(sham),
                   ca_rate=signed(d["ca"]),**{f"q{i+1}":v for i,v in enumerate(d["profile"][j])})


if __name__=="__main__":
    rows=[r for r in json.load(open("pairs.json")) if r["area"]=="DG" and "CA3" in r["units"]]
    assert len(rows)==13
    data=[prepare(r) for r in rows]
    means={a:np.mean([d["profile"] for d in data if d["animal"]==a],axis=0) for a in sorted({r["animal"] for r in rows})}
    out=[]
    for d in data:
        ref=np.mean([v for a,v in means.items() if a!=d["animal"]],axis=0)
        out.extend(session(d,ref))
    s=pd.DataFrame(out)
    old=pd.read_csv("sensitivity.csv").query("scope=='all'").set_index("asset")
    for term,label in [("raw","long_raw"),("adjusted","long")]:
        t=s[s.term==term]
        assert np.allclose(t.actual,old.loc[t.asset,label],atol=1e-8)
    animal=s.groupby(["term","animal"]).mean(numeric_only=True).reset_index()
    print(animal.iloc[:,:9].round(3).to_string(index=False))
    print(animal.groupby("term").mean(numeric_only=True).round(4).to_string())
    for name,t in [("bridge_sessions",s),("bridge_animals",animal)]:
        t.to_csv(name+".csv",index=False,float_format="%.12g")
