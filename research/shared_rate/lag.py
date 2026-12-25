"""Strictly past-only cross-area prediction. Animal-held-out moment fits."""
import json
from itertools import product
import numpy as np
import pandas as pd
from history import score

# 0=target, 1:4 local rate history, 4:7 reference region history
models={"base":[1,2],"local":[1,2,3],"near":[1,2,4,5],"near_local":[1,2,3,4,5],
        "remote":[1,2,4,5,6],"full":[1,2,3,4,5,6]}


def recent_and_old(v,mode):
    # v is split x block x 500 bins of 40 ms.
    n=v.shape[1]
    early=v[:,:n//2].reshape(len(v),n//2,10,50).mean(-1)
    scale=early.std((1,2),keepdims=True)
    assert scale.min()>0
    if mode=="other_blocks":
        m=v.mean(2,keepdims=True)
        z=(v-(m.sum(1,keepdims=True)-m)/(n-1))/scale
    else:
        z=(v[:,n//2:]-early.mean((1,2),keepdims=True))/scale
    bins=z.reshape(len(z),z.shape[1],10,50)
    y=bins.mean(-1)
    older=np.stack([y[:,:,j:j+5] for j in range(4)]).mean(0)
    return np.stack([y[:,:,5:],bins[:,:,4:9,-10:].mean(-1),y[:,:,4:9],older],axis=-1)


def population(x,h,seed):
    rng=np.random.default_rng(seed)
    ids=np.stack([rng.permutation(x.shape[2])[:2*h] for _ in range(12)]).reshape(-1,h)
    return np.stack([x[:,:,ix].mean(2) for ix in ids])


def design(y,p,seed,mode):
    h=min(10,y.shape[-1]//2,p.shape[-1]//2)
    assert h>=5
    a=recent_and_old(population(y,h,seed),mode)
    b=population(p,h,seed+181) if mode=="matched" else p.mean(2)[None]
    b=recent_and_old(b,mode)[:,:,:,1:]
    b=np.broadcast_to(b,a.shape[:-1]+(3,))
    d=np.concatenate([a,b],axis=-1).reshape(-1,7)
    c=d.T@d
    if mode=="offset":
        # Average all block derangements, preserving the three CA1 lags together.
        other=(b.sum(axis=1,keepdims=True)-b)/(b.shape[1]-1)
        cross=a.reshape(-1,4).T@other.reshape(-1,3)
        c[:4,4:]=cross
        c[4:,:4]=cross.T
    return c/c[0,0]


def evaluation(tr,te):
    s={k:100*score(tr,te,cols) for k,cols in models.items()}
    own=s["local"]-s["base"]
    left=s["full"]-s["remote"]
    return dict(**s,own=own,left=left,reduction=own-left,after_near=s["near_local"]-s["near"],
                other=s["remote"]-s["base"],other_unique=s["full"]-s["local"],
                other_old=s["remote"]-s["near"],other_old_unique=s["full"]-s["near_local"])


def experiment(items,target,ref,mode):
    records=[]
    for row in items:
        seed=int(row["asset"][:8],16)
        def rate(x):
            return x.reshape(len(x),500,-1,x.shape[-1]).sum(2)
        with np.load(row["asset"]+".npz") as z:
            y,p=rate(z[target]),rate(z[ref])
        mat=design(y,p,seed,mode)
        records.append((row,mat))
    animal={a:np.mean([c for r,c in records if r["animal"]==a],axis=0) for a in {r["animal"] for r,c in records}}
    cohort={r["animal"]:r["ds"] for r,c in records}
    for r,c in records:
        tr=[animal[a] for a in sorted(animal) if a!=r["animal"] and (mode!="study" or cohort[a]!=r["ds"])]
        yield dict(target=target,ref=ref,mode=mode,cohort=r["ds"],animal=r["animal"],asset=r["asset"],
                   train=len(tr),**evaluation(np.mean(tr,axis=0),c))


def exact(x):
    x=np.asarray(x)
    signs=np.array(list(product([-1,1],repeat=len(x))))
    return np.mean(abs(signs@x)>=abs(x.sum())-1e-10)


def summarize(v):
    rows=[]
    for (target,ref,mode),t in v.groupby(["target","ref","mode"]):
        for group,z in [("all",t),*t.groupby("cohort")]:
            if group!="all" and len(t)==len(z):continue
            for term in [*models,"own","left","reduction","other","after_near","other_unique","other_old","other_old_unique"]:
                a=z[term].to_numpy()
                loo=(sum(a)-a)/(len(a)-1)
                rows.append(dict(target=target,ref=ref,mode=mode,group=group,term=term,mean=a.mean(),n=len(a),
                                 positive=int(sum(a>0)),median=np.median(a),lo=min(loo),hi=max(loo)))
    return pd.DataFrame(rows)

if __name__=="__main__":
    # Change a target and confirm that its three past predictors are untouched.
    v=np.random.default_rng(3).normal(size=(2,10,500))
    base=recent_and_old(v,"main")
    v[:,5,250:300]+=100
    assert np.array_equal(recent_and_old(v,"main")[:,0,0,1:],base[:,0,0,1:])
    rows=json.load(open("pairs.json"))
    ext=[r for r in rows if r["area"]=="CA3"]
    dg=[r for r in rows if r["area"]=="DG" and len(r["units"].get("CA3",[]))>=10]
    print("NREM sessions",len(ext),len(dg),flush=True)
    assert len(ext)==56 and len({r["animal"] for r in ext})==12
    data=[]
    for set_,target,ref,modes in [(ext,"CA3","CA1",["main","matched","study","other_blocks","offset"]),
                                  (dg,"CA3","DG",["main","offset"]),(dg,"DG","CA3",["main","offset"])]:
        for mode in modes:
            data.extend(experiment(set_,target,ref,mode))
    s=pd.DataFrame(data)
    v=s.groupby(["target","ref","mode","cohort","animal"]).mean(numeric_only=True).reset_index()
    tab=summarize(v)
    q=v[(v.ref=="CA1")&(v["mode"]=="main")]
    tests=pd.DataFrame([dict(test=term,p=exact(q[term])) for term in ["left","reduction"]]).sort_values("p")
    tests["holm"]=np.maximum.accumulate(tests.p.to_numpy()*[2,1]).clip(max=1)
    for name,t in [("lag_sessions",s),("lag_animals",v),("lag_summary",tab),("tests",tests)]:
        t.to_csv(name+".csv",index=False,float_format="%.12g")
    print(tests)
    print(tab[tab.term.isin(["own","left","reduction","other_unique"])].pivot(index=["target","ref","mode","group"],columns="term",values="mean").round(3).to_string())
    print(q[["cohort","animal","own","left","reduction","other_unique"]].round(3).to_string(index=False))
