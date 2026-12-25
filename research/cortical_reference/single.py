"""Four-group check of a necessary prediction of a linear single common signal."""
import numpy as np,pandas as pd,json
from itertools import product
from response import weights,windows,folds,banks
from aligned import cross


def contrast(x,y):
    # block, position, split, group. Shared scales for products from different thirds.
    scale = np.sqrt((np.mean(x*x,axis=(0,1))+np.mean(y*y,axis=(0,1)))/2)
    assert np.all(scale>0)
    x,y=x/scale,y/scale
    i,j=[0,2,0,1,0,1],[1,3,2,3,3,2]
    def links(u,v):
        return np.mean((u[...,i]*v[...,j]+v[...,i]*u[...,j])/2,axis=(0,1))
    coeff=np.stack([links(x[t],y[t]) for t in folds(len(x))])
    a,b=coeff[...,::2],coeff[...,1::2]
    # D12*C12 and the two distinct DG-CA3 pairings. No division by a noisy CA3 estimate.
    cross_products=(a.sum(0)*b.sum(0)-(a*b).sum(0))/6
    joint=links(x,y)
    whole=joint[...,::2]*joint[...,1::2]
    def difference(p):
        return (p[:,0]-p[:,1:].mean(1)).mean()
    return dict(within=cross_products[:,0].mean(),between=cross_products[:,1:].mean(),
                delta=difference(cross_products),pooled=difference(whole),
                dg=joint[:,0].mean(),ca3=joint[:,1].mean(),across=joint[:,2:].mean())


def simulate():
    rng=np.random.default_rng(183)
    def signal():
        z=rng.normal(size=(1200,4,16,1))
        return z-z.mean(1,keepdims=True)
    ls=np.array([1.,1.6,.7,.5])
    s=signal()*ls+np.concatenate([signal() for i in ls],axis=-1)
    x=contrast(s,s)["delta"]
    a=s+signal()*[1,1,0,0]
    b=s+signal()*[0,0,1,1]
    u,v=contrast(a,a)["delta"],contrast(b,b)["delta"]
    assert abs(x)<.012 and min(u,v)>.04
    print("One source, second source DG, second source CA3",x,u,v)


def analyze(r,site=None):
    key=r["asset"]
    rng=np.random.default_rng(int(key[:8],16))
    with np.load(key+".npz") as z:
        d,c=z["DG"],z["CA3"]
    k=min(d.shape[2],c.shape[2])//2
    groups=[None,None]
    if site is not None:
        groups=[banks(np.array(site[a])) for a in ("DG","CA3")]
        k=min(len(v) for pair in groups for v in pair)
        if k<2:return
    wd,wc=[weights(u.shape[2],k,rng,bank) for u,bank in zip((d,c),groups)]
    D,C=windows(d),windows(c)
    q=[np.stack([a@wd[0],a@wd[1],b@wc[0],b@wc[1]],axis=-1) for a,b in zip(D,C)]
    for label,i,j in (("same",0,0),("gap",1,2)):
        # Reproduce previous segment-specific CA3 controls as an anchor.
        z=cross(D[i],D[j],C[i].mean(2,keepdims=True),C[j].mean(2,keepdims=True),wd)
        out=contrast(q[i],q[j])
        yield dict(asset=key,animal=r["animal"],day=r["group"],window=label,k=k,anchor=z,**out)


if __name__=="__main__":
    simulate()
    rows=[r for r in json.load(open("counts.json")) if r["ds"]=="000003"]
    assert len(rows)==38
    df=pd.DataFrame([v for r in rows for v in analyze(r)])
    sites={s["asset"]:s for s in json.load(open("reference.json"))}
    byshank=pd.DataFrame([v for r in rows for v in analyze(r,sites[r["asset"]])])
    shank=byshank.groupby(["window","animal"]).delta.mean()
    shank.to_csv("site_animals.csv")
    print("Between shanks",byshank.asset.nunique(),shank.groupby(level=0).mean().to_dict())
    df.to_csv("single_sessions.csv",index=False)
    d=pd.concat([df,df.assign(day="combined")])
    mice=d.groupby(["day","window","animal"]).mean(numeric_only=True).reset_index()
    mice.to_csv("single_animals.csv",index=False)
    for label,source,metric in (("same","animals","net"),("gap","fields_animals","opposite")):
        old=pd.read_csv(source+".csv").query("area=='DG'")
        if label=="same": old=old.query("reference=='opposite' and subset=='all'")
        idx=["day","animal"]
        compare=mice[mice.window==label].merge(old,on=idx,validate="1:1")
        assert len(compare)==19 and np.allclose(compare.anchor,compare[metric],atol=1e-9)
    results=[]
    for (day,window),group in mice.groupby(["day","window"]):
        d=group.delta.values
        loo=(d.sum()-d)/(len(d)-1)
        perm=np.array(list(product([-1,1],repeat=len(d))))@d
        results.append(dict(day=day,window=window,n=len(d),positive=(d>0).sum(),
            p=(abs(perm)>=abs(d.sum())-1e-12).mean(),lo=loo.min(),hi=loo.max(),
            **group.mean(numeric_only=True).to_dict()))
    summary=pd.DataFrame(results)
    summary.to_csv("single.csv",index=False)
    print(summary.round(5).to_string(index=False))
