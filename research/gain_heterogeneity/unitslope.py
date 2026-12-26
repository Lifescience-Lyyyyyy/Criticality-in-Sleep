"""Within-date cross-fitted DG response dispersion. Keep spike trains in Colab."""
import numpy as np
import pandas as pd
from recover import read,digest
from assess import flip
from spectra import label,T

BANDS={"fast":slice(11,81),"bridge":slice(4,11)}
PRIMARY={"NREM","REM","difference","profile","time_NREM","time_REM"}


def times(r):
    a=r["asset"]
    if r["key"]=="rest":
        return next(q["starts"] for q in read("reserved") if q["asset"]==a)
    name={"first":"sources","repeat":"repeat_sources","extra":"extra"}[r["day"]]
    t=next(t for t in read(name) if t.get("asset_id",t.get("asset"))==a)
    return t["starts" if name=="extra" else "times"][r["state"]]


def inner(a,b):
    return a@b/(len(a)-1)


def slope(y,p):
    v=y/p
    return v-v.mean()


def two(y,p,idx):
    return np.array([slope(y[i].sum(0),p[i].sum()) for i in (idx[::2],idx[1::2])])


def temporal(y,p,idx):
    early,late=np.array_split(idx,2)
    a,b=two(y,p,early),two(y,p,late)
    return inner(*(a-b)),(inner(*a)+inner(*b))/2


def measure(x,z,band,cut,idx):
    # Common DG scale, no unit-wise variance weighting.
    n,t,k=x.shape
    u=x-x.mean(1,keepdims=True)
    sd=np.sqrt(np.var(u,axis=2,ddof=1).mean())
    y=np.fft.rfft(u,axis=1)[:,band,:]/T
    f=np.fft.rfft(z-z.mean(1,keepdims=True),axis=1)[:,band]/T
    if cut=="shift":
        f=np.roll(f,n//2,axis=0)
    power=2*np.sum(abs(f)**2,axis=1)
    cross=2*np.einsum("nb,nbk->nk",f.conj(),y).real*np.sqrt(power.mean())/sd
    if cut=="rate":
        # Remove the direction of each unit's average rate before split comparisons.
        d=x.mean((0,1))
        d=d-d.mean()
        if d@d>0:
            cross-=np.outer(cross@d,d)/(d@d)
    v=two(cross,power,idx)
    change,local=temporal(cross,power,idx)
    h=inner(*v)
    a,b=np.array_split(idx,2)
    cont=inner(*[slope(cross[i].sum(0),power[i].sum()) for i in (a,b)])
    stats=dict(stable=h,half=local,change=change,contiguous=cont,
               hz2=h*(sd/.04)**2,naive=(inner(v[0],v[0])+inner(v[1],v[1]))/2)
    if cut=="clean":
        rng=np.random.default_rng(3851)
        stats["random_change"]=np.mean([temporal(cross,power,rng.permutation(idx))[0] for _ in range(200)])
    return v,stats


def test():
    rng=np.random.default_rng(57)
    x=rng.normal(size=(12,T))
    g=np.arange(1,8.)
    y=x[:,:,None]*g
    idx=np.arange(len(x))
    h,s=measure(y,x,BANDS["fast"],"clean",idx)
    assert np.allclose(h[0],h[1]) and s["stable"]>0 and abs(s["change"])<1e-12
    assert np.allclose(h[0]/h[0,-1],(g-g.mean())/3)
    assert inner(*(h-h))==0


def collect():
    units=pd.read_csv("units.csv").query("clean")
    rows,profiles,estimates=[],[],{}
    for r in read("verified"):
        uid=r["asset"]
        t=np.array(times(r))
        ix=np.argsort(t)
        assert len(t)==r["blocks"] and len(t)>=8 and np.diff(t[ix]).min()>=20-1e-7
        with np.load(uid+"_"+r["key"]+".npz") as z:
            assert all(digest(z[a])==r[a] for a in ("DG","CA3"))
            for cut in ("clean","strict","rate","shift"):
                u=units[units.asset==uid]
                keep="strict" if cut=="strict" else "clean"
                x,y=[z[a][ix][:,:,u.loc[u.area==a,keep].values].astype(float) for a in ("DG","CA3")]
                for name,band in BANDS.items():
                    v,s=measure(x,y.mean(2),band,cut,np.arange(len(t)))
                    rows.append(dict(label(r),cut=cut,band=name,units=x.shape[2],blocks=len(x),
                                     span_s=t.max()-t.min(),**s))
                    if r["sample"]=="paired":
                        estimates[uid,r["state"],cut,name]=v
                    if cut=="clean":
                        ids=u.loc[u.area=="DG","unit"]
                        profiles.extend(dict(label(r),band=name,unit=i,a=g,b=h)
                                        for i,g,h in zip(ids,*v))
    pd.DataFrame(profiles).to_csv("loadings.csv",index=False)
    d=pd.DataFrame(rows)
    d.to_csv("dispersion.csv",index=False)
    keys=["sample","state","band","cut"]
    m=d.groupby(keys+["animal"]).mean(numeric_only=True)
    m.to_csv("dispersion_animals.csv")
    m.groupby(keys).mean().to_csv("dispersion_summary.csv")
    contrasts=[]
    for r in d.itertuples():
        base=dict(asset=r.asset,animal=r.animal,cut=r.cut,band=r.band)
        def add(term,value):
            contrasts.append(dict(base,term=term,value=value))
        if r.sample=="paired":
            add(r.state,r.stable)
            add("matched_drift_"+r.state,r.change)
            if r.state=="REM":
                a,b=[estimates[r.asset,s,r.cut,r.band] for s in ("NREM","REM")]
                add("profile",inner(*(a-b)))
                add("difference",inner(*a)-inner(*b))
                add("overlap",(inner(a[0],b[1])+inner(a[1],b[0]))/2)
        if r.sample=="reserve" or r.state=="REM":
            add("time_"+r.state,r.change)
    f=pd.DataFrame(contrasts)
    k=["cut","band","term"]
    g=f.groupby(k+["animal"]).value.mean()
    g.to_csv("contrasts.csv")
    out=[]
    for key,v in g.groupby(k):
        assert len(v)==7
        out.append(dict(zip(k,key),mean=v.mean(),positive=sum(v>0),p_flip=flip(v.to_numpy())))
    h=pd.DataFrame(out)
    q=h[(h.cut=="clean")&(h.band=="fast")&h.term.isin(PRIMARY)].sort_values("p_flip")
    assert len(q)==6
    h.loc[q.index,"holm"]=np.minimum(1,np.maximum.accumulate(q.p_flip.values*np.arange(6,0,-1)))
    h.to_csv("tests.csv",index=False)
    print(h.loc[q.index].round(7).to_string(index=False))


if __name__=="__main__":
    test()
    collect()
