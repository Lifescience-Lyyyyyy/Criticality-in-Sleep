"""Screened 5-s responses. Variance normalizer is estimated separately from the rate fit."""
from collections import defaultdict
import numpy as np
import pandas as pd
from recover import AREAS, read, digest
from response import center,private

ARMS=("fixed","vary","shift")


def start():
    units=pd.read_csv("units.csv")
    rows=[r for r in read("blocks") if r["status"]=="ok"]
    by_state=defaultdict(list)
    for r in rows:
        r["sample"]="other" if r["day"]=="other" else ("reserve" if r["state"]=="rest" else "paired")
        r["phase"]="REM" if r["state"]=="REM" else "NREM"
        with np.load(file(r)) as f:
            by_state[r["asset"],r["phase"]].append(f["depth"])
    scale={}
    for key,d in by_state.items():
        v=np.vstack(d)
        good=v[np.isfinite(v[:,0])]
        scale[key]=(good.mean(0),good.std(0)) if len(good)>=4 else (None,None)
    return units,rows,scale


def file(r):
    return r["asset"]+"_"+r["state"]+".npz"


def field(r,z,scale):
    rel=z["rel"]
    ok=np.isfinite(z["depth"][:,0])
    mu,sd=scale[r["asset"],r["phase"]]
    d=np.zeros_like(z["depth"])
    if mu is not None:
        d[ok]=(z["depth"][ok]-mu)/sd
    else:
        ok[:]=False
    x=-10*center(rel)
    shift=d[:,0].copy()
    shift[ok]=np.roll(shift[ok],ok.sum()//2)
    return dict(x=x,d=d[:,0],log=d[:,1],shift=shift,ok=ok,rel=rel)


def reduce_rate(x):
    rates=x.reshape(len(x),4,125,-1).mean(2)*25
    y=center(rates)
    k=x.shape[2]
    avg=y.mean(2)
    pair=(k*avg**2-(y**2).mean(2))/(k-1)
    return avg,pair,private(x).mean()**.5


def signals(units,rows,scale):
    observations={}
    diagnostics=[]
    coverage=[]
    for r in rows:
        uid=r["asset"]
        with np.load(file(r)) as z:
            f=field(r,z,scale)
            ok=f["ok"]
            rho=np.corrcoef(f["d"][ok],f["rel"][ok].mean(1))[0,1] if ok.sum()>=4 else np.nan
            label=dict(asset=uid,animal=r["animal"],sample=r["sample"],phase=r["phase"])
            coverage.append(dict(label,n=len(ok),used=ok.sum(),persistence=rho))
            for a in AREAS:
                t=units[(units.asset==uid)&(units.area==a)&units.clean]
                x=z[a]
                assert len(t)==x.shape[-1] and digest(x)==r[a]
                q=dict(label,area=a)
                primary=reduce_rate(x)
                observations[uid,r["state"],a]=dict(f,**q,y=primary[0],pair=primary[1],scale=primary[2])
                if ok.sum()<4:
                    continue
                for name in ("main","strict","off","log","shift","curve"):
                    y=primary[0]
                    if name in ("strict","off"):
                        mask=(t.strict if name=="strict" else t.shank.ne(r["shank"])).values
                        if mask.sum()<2:
                            continue
                        y=reduce_rate(x[:,:,mask])[0]
                    depth=f[name] if name in ("log","shift") else f["d"]
                    design=[f["x"],f["x"]*depth[:,None]]
                    if name=="curve":
                        design.append(center(((f["rel"]-.5)*10)**2))
                    mat=np.stack(design,-1)[ok].reshape(-1,len(design))
                    b=np.linalg.lstsq(mat,y[ok].ravel(),rcond=None)[0]
                    diagnostics.append(dict(q,variant=name,base=b[0],interaction=b[1],
                                            low=b[0]-b[1],high=b[0]+b[1]))
    pd.DataFrame(coverage).to_csv("coverage.csv",index=False)
    pd.DataFrame(diagnostics).to_csv("slopes.csv",index=False)
    return list(observations.values())


def design(f,arm):
    x=f["x"]
    if arm=="fixed":
        return x[...,None]
    v=f["d" if arm=="vary" else "shift"]
    return np.stack([x,x*v[:,None]],axis=-1)


def fit(train,arm):
    # Least squares with each mouse receiving the same total weight.
    by_mouse=defaultdict(list)
    for f in train:
        ok=f["ok"]
        if ok.sum()<4:
            continue
        x=design(f,arm)[ok].reshape(ok.sum()*4,-1)
        y=f["y"][ok].ravel()
        by_mouse[f["animal"]].append(x.T@np.column_stack([x,y,y/f["scale"]])/len(y))
    assert len(by_mouse)==6
    z=np.mean([np.mean(v,axis=0) for v in by_mouse.values()],axis=0)
    return np.linalg.solve(z[:,:-2],z[:,-2:])


def half_diff(y,idx):
    n=len(idx)//2
    return y[idx[-n:]].mean()-y[idx[:n]].mean()


def score(f,p):
    ok=f["ok"]
    y=f["y"][ok]
    idx=np.flatnonzero(ok)
    idx=idx[np.argsort(f["d"][idx])]
    out={k:f[k] for k in ("animal","area","phase","asset","sample")}
    out.update(power=half_diff(f["x"]**2,idx),pair=half_diff(f["pair"],idx))
    for arm in ARMS:
        pred=design(f,arm)@p[arm][:,0]
        out[arm]=1-np.mean((y-pred[ok])**2)/np.mean(y**2)
        out[arm+"_variance"]=half_diff(pred**2,idx)
    return out


def verify():
    rng=np.random.default_rng(842)
    sample=[]
    for i in range(6):
        x=center(rng.normal(size=(90,4)))
        d=rng.normal(size=len(x))
        sample.append(dict(animal=i,x=x,d=d,y=x*(.2+.11*d[:,None]),scale=2.,ok=np.ones(len(x),bool)))
    assert np.allclose(fit(sample,"vary"),[[.2,.1],[.11,.055]])
    u=rng.poisson(.3,(6,500,4))
    y,pair,_=reduce_rate(u)
    v=center(u.reshape(6,4,125,4).mean(2)*25)
    assert np.allclose(pair,np.mean([v[:,:,i]*v[:,:,j] for i in range(4) for j in range(i)],axis=0))

def estimate(obs):
    log,tests=[],[]
    for animal in sorted({f["animal"] for f in obs}):
        for phase in ("NREM","REM"):
            for a in AREAS:
                group=[f for f in obs if (f["phase"],f["area"])==(phase,a)]
                group_name="reserve" if phase=="NREM" else "paired"
                train=[f for f in group if f["animal"]!=animal and f["sample"]==group_name]
                pars={arm:fit(train,arm) for arm in ARMS}
                for arm,b in pars.items():
                    log.append(dict(test=animal,phase=phase,area=a,arm=arm,hz=b[0,0],mod_hz=b[-1,0] if len(b)>1 else 0,
                                    norm=b[0,1],mod_norm=b[-1,1] if len(b)>1 else 0,
                                    training="|".join(sorted({f["animal"] for f in train}))))
                for f in group:
                    if f["animal"]==animal and f["ok"].sum()>=4:
                        tests.append(score(f,pars))
    pd.DataFrame(log).to_csv("coeff.csv",index=False)
    pd.DataFrame(tests).to_csv("rates.csv",index=False)


def summarize():
    from itertools import product
    keys=["sample","phase","variant"]
    g=pd.read_csv("slopes.csv")
    wide=g.pivot(index=keys+["animal","asset"],columns="area",values="interaction")
    gap=(wide.DG-wide.CA3).dropna().rename("interaction").reset_index().assign(area="DG-CA3")
    stats=pd.concat([g,gap]).groupby(keys+["area","animal"])[["base","interaction","low","high"]].mean()
    stats.to_csv("mouse_slopes.csv")
    out=[]
    for key,t in stats.groupby(keys+["area"]):
        b=t.interaction.values
        null=np.array(list(product([-1.,1.],repeat=len(b))))@b
        out.append(dict(zip(keys+["area"],key),mice=len(b),positive=(b>0).sum(),
                        p=(abs(null)>=abs(b.sum())-1e-12).mean(),**t.mean().to_dict()))
    s=pd.DataFrame(out)
    idx=s.query("sample=='reserve' and variant=='main'").sort_values("p").index
    assert len(idx)==3
    s.loc[idx,"holm"]=np.maximum.accumulate(s.loc[idx,"p"].values*[3,2,1]).clip(max=1)
    s.to_csv("modulation.csv",index=False)
    print(s.loc[idx].round(5).to_string(index=False))
    t=pd.read_csv("rates.csv")
    u=["sample","phase","area","animal"]
    for arm in ARMS:
        t[arm+"_error"]=(t[arm+"_variance"]-t.pair).abs()
    t=t.groupby(u).mean(numeric_only=True).reset_index()
    t["delta"]=t.vary-t.fixed
    t["win"]=t.delta>0
    t.to_csv("rates_animals.csv",index=False)
    m=t.groupby(u[:3]).mean(numeric_only=True)
    m["mice"]=t.groupby(u[:3]).size()
    m.to_csv("rates_summary.csv")
    print(m[["fixed","vary","shift","delta","win","mice"]].round(6).to_string())


if __name__=="__main__":
    verify()
    data=signals(*start())
    estimate(data)
    summarize()
