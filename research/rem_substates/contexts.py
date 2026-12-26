"""Within-block event dynamics and intact-block REM covariances."""
from itertools import product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from detect import CORE
from sample import covariance, SECONDS
from unitslope import read, digest


def metrics(x, y, phase, tonic):
    # Each regime gets the same block weights, proportional to detected time.
    weights = phase.sum(1)
    use = weights>0
    weights = weights[use]/weights.sum()
    p, t = phase[use], tonic[use]
    assert np.all(t.sum(1)>1)
    vectors, groups = [], []
    for raw in (x[use],y[use]):
        z = raw-raw.mean(1,keepdims=True)
        n = z.shape[-1]
        v = z.mean(2)
        pair = (n*v*v-(z*z).mean(2))/(n-1)
        vectors.extend([raw.mean(2)/.04,pair])
        groups.append(v)
    u,v = groups
    def avg(a,m):
        return weights@((a*m).sum(1)/m.sum(1))
    def score(m):
        both = m[:,1:] & m[:,:-1]
        assert np.all(both.sum(1)>0)
        lag = [avg(g[:,1:]*g[:,:-1],both)/np.sqrt(avg(g[:,1:]**2,both)*avg(g[:,:-1]**2,both)) for g in groups]
        sync = avg(u*v,m)/np.sqrt(avg(u*u,m)*avg(v*v,m))
        return np.array([avg(q,m) for q in vectors]+lag+[sync])
    return score(p),score(t)


def tests(d):
    rows = []
    for (rule,metric),a in d.groupby(["rule","metric"]):
        b = a.groupby(["animal","date"])[["phasic","tonic","shift"]].mean().groupby("animal").mean()
        delta = b.phasic-b.tonic
        signs = np.array(list(product([-1,1],repeat=len(b))))
        p = np.mean(abs(signs@delta)>=abs(delta.sum())-1e-13)
        rows.append(dict(rule=rule,metric=metric,mice=len(b),phasic=b.phasic.mean(),tonic=b.tonic.mean(),
                         difference=delta.mean(),positive=(delta>0).sum(),shift=b["shift"].mean(),
                         timed_positive=(delta>b["shift"]).sum(),p=p))
    q = pd.DataFrame(rows).sort_values(["rule","p"])
    for rule,g in q.groupby("rule"):
        q.loc[g.index,"holm"] = np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*np.arange(len(g),0,-1)))
    q.to_csv("contrasts.csv",index=False)


def run():
    w = pd.read_csv("windows.csv").query("state=='REM' and mode=='regular'")
    occupancy = pd.read_csv("occupancy.csv").set_index(["asset","rule"])
    prior = {q["id"]:q for q in read("space")}
    sources = {r["asset"]:r for r in read("verified") if r["state"]=="REM"}
    previous = w.set_index(["asset","area","seconds"]).id
    moments, plan, derived, errors, seen = [], [], [], [], {}
    rng = np.random.default_rng(18307)
    for r in w.drop_duplicates("asset").itertuples():
        uid = r.asset
        meta = dict(asset=uid,animal=r.animal,date=r.date)
        with np.load(uid+".npz") as z:
            assert all(digest(z[k])==sources[uid][k] for k in ("DG","CA3"))
            x,y = z["DG"].astype(float), z["CA3"].astype(float)
        n = len(x)
        mats = {"DG":covariance(x,r.m), "CA3":covariance(y,r.m)}
        def add(area,rule,kind,c,k):
            for sec, v in zip(SECONDS,c):
                if sec==20:
                    continue
                gamma = v[1:]/v[0]*(1-1/(k*500))
                assert v[0]>0 and np.linalg.eigvalsh(toeplitz(np.r_[1.,gamma])).min()>0
                key = (k,gamma.tobytes())
                if kind=="observed":
                    name = previous[uid,area,sec]
                    assert prior[name]["bins"] == k*500
                    errors.append(abs(gamma-prior[name]["gamma"]).max())
                    seen[key] = name
                if key not in seen:
                    name = "p"+str(len(moments))
                    seen[key] = name
                    moments.append(dict(id=name,bins=k*500,width_ms=40,gamma=gamma.tolist(),order=5,
                                        alternate_order=10,residual_5=None,residual_10=None))
                plan.append(dict(meta,rule=rule,area=area,kind=kind,blocks=k,seconds=sec,id=seen[key]))
        for area,c in mats.items():
            add(area,"both","observed",c.mean(0),n)
        for rule in ("first","local"):
            with np.load(uid+"_class.npz") as z:
                p,t = z[rule+"P"],z[rule+"T"]
            yes = p.any(1)
            assert yes.sum()==occupancy.loc[(uid,rule),"positive"] and not np.any(p&t)
            if not yes.any():
                continue
            a,b = metrics(x,y,p,t)
            control = []
            for s in range(2,17):
                h,g = metrics(x[:,CORE], y[:,CORE], np.roll(p[:,CORE],s*25,1), np.roll(t[:,CORE],s*25,1))
                control.append(h-g)
            labels = ["DG_Hz","DG_pair","CA3_Hz","CA3_pair","DG_lag","CA3_lag","synchrony"]
            for key,j,k,l in zip(labels,a,b,np.mean(control,0)):
                derived.append(dict(meta,rule=rule,metric=key,phasic=j,tonic=k,shift=l))
            if min(yes.sum(),(~yes).sum())<3:
                continue
            for area,c in mats.items():
                event, quiet = c[yes].mean(0), c[~yes].mean(0)
                assert np.allclose(yes.mean()*event+(1-yes.mean())*quiet,c.mean(0))
                add(area,rule,"bearing",event,int(yes.sum()))
                add(area,rule,"free",quiet,int((~yes).sum()))
                add(area,rule,"equal",(event+quiet)/2,n)
            if rule=="first":
                for j in range(5):
                    u = rng.permutation(yes)
                    c = mats["DG"]
                    add("DG",rule,"random"+str(j),(c[u].mean(0)+c[~u].mean(0))/2,n)
    assert len(errors)==80 and max(errors)<1e-9
    d = pd.DataFrame(derived)
    assert np.isfinite(d[["phasic","tonic","shift"]]).all().all()
    tests(d)
    d.to_csv("dynamics.csv",index=False)
    pd.DataFrame(plan).to_csv("profiles.csv",index=False)
    moments.extend(dict(q,id="audit_"+q["id"]) for q in read("triad")[:8])
    Path("phase.json").write_text(json.dumps(moments,separators=(",",":"),allow_nan=False)+"\n")
    print(len(moments),len(plan),len(errors),max(errors))


if __name__ == "__main__":
    run()
