"""Exploratory independent-shank and omitted-lag tests. No refitting of d2."""
import numpy as np
import pandas as pd
from jointlag import dictionary,fit
from segments import phase,regress,features,gamma,excess,digest,read,population,short_null
from scorelag import animals


def shank_test(x,peer,cut,shank):
    # Put all units from a shank together. Greedily balance unit count.
    labels,counts = np.unique(shank,return_counts=True)
    assert len(shank)==x.shape[-1]
    group = [[],[]]
    size = [0,0]
    for k in np.argsort(-counts):
        j = np.argmin(size)
        group[j].append(labels[k])
        size[j] += counts[k]
    v = [x[:,:,np.isin(shank,q)].mean(2) for q in group]
    trials = []
    for i in (0,1):
        y,local = v[i],v[1-i]
        other = peer.mean(2)
        core,b,target = features(y,local,other)
        # Exclude lags 6–10 from the slow means. No target samples after the prediction time.
        history = [np.lib.stride_tricks.sliding_window_view(h,51,axis=1)[:,:,:40].mean(2)
                   for h in (y,local,other)]
        disjoint = np.dstack([core[:,:,:26],*history])
        for rev in (False,True):
            train = (np.arange(len(y))<cut)^rev
            z = target[train].ravel()
            row = {}
            for mode,a in [("original",core),("nonoverlap",disjoint)]:
                losses = []
                for f in (a,np.dstack([a,b])):
                    X = f[train].reshape(-1,f.shape[2])
                    mu,sd = X.mean(0),X.std(0)
                    sd[sd==0] = 1
                    X = (X-mu)/sd
                    w = np.linalg.solve(X.T@X+.01*len(X)*np.eye(X.shape[1]),X.T@(z-z.mean()))
                    e = (f[~train]-mu)/sd@w+z.mean()-target[~train]
                    losses.append(np.mean(e*e))
                row[mode] = 1-losses[1]/losses[0]
            trials.append(row)
    return dict(small=min(size),**pd.DataFrame(trials).mean().to_dict())


def run():
    basis = dictionary()
    take = np.r_[0:6,11:51]
    reduced = {g:b[:,:,take] for g,b in basis.items()}
    u = pd.read_csv("units.csv").query("clean")
    src = {q["asset"]:q for q in read("verified") if q["state"]=="REM"}
    errors,units,nulls = [],[],[]
    rng = np.random.default_rng(501117)
    bias = pd.read_csv("bias.csv").set_index(["asset","area","seconds"])
    for r in pd.read_csv("profiles.csv").drop_duplicates("asset").itertuples():
        uid = r.asset
        n = src[uid]["blocks"]
        j = (n+1)//2
        with np.load(uid+".npz") as f:
            assert all(digest(f[k])==src[uid][k] for k in ("DG","CA3","field"))
            ix = np.argsort(f["starts"])
            p = phase(f["field"][ix])
            x = {}
            for a in ("DG","CA3"):
                v = f[a][ix].astype(float)
                x[a] = np.concatenate([regress(v[h],p[h],np.arange(len(h))%2==1)
                                       for h in np.array_split(np.arange(n),2)])
        with np.load(uid+"_split.npz") as z:
            for a,other in (("CA3","DG"),("DG","CA3")):
                meta = dict(area=a,animal=r.animal,date=r.date,asset=uid)
                shank = u[(u.asset==uid)&(u.area==a)].shank.to_numpy()
                if len(np.unique(shank))>=2:
                    units.append(dict(meta,**shank_test(x[a],x[other],j,shank)))
                train,held = z[a]
                # Replay the original paired draws for an animal-weighted null envelope.
                controls = [short_null(population(v,src[uid]["m"]),rng) for v in (x[a][:j],x[a][j:])]
                for sec in (5,2):
                    (u0,a0),(u1,a1) = [c[sec] for c in controls]
                    raw = (a0*a1).mean(1)
                    adjusted = ((a0-u0)*(a1-u1)).mean(1)
                    assert abs(raw.mean()-bias.loc[(uid,a,sec),"null_power"])<1e-12
                    nulls.append(pd.DataFrame(dict(meta,seconds=sec,draw=np.arange(len(raw)),
                                                   raw=raw,adjusted=adjusted)))
                for name,s,f in [("short",0,0),("feedback",0,1),("slow",1,0),("both",1,1)]:
                    loss,g,w,_ = fit(reduced,train[0,take],s,f)
                    v = np.einsum("i,ijk->jk",w,basis[g])
                    for k in (1,2):
                        diff = gamma(v[k],n-j)-gamma(held[k],n-j)
                        err = excess(v[k],n-j)-excess(held[k],n-j)
                        errors.append(dict(meta,model=name,g=g,seconds=5 if k==1 else 2,
                                           late_mse=np.mean(diff[5:10]**2),excess_mse=np.mean(err**2)))
    key = ["area","seconds","draw"]
    sim = animals(pd.concat(nulls),key,["raw","adjusted"]).groupby(level=key).mean()
    sim.to_csv("null_draws.csv")
    print(sim.groupby(level=[0,1]).quantile([.025,.975]))
    t = pd.DataFrame(units)
    q = pd.DataFrame(errors)
    t.to_csv("shanks.csv",index=False)
    q.to_csv("excluded.csv",index=False)
    m = animals(t,["area"],["original","nonoverlap"])
    for a,y in m.groupby(level="area"):
        print(a,len(y),y.mean().to_dict(),(y>0).sum().to_dict())
    e = animals(q,["area","model"],["late_mse","excess_mse"])
    print(e.groupby(level=[0,1]).mean())


if __name__=="__main__":
    run()
