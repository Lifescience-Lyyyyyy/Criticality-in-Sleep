"""Two-area REM models. Early covariance fitting and late prediction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz,block_diag
from scipy.optimize import nnls
from jointlag import fit,dictionary,ORDERS
from segments import read,phase,regress,population,digest,gamma

AREAS = ("CA3","DG")
GRID = 2.**(np.arange(-8,9)/8)
N = 500


def cross(x,y,c):
    """Symmetric covariance normalized to the matched population variances."""
    a,b = [np.fft.rfft(v.mean(2),axis=1)/N for v in (x,y)]
    scale = np.sqrt(c[0,0,0]*c[1,0,0])
    def moment(u):
        power = (a.conj()*u).real.mean(0)/scale
        power[0] = 0
        return np.fft.irfft(power)[:51]*N,2*power[1:11].sum()
    w,p = moment(b)
    _,s = moment(np.roll(b,len(b)//2,axis=0))
    return w,p,s


def solve(B,obs,common,r,local):
    # Each basis has unit lag-zero variance at 20 s centring.
    k = 8 if local else 5
    u = B[:k,0].T
    v = B[5:,0].T
    # The two directions of the cross moment have equal weight.
    a = np.column_stack([block_diag(u,u,np.zeros((40,0))),
                         np.vstack([r*v,v/r,np.sqrt(2)*v[11:]])])
    y = np.r_[obs.ravel(),np.sqrt(2)*common[11:]]
    h,loss = nnls(a,y)
    private = np.zeros((2,8))
    private[:,:k] = h[:-3].reshape(2,k)
    shared = np.array([r,1/r])[:,None]*h[-3:]
    weights = private.copy()
    weights[:,5:] += shared
    scale = weights.sum(1)
    assert min(scale)>0
    pred = np.einsum("ai,ijk->ajk",weights/scale[:,None],B)
    cp = v@h[-3:]/np.sqrt(scale.prod())
    info = dict(loss=loss,ratio=r,normalized_ratio=r*np.sqrt(scale[1]/scale[0]),
                cross_mass=h[-3:].sum()/np.sqrt(scale.prod()))
    for i,area in enumerate(AREAS):
        for name,z in [("shared",shared[i]),("residual",private[i,5:])]:
            info[area+"_"+name] = z.sum()/scale[i]
            for t,w in zip((320,1200,4000),z):
                info[f"{area}_{name}_{t}"] = w/scale[i]
    return pred,cp,info


def candidates(B,obs,common):
    models = {}
    for local,name,extension in [(False,"equal","gain"),(True,"residual","joint")]:
        grid = [solve(B,obs,common,r,local) for r in GRID]
        models[name] = grid[8]
        loss = np.array([t[2]["loss"] for t in grid])
        if not local:
            best = min(range(len(GRID)),key=lambda i:(round(loss[i],12),abs(i-8)))
        models[extension] = grid[best]
        if local:
            near = GRID[loss<=loss.min()*1.01+1e-12]
            models["joint"][2].update(profile_low=near.min(),profile_high=near.max())
    return models


def check(B):
    r = GRID[11]
    h = np.array([.08,.03,.01])
    cross = h@B[5:,0]
    y = np.array([(1-s*h.sum())*B[0,0]+s*cross for s in [r,1/r]])
    p,v,info = candidates(B,y,cross)["gain"]
    assert abs(info["ratio"]-r)<1e-9 and np.allclose(v,cross) and np.allclose(p[:,0],y)
    assert np.allclose(candidates(B,y,cross)["joint"][0][:,0],y)


def segments(uid,ref):
    with np.load(uid+".npz") as f:
        assert all(digest(f[k])==ref[k] for k in (*AREAS,"field"))
        ix = np.argsort(f["starts"])
        assert len(ix)==ref["blocks"] and np.diff(f["starts"][ix]).min()>=20-1e-7
        theta = phase(f["field"][ix])
        for split in np.array_split(np.arange(len(ix)),2):
            x = [regress(f[a][ix[split]].astype(float),theta[split],np.arange(len(split))%2==1)
                 for a in AREAS]
            c = np.stack([population(v,ref["m"]).mean(0) for v in x])
            yield len(split),c,cross(*x,c)


def run():
    basis = dictionary()
    B = basis[0.]
    check(B)
    prior = {q["id"]:q for q in read("memory")}
    old = pd.read_csv("previous.csv").query("order==5").set_index(["asset","model","area","seconds"])
    history = pd.read_csv("dates.csv",dtype={"p":str})
    assert len(history.query("target=='gap' and p=='high'"))==1
    data = {q["asset"]:q for q in read("verified") if q["state"]=="REM"}
    plan,inputs,seen,pars,diagnostics = [],[],{},[],[]
    replay = []
    for row in pd.read_csv("profiles.csv").drop_duplicates("asset").itertuples():
        uid = row.asset
        meta = dict(asset=uid,animal=row.animal,date=row.date)
        (n,a,(x,p,s)),(m,b,(y,t,u)) = segments(uid,data[uid])
        obs = a[:,0]/a[:,0,:1]
        models = candidates(B,obs,x)
        slow = np.stack([fit(basis,v,True,False)[3] for v in obs])
        def error(z):
            return np.mean((z[11:]-y[11:])**2)
        diagnostics.append(dict(meta,aligned=p,shift=s,held=t,held_shift=u,zero=error(np.zeros_like(y))))
        for name,(v,c,info) in models.items():
            pars.append(dict(meta,model=name,cross_error=error(c),**info))
        paths = dict(early=(n,a),pooled=(m+n,(n*a+m*b)/(n+m)),test=(m,b),slow=(m,slow))
        paths.update({name:(m,v) for name,(v,c,h) in models.items()})
        for name,(size,z) in paths.items():
            for i,area in enumerate(AREAS):
                for j,sec in enumerate((5,2),1):
                    g = gamma(z[i,j],size)[:15]
                    if name in ("test","slow"):
                        q = prior[old.loc[(uid,name,area,sec),"id"]]
                        assert size*N==q["bins"]
                        replay.append(max(abs(g-q["gamma"])))
                        continue
                    assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                    for low,high in ORDERS:
                        key = size,low,g[:high].tobytes()
                        if key not in seen:
                            seen[key] = "gap"+str(len(seen))
                            inputs.append(dict(id=seen[key],bins=size*N,width_ms=40,gamma=g.tolist(),
                                order=low,alternate_order=high,residual_5=None,residual_10=None,
                                residual_12=None,residual_15=None))
                        plan.append(dict(meta,model=name,area=area,seconds=sec,id=seen[key],
                                         order=low,alternate=high,blocks=size))
    assert len(plan)==960 and len(replay)==160 and max(replay)<1e-9
    d = pd.DataFrame(diagnostics)
    d.to_csv("synchrony.csv",index=False)
    v = d.groupby(["animal","date"]).mean(numeric_only=True).groupby("animal").mean()
    print(v[["aligned","shift","held","held_shift"]].round(5))
    assert ((v.aligned>0)&(v.aligned>v["shift"])).sum()>=5
    inputs.extend(dict(q,id="verify_"+q["id"]) for q in list(prior.values())[:8])
    pd.DataFrame(plan).to_csv("mapping.csv",index=False)
    pd.DataFrame(pars).to_csv("weights.csv",index=False)
    Path("gap.json").write_text(json.dumps(inputs,allow_nan=False,separators=(",",":"))+"\n")
    print("old curves",len(replay),max(replay),"new fits including anchors",2*len(inputs))


if __name__=="__main__":
    run()
