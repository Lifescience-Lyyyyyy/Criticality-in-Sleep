"""Fit one covariance to the training blocks, then predict both windows and all orders."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import circulant, toeplitz
from scipy.optimize import nnls
from segments import N, TIMES, project, gamma, read, excess

GRID = [0.]+[i/10 for i in range(-6,7) if i]
NAMES = ["white","short","theta6","theta8","theta10","slow320","slow1200","slow4000"]
ORDERS = ((5,10),(12,15))


def dictionary():
    # Periodic 500-bin stationary model. Feedback applies only to fast innovations.
    omega = np.arange(N//2+1)*2*np.pi/N
    def exp(tau,w=omega):
        a = np.exp(-.04/tau)
        return (1-a*a)/(1+a*a-2*a*np.cos(w))
    def template(power):
        c = circulant(np.fft.irfft(power))
        a = np.stack([project(c,t) for t in TIMES])
        return a/a[0,0]
    nuisance = [template(exp(.16,omega-k*.04*2*np.pi)+exp(.16,omega+k*.04*2*np.pi))
                for k in (6,8,10)]
    slow = [template(exp(k)) for k in (.32,1.2,4)]
    kernel = np.exp(-1j*omega[:,None]*np.arange(6,11)).mean(1)
    return {g:np.stack([template(p/abs(1-g*kernel)**2) for p in [np.ones_like(omega),exp(.06)]]
                       +nuisance+slow) for g in GRID}


def fit(bases,train,slow,feedback):
    # Only the 20 s autocovariance is available here, no d2 estimates.
    best = None
    for g in (GRID if feedback else [0.]):
        n = 8 if slow else 5
        X = bases[g][:n,0].T
        w,r = nnls(X,train/train[0])
        if best is None or r < best[0]-1e-12:
            w = np.pad(w/w.sum(),(0,8-n))
            best = (r,g,w,np.einsum("i,ijk->jk",w,bases[g]))
    return best


def test(bases):
    w = np.array([.45,.22,.02,.05,.01,.1,.1,.05])
    y = np.einsum("i,ijk->jk",w,bases[.3])
    r,g,a,pred = fit(bases,y[0],True,True)
    assert g==.3 and r<1e-9 and np.allclose(pred,y)
    for j,s in enumerate(TIMES):
        v = bases[0][0,j]
        assert np.isclose(v[0],(1-1/(25*s))/(1-1/N))
    assert np.isclose(bases[0][0,2,50],0,atol=1e-12)

def run():
    bases = dictionary()
    test(bases)
    prior = pd.read_csv("replication.csv")
    assert prior.query("split=='chronological' and area=='CA3' and correction=='none'").positive.max()>=5
    info = pd.read_csv("profiles.csv").drop_duplicates("asset")
    inputs,plan,params,score = [],[],[],[]
    seen = {}
    def submit(meta,v,n):
        h = gamma(v,n)[:15]
        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,h])).min()>0 and v[0]>0
        for p,q in ORDERS:
            key = n,p,h[:q].tobytes()
            if key not in seen:
                uid = "lag"+str(len(inputs))
                seen[key] = uid
                inputs.append(dict(id=uid,bins=n*N,width_ms=40,gamma=h.tolist(),order=p,
                                   alternate_order=q,residual_5=None,residual_10=None,
                                   residual_12=None,residual_15=None))
            plan.append(dict(meta,id=seen[key],order=p,alternate=q,test_blocks=n))
    for r in info.itertuples():
        uid = r.asset
        n = r.blocks//2
        with np.load(uid+"_split.npz") as z:
            for region in ("CA3","DG"):
                meta = dict(asset=uid,animal=r.animal,date=r.date,area=region)
                train,held = z[region]
                for j,sec in enumerate((5,2),1):
                    submit(dict(meta,model="test",seconds=sec),held[j],n)
                for name,s,f in [("short",False,False),("slow",True,False),
                                 ("feedback",False,True),("both",True,True)]:
                    loss,g,w,v = fit(bases,train[0],s,f)
                    params.append(dict(meta,model=name,training_error=loss,gain=g,**dict(zip(NAMES,w))))
                    for j,sec in enumerate((5,2),1):
                        m = dict(meta,model=name,seconds=sec)
                        a = gamma(held[j],n)
                        b = gamma(v[j],n)
                        score.append(dict(m,late_mse=np.mean((a[5:10]-b[5:10])**2),
                                          excess_mse=np.mean((excess(held[j],n)-excess(v[j],n))**2),
                                          first_mse=np.mean((a[:5]-b[:5])**2),
                                          high_mse=np.mean((a[10:15]-b[10:15])**2)))
                        submit(m,v[j],n)
    inputs.extend(dict(q,id="audit_"+q["id"],residual_12=None,residual_15=None) for q in read("triad")[:8])
    assert len(plan)==800 and len(params)==160
    pd.DataFrame(params).to_csv("parameters.csv",index=False)
    pd.DataFrame(plan).to_csv("design.csv",index=False)
    scores = pd.DataFrame(score)
    assert np.isfinite(scores.select_dtypes("number")).all().all()
    scores.to_csv("held_lags.csv",index=False)
    Path("memory.json").write_text(json.dumps(inputs,allow_nan=False,separators=(",",":"))+"\n")
    print(len(inputs),len(plan))
    print(scores.groupby(["area","model"])[["late_mse","excess_mse"]].mean())


if __name__=="__main__":
    run()
