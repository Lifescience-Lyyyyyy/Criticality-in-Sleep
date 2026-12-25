"""Two slow-source hypotheses. Fit first-session pooled training moments only."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from triad import train,curves
from spectral import cov
from fetch import AREAS,STATES
from dynamics import collective,solve,projection,P,FIT,T,TIME

L=slice(16,65)
WEIGHTS=np.array([1.,2**.5,1.])
KINDS=("equal","gain","local")


def basis(tau):
    return projection(T)[L]@np.exp(-TIME/tau)


def amplitudes(y,b):
    # DG pair, symmetric cross, CA3 pair. Keep empirical estimates signed.
    return y@b/(b@b)


def fit_slow(y,tau=2.):
    d,x,c=amplitudes(y,basis(tau))
    # Nonnegative rank-one least squares. Negative cross moments favor an axis.
    w,q=np.linalg.eigh([[d,max(x,0.)],[max(x,0.),c]])
    u,v=abs(q[:,-1])*np.sqrt(max(w[-1],0.))
    shared,extra=nnls(WEIGHTS[:,None]*np.array([[1.,1.],[1.,0.],[1.,0.]]),
                      WEIGHTS*np.array([d,x,c]))[0]
    return {"equal":np.repeat(max(x,0.),3),"gain":np.array([u*u,u*v,v*v]),
            "local":np.array([shared+extra,shared,shared])}


def check():
    b=basis(2.)
    for k,z in [("gain",[.009,.003,.001]),("local",[.009,.001,.001])]:
        pred=fit_slow(np.outer(z,b))
        assert np.allclose(pred[k],z,atol=1e-12)
        assert not np.allclose(pred["gain"],pred["local"])
    same=fit_slow(np.outer([.002]*3,b))
    assert np.allclose(list(same.values()),.002)
    assert np.allclose(list(fit_slow(-np.outer([.002]*3,b)).values()),0)


def fit_fast(p,c,v):
    def err(z):
        return 100*(P@collective(*z,p["hz"],p["decay"],v)-c[FIT])
    z=solve(err,[[.01,.01,t,.005] for t in (.05,.4,1.5)],
            ([0,0,.02,0],[np.inf,np.inf,3,np.inf]))
    return dict(p,instant=z[0],B=z[1],tau=z[2],local_osc=z[3],global_var=v)


def freeze():
    data,_=train(json.load(open("sessions.json")))
    mice=sorted({r[0] for r in data})
    old=pd.read_csv("coefficients.csv").set_index(["test","area","state"])
    pars,slow,weights=[],[],{}
    for test in mice+["external"]:
        dev=[m for m in mice if m!=test]
        for s in STATES:
            d,c=[np.mean([data[m,a,s] for m in dev],axis=0) for a in AREAS]
            y=np.stack([d[1],d[2],c[1]])[:,L]
            for t in (1.,2.,4.):
                b=basis(t)
                D,X,C=amplitudes(y,b)
                # Cross-blind prediction from the two marginal coefficients alone.
                dd,cc=max(D,0.),max(C,0.)
                blind={"gain":np.sqrt(dd*cc),"local":cc if D>=C else max(0.,(D+C)/2)}
                for k,z in fit_slow(y,t).items():
                    slow.append(dict(test=test,state=s,tau_s=t,model=k,D_fit=z[0],X_fit=z[1],C_fit=z[2],
                                     blind=blind.get(k),D=D,X=X,C=C))
                    weights[test,s,t,k]=z,blind.get(k)
                    if t!=2:
                        continue
                    for a,target,v in zip(AREAS,[d,c],z[::2]):
                        p=old.loc[test,a,s].to_dict()
                        if k=="equal":
                            assert abs(v-p["global_var"])<1e-12
                        else:
                            p=fit_fast(p,target[1],v)
                        for name in ("private_rmse","pair_rmse"):
                            p.pop(name)
                        pars.append(dict(test=test,state=s,area=a,model=k,**p))
    pd.DataFrame(pars).to_csv("weights.csv",index=False)
    table=pd.DataFrame(slow)
    table.to_csv("slow.csv",index=False)
    print(table.query("test=='external' and tau_s==2").round(6).to_string(index=False))
    return weights


def read(r):
    with np.load("rest_"+r["asset"]+".npz") as z:
        x={a:z[a] for a in AREAS}
    for k,v in x.items():
        assert sha256(v.tobytes()).hexdigest()==r["arrays"][k]
    return x


def measure(x):
    d,j,u=curves(x["DG"],T)
    c,k,v=curves(x["CA3"],T)
    pair=cov(np.mean((u*v.conj()).real,axis=0))
    return np.stack([j[L]/d[0],pair[L]/np.sqrt(d[0]*c[0]),k[L]/c[0]])


def validate(weights):
    stats,series=[],[]
    for r in json.load(open("reserved.json")):
        if r["blocks"]<12:
            continue
        x=read(r)
        y=measure(x)
        row={k:r[k] for k in ("day","animal","asset","blocks")}
        for i,(d,g,c) in enumerate(y.T):
            series.append(dict(**row,lag=16+i,D=d,X=g,C=c))
        for t in (1.,2.,4.):
            b=basis(t)
            D,X,C=amplitudes(y,b)
            for k in KINDS:
                z,blind=weights[r["animal"],"NREM",t,k]
                err=(y-np.outer(z,b))**2
                stats.append(dict(**row,tau_s=t,model=k,D=D,X=X,C=C,
                                  joint=np.mean((err[0]+2*err[1]+err[2])/4),
                                  cross=err[1].mean(),within=(err[0]+err[2]).mean()/2,
                                  blind=np.mean((y[1]-blind*b)**2) if blind is not None else None))
    pd.DataFrame(series).to_csv("moments.csv",index=False)
    d=pd.DataFrame(stats)
    d.to_csv("tests.csv",index=False)
    u=d.groupby(["day","animal","tau_s","model"])[["D","X","C","joint","cross","within","blind"]].mean()
    u.to_csv("slow_animals.csv")
    # Common units: 10^-3 of normalized covariance after RMS.
    rows=[]
    for (day,t),q in u.groupby(level=["day","tau_s"]):
        for measure_name in ("joint","cross","within","blind"):
            a=q[measure_name].unstack()
            row=dict(day=day,tau_s=t,metric=measure_name,n=len(a),gain_wins=int(sum(a.gain<a.local)))
            row.update((1000*np.sqrt(a.mean())).to_dict())
            rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv("comparison.csv",index=False)
    print(summary.query("tau_s==2").round(5).to_string(index=False))


if __name__=="__main__":
    check()
    validate(freeze())
