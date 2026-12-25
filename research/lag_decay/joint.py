"""Fit slow spectral moments jointly and project each marginal into the distance estimator."""
from itertools import product
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from recover import AREAS,read,digest
from dynamics import covariance,T,TIME,GLOBAL,projection
from spectra import BAND,DELAY,label

TAU=(.4,.8,1.2,2.,3.2,5.)
GRID=np.array(list(product(TAU,TAU,DELAY)))
FREQ=np.arange(1,11)/T
K=np.arange(1-T,T)
# Exact expected DFT products with 1/T Fourier amplitudes and rectangular blocks.
DFT=(T-abs(K))*np.exp(-2j*np.pi*FREQ[:,None]*K)/T**2
WEIGHT=np.array([1.,1.,2.])[:,None]*np.r_[np.full(3,.5/3),np.full(7,.5/7)]
MODELS=("amplitude","decay","lag")


@lru_cache(None)
def kernels():
    d,c,lag=GRID.T
    r=np.exp(-.04/d)
    s=np.exp(-.04/c)
    j=K[None,:]-np.rint(lag[:,None]/.04)
    fac=np.sqrt((1-r*r)*(1-s*s))/(1-r*s)
    cross=fac[:,None]*np.exp(-.04*abs(j)/np.where(j>=0,c[:,None],d[:,None]))
    curves=np.stack([np.exp(-.04*abs(K)/d[:,None]),np.exp(-.04*abs(K)/c[:,None]),cross],axis=1)
    return curves@DFT.T


def marginal(c):
    return (DFT@c[abs(K)]).real


def fit(y):
    """Variance coordinates (D,C,X) obey 0 <= X <= sqrt(D C)."""
    h=kernels()
    norm=np.sum(abs(h)**2*WEIGHT,axis=2)
    dot=np.sum((h.conj()*y).real*WEIGHT,axis=2)
    v=np.maximum(0,dot/norm)
    bad=v[:,2]**2>v[:,0]*v[:,1]
    if bad.any():
        # On the cone boundary only the gain ratio is free. Eliminate scale analytically.
        angle=np.linspace(0,np.pi/2,901)
        a,b=np.cos(angle),np.sin(angle)
        basis=np.stack([a*a,b*b,a*b])
        mag=np.maximum(dot[bad]@basis,0)
        scale=mag/(norm[bad]@(basis**2))
        best=np.argmax(mag*scale,axis=1)
        v[bad]=basis.T[best]*scale[np.arange(len(best)),best,None]
    loss=np.sum(WEIGHT*abs(y-h*v[:,:,None])**2,axis=(1,2))
    d,c,l=GRID.T
    result={}
    for name,mask in zip(MODELS,[(l==0)&(d==2)&(c==2),l==0,np.ones(len(l),bool)]):
        i=np.argmin(np.where(mask,loss,np.inf))
        result[name]=(i,v[i],loss[i])
    return result


def predicted(p,tau,var,m):
    return covariance(p,m)-p["global_var"]*GLOBAL+var*np.exp(-TIME/tau)


def test():
    i=np.flatnonzero(np.all(GRID==[.8,3.2,.4],axis=1))[0]
    target=kernels()[i]*np.array([.013,.008,.006])[:,None]
    j,v,err=fit(target)["lag"]
    assert i==j and err<1e-22 and np.allclose(v,[.013,.008,.006])
    assert np.allclose(kernels()[i,:2],kernels()[i-2,:2])
    ref=next(q for q in kernels()[np.all(GRID==[2.,2.,0],axis=1)])
    assert np.allclose(ref,marginal(GLOBAL))
    assert np.allclose(ref[0],np.fft.rfft((1-np.arange(T)/T)*GLOBAL).real[1:11]*2/T-1/T)
    print("Recovered known amplitudes, 0.8/3.2 s and +400 ms. Shift-only marginal invariant.")


def load_spec(r):
    with np.load("spec_"+r["asset"]+"_"+r["key"]+".npz") as z:
        return np.stack([z["DG_pair"],z["CA3_pair"],z["cross"]])[:,1:11]


def freeze(rows,pars):
    targets={(r["asset"],r["key"]):load_spec(r) for r in rows}
    estimates,tests={},[]
    parameters=[]
    for mouse,state in product(sorted({r["animal"] for r in rows}),["NREM","REM"]):
        region=[pars.loc[mouse,state,a] for a in AREAS]
        fast=np.zeros((3,10),complex)
        for i,p in enumerate(region):
            assert mouse not in p.training.split("|")
            # Extract the previous shared fast and oscillatory terms, preserving the private process.
            fast[i]=marginal(covariance(p,np.inf)-p.global_var*GLOBAL)
        group="reserve" if state=="NREM" else "paired"
        train={}
        for r in rows:
            if r["state"]==state and r["sample"]==group and r["animal"]!=mouse:
                train.setdefault(r["animal"],[]).append(targets[r["asset"],r["key"]])
        assert len(train)==6
        y=np.mean([np.mean(t,axis=0) for t in train.values()],axis=0)
        results=fit(y-fast)
        for name,(i,v,loss) in results.items():
            td,tc,delay=GRID[i]
            parameters.append(dict(test=mouse,state=state,training="|".join(sorted(train)),model=name,
                          tau_DG=td,tau_CA3=tc,lag_s=delay,D=v[0],C=v[1],X=v[2],sse=loss))
            estimates[mouse,state,name]=(GRID[i],v)
        for r in rows:
            if r["state"]!=state or r["animal"]!=mouse or r["sample"]=="reserve":
                continue
            actual=targets[r["asset"],r["key"]]
            for name,(i,v,_) in results.items():
                pred=fast+kernels()[i]*v[:,None]
                for band,sel in [("target",slice(3,10)),("long",slice(0,3))]:
                    e=(pred-actual)[:,sel]*1000
                    tests.append(dict(label(r),model=name,band=band,within=np.mean(abs(e[:2])**2),
                              cross=np.mean(abs(e[2])**2),imag=np.mean(e[2].imag**2)))
    pd.DataFrame(parameters).to_csv("parameters.csv",index=False)
    df=pd.DataFrame(tests)
    df.to_csv("spectral_tests.csv",index=False)
    keys=["sample","state","band","model"]
    g=df.groupby(keys+["animal"]).mean(numeric_only=True)
    g.to_csv("spectral_animals.csv")
    s=g.groupby(keys).mean()**.5
    s.to_csv("spectral_rmse.csv")
    print(s.query("band=='target'").round(6).to_string())
    return estimates


def run():
    test()
    rows=read("verified")
    weights=pd.read_csv("weights.csv").query("model=='gain'").set_index(["test","state","area"])
    pars=freeze(rows,weights)
    historical={q["id"]:np.array(q["gamma"]) for q in read("space")}
    inputs,seen,records,errors=[],{},[],[]
    def submit(g,n):
        key=n,g.tobytes()
        if key not in seen:
            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            code="l"+str(len(inputs))
            seen[key]=code
            inputs.append(dict(id=code,bins=n*T,width_ms=40,gamma=g.tolist(),order=5,alternate_order=10,
                               residual_5=None,residual_10=None))
        return seen[key]
    for row in pd.read_csv("design.csv").to_dict("records"):
        animal,state,a=row["animal"],row["state"],row["area"]
        idx=AREAS.index(a)
        n,m,w=row["blocks"],row["m"],row["seconds"]*25
        p=weights.loc[animal,state,a]
        def gamma(c):
            assert c[0]>0
            return c[1:11]/c[0]*(1-1/(T*n))
        proj=projection(w)
        errors.append(max(abs(gamma(proj@covariance(p,m))-historical[row["gain"]])))
        for name in MODELS:
            tau,v=pars[animal,state,name]
            g=gamma(proj@predicted(p,tau[idx],v[idx],m))
            row[name]=submit(g,n)
        if row["day"]!="other" and w!=500:
            with np.load("spec_"+row["asset"]+"_"+state+".npz") as z:
                u,c=z[a+"_auto"],z[a+"_pair"]
                for name in ["full","remove"]:
                    spec=u/m+(1-1/m)*c
                    if name=="remove":
                        # Drop only cross terms, never the marginal power of the sampled cells.
                        spec[BAND]=u[BAND]/m
                    assert spec.min()>-1e-14
                    row[name]=submit(gamma(proj@(np.fft.irfft(spec)*T)),n)
        records.append(row)
    assert len(errors)==348 and max(errors)<1e-9
    for q in read("triad")[:8]:
        inputs.append(dict(q,id="audit_"+q["id"]))
    assert len(inputs)==len({v["id"] for v in inputs})
    Path("lag.json").write_text(json.dumps(inputs,separators=(",",":"),allow_nan=False)+"\n")
    pd.DataFrame(records).to_csv("forecast.csv",index=False)
    print("Replayed",len(errors),max(errors),"Inputs",len(inputs))


if __name__=="__main__":
    run()
