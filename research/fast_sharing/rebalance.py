"""Jointly fit within-region spectra and a complex cross-spectrum on six mice."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.optimize import least_squares,nnls
from bands import BANDS,WEIGHTS,AREAS,acf,read,label,T
from dynamics import TIME,WHITE,FAST,rhythm,projection,covariance
from joint import K,GRID,kernels,predicted

STAGES=("population","residual","combined")


def spectrum(c):
    # Expected squared Fourier amplitudes for a rectangular 20-s block.
    return (2*np.fft.rfft((1-np.arange(T)/T)*c,axis=-1).real-c[...,0,None])/T


def common(td,tc,lag):
    r,s=np.exp(-.04/np.array([td,tc]))
    j=K-round(lag/.04)
    v=np.exp(-.04*abs(j)/np.where(j>=0,tc,td))*np.sqrt((1-r*r)*(1-s*s))/(1-r*s)
    return np.fft.rfft(np.bincount(K%T,weights=(T-abs(K))*v))/T**2


def fit_pair(basis,h,y,x,initial):
    # First 8 parameters are regional standard deviations, last 2 are correlations.
    def values(z):
        u=z[:8].reshape(2,4)
        return u*u,z[8:]*u[0,[1,3]]*u[1,[1,3]]
    def loss(z):
        v,b=values(z)
        e=np.einsum("ik,ikf->if",v,basis)-y
        a=(b@h-x)*np.sqrt(2)
        return np.r_[e[:,1:].ravel(),a[1:].real,a[1:].imag]*1000
    start=np.r_[np.sqrt(np.maximum(initial.ravel(),1e-6)),.5,.5]
    fit=least_squares(loss,start,bounds=(0,np.r_[np.full(8,np.inf),1,1]),
                      ftol=1e-11,xtol=1e-11,gtol=1e-11)
    if not fit.success:
        raise RuntimeError(fit.message)
    return *values(fit.x),fit.x[8:],fit.cost


def weights_for(p,q):
    old=[]
    private=[]
    shared=[]
    for a,u in zip(AREAS,p):
        wave=rhythm(u.hz,u.decay)
        private.append([WHITE,FAST,np.exp(-TIME/u.memory),wave])
        shared.append([WHITE,np.exp(-TIME/u.tau),wave,np.exp(-TIME/q["tau_"+a])])
        old.append([u.instant,u.B,u.local_osc,q[a[0]]])
    h=np.stack([common(p[0].tau,p[1].tau,0),common(q.tau_DG,q.tau_CA3,q.lag_s)])
    i,=np.flatnonzero((GRID==[q.tau_DG,q.tau_CA3,q.lag_s]).all(axis=1))
    assert np.allclose(h[1,1:11],kernels()[i,2],rtol=0,atol=1e-13)
    return np.array(private),np.array(shared),np.array(old),h


def train(p,q,target,test):
    d,c,init,h=weights_for(p,q)
    y,x=target[:2].real,target[2]
    basis=spectrum(c)
    if test:
        trial=init+.001
        b=np.sqrt(trial[0,[1,3]]*trial[1,[1,3]])*[.6,.75]
        v,w,_,_=fit_pair(basis,h,np.einsum("ik,ikf->if",trial,basis),b@h,trial*.6)
        assert np.max(abs(v-trial))<1e-7 and np.max(abs(w-b))<1e-7
    var,b,rho,cost=fit_pair(basis,h,y,x,init)
    cap=np.sqrt(init[0,1]*init[1,1])
    f=h[0,1:]
    extra=np.clip(np.vdot(f,x[1:]-q.X*h[1,1:]).real/np.vdot(f,f).real,0,cap)
    prior_x=q.X*h[1]
    share_x=prior_x+extra*h[0]
    new_x=b@h
    co=np.einsum("ik,ikt->it",var,c)
    ci=np.einsum("ik,ikt->it",init,c)
    for i,u in enumerate(p):
        assert np.allclose(ci[i],predicted(u,q["tau_"+AREAS[i]],q[AREAS[i][0]],np.inf))
    pri=np.stack([covariance(u,1)-covariance(u,np.inf) for u in p])
    pv=[]
    for j in range(2):
        v,_=nnls(spectrum(d[j])[:,1:].T,target[j+3,1:].real)
        pv.append(v/(projection(T)[0]@(v@d[j])))
    post=np.einsum("ik,ikt->it",pv,d)
    assert np.allclose(post@projection(T)[0],1.)
    models={"lag":(pri,ci,prior_x),"sharing":(pri,ci,share_x),
            "population":(pri,co,new_x),"residual":(post,ci,prior_x),"combined":(post,co,new_x)}
    pars=[]
    for i,a in enumerate(AREAS):
        pars.append(dict(area=a,fast_only=extra/cap,rho_fast=rho[0],rho_slow=rho[1],
                   cost=cost,**dict(zip(["instant","fast","osc","slow"],var[i])),
                   **dict(zip(["white_unit","fast_unit","slow_unit","osc_unit"],pv[i]))))
    return models,pars

def evaluate(r,models,obs):
    rows=[]
    for name,(u,c,x) in models.items():
        pair=spectrum(c)
        priv=spectrum(u)
        for band,s in BANDS.items():
            mask=(abs(obs[2,s]-x[s])*1000)**2
            rows.append(dict(label(r),model=name,band=band,cross=mask.mean(),
                pair=np.mean(((obs[:2,s].real-pair[:,s])*1000)**2),
                private=np.mean(((obs[3:,s].real-priv[:,s])*1000)**2),
                cos_obs=2*obs[2,s].real.sum(),cos_pred=2*x[s].real.sum()))
    return rows


def run():
    rows=read("verified")
    data={}
    for r in rows:
        key=r["asset"],r["key"]
        with np.load("target_"+"_".join(key)+".npz") as z:
            data[key]=np.stack([z["DG"][1],z["CA3"][1],z["cross"],z["DG"][0],z["CA3"][0]])
    lag=pd.read_csv("parameters.csv").query("model=='lag'")
    predictions,pars,tests,mem={},[],[],[]
    for i,q in lag.reset_index(drop=True).iterrows():
        mouse,state=q.test,q.state
        base=[WEIGHTS.loc[mouse,state,a] for a in AREAS]
        group="reserve" if state=="NREM" else "paired"
        sample=[r for r in rows if r["state"]==state]
        training={}
        for r in sample:
            if r["sample"]==group and r["animal"]!=mouse:
                training.setdefault(r["animal"],[]).append(data[r["asset"],r["key"]])
        assert len(training)==6 and set(training)==set(q.training.split("|"))
        assert all(mouse not in p.training.split("|") for p in base)
        target=np.mean([np.mean(t,axis=0) for t in training.values()],axis=0)
        models,params=train(base,q,target,i==0)
        predictions[mouse,state]=models
        pars.extend(dict(v,test=mouse,state=state,training=q.training) for v in params)
        for r in sample:
            if r["animal"]!=mouse or r["sample"]=="reserve":
                continue
            obs=data[r["asset"],r["key"]]
            tests.extend(evaluate(r,models,obs))
            for k,a in enumerate(AREAS):
                v=T*np.fft.irfft(obs[3+k].real)
                for model in ("lag","combined"):
                    ac=acf(models[model][0][k])
                    mem.append(dict(label(r),area=a,model=model,observed=v[3:11].mean(),
                           predicted=ac[3:11].mean(),rmse=np.mean((v[1:51]-ac[1:51])**2)**.5))
    pd.DataFrame(pars).to_csv("components.csv",index=False)
    pd.DataFrame(mem).to_csv("response.csv",index=False)
    d=pd.DataFrame(tests)
    d.to_csv("spectral.csv",index=False)
    key=["sample","state","band","model"]
    g=d.groupby(key+["animal"]).mean(numeric_only=True)
    g.to_csv("spectral_animals.csv")
    h=g.groupby(key).mean()
    cols=["cross","pair","private"]
    h[cols]=h[cols]**.5
    h.to_csv("spectral_summary.csv")
    print(h.query("band=='fast' and model in ['lag','sharing','combined']").round(5).to_string())
    project(predictions)


def project(models):
    old={u["id"]:np.array(u["gamma"]) for u in read("lag")}
    forecast=pd.read_csv("forecast.csv").drop(columns=["fixed","shift","amplitude","decay","full","remove"])
    errors,submitted,seen=[],[],{}
    for i,row in forecast.iterrows():
        w=row.seconds*25
        m=row.m
        n=row.blocks
        k=AREAS.index(row.area)
        curves={}
        for name,(u,c,x) in models[row.animal,row.state].items():
            v=projection(w)@(u[k]/m+c[k])
            g=v[1:11]/v[0]*(1-1/(T*n))
            curves[name]=g
            if name not in STAGES:
                continue
            key=n,g.tobytes()
            if key not in seen:
                assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                uid="f"+str(len(submitted))
                submitted.append(dict(id=uid,bins=T*n,width_ms=40,gamma=g.tolist(),order=5,
                                  alternate_order=10,residual_5=None,residual_10=None))
                seen[key]=uid
            forecast.loc[i,name]=seen[key]
        assert np.array_equal(curves["sharing"],curves["lag"])
        errors.append(np.max(abs(old[row.lag]-curves["lag"])))
    assert len(errors)==348 and max(errors)<1e-9
    for q in read("triad")[:8]:
        submitted.append(dict(q,id="audit_"+q["id"]))
    forecast["sharing"]=forecast.lag
    forecast.to_csv("plan.csv",index=False)
    Path("fast.json").write_text(json.dumps(submitted,separators=(",",":"),allow_nan=False)+"\n")
    print("Replayed",len(errors),max(errors),"Inputs",len(submitted))


if __name__=="__main__":
    run()
