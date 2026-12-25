"""Exploratory shared rhythm with exactly the locked combined marginals."""
import numpy as np
import pandas as pd
from rebalance import AREAS,T,K,WEIGHTS,read,label,common,BANDS,spectrum
from dynamics import rhythm,covariance
from rebalance import weights_for


def wave(a,b):
    # Complex AR(1) filters, with real and imaginary innovations sharing one coefficient.
    def pole(p):
        return np.exp(.04*(-1/p.decay+2j*np.pi*p.hz))
    d,c=pole(a),pole(b)
    z=np.sqrt((1-abs(d)**2)*(1-abs(c)**2))/(1-d.conjugate()*c)
    corr=(z*np.where(K>=0,c,d.conjugate())**abs(K)).real
    return np.fft.rfft(np.bincount(K%T,weights=(T-abs(K))*corr))/T**2


def run():
    p=pd.read_csv("components.csv").set_index(["test","state","area"])
    pars=pd.read_csv("parameters.csv").query("model=='lag'")
    rows=read("verified")
    data={}
    for r in rows:
        key=r["asset"],r["key"]
        with np.load("target_"+"_".join(key)+".npz") as z:
            data[key]=z["cross"]
    scores,correlations=[],[]
    actual=pd.read_csv("sharing.csv").query("cut=='clean'").set_index(["asset","sample","state","band"],verify_integrity=True)
    for _,q in pars.iterrows():
        key=q.test,q.state
        a,b=[WEIGHTS.loc[key+(area,)] for area in AREAS]
        u,v=[p.loc[key+(area,)] for area in AREAS]
        assert np.allclose(wave(a,a),spectrum(rhythm(a.hz,a.decay)),rtol=0,atol=1e-13)
        base=(u.rho_slow*np.sqrt(u.slow*v.slow)*common(q.tau_DG,q.tau_CA3,q.lag_s)
              +u.rho_fast*np.sqrt(u.fast*v.fast)*common(a.tau,b.tau,0))
        h=wave(a,b)*np.sqrt(u.osc*v.osc)
        d,c,init,kernels=weights_for([a,b],q)
        old_pair=np.einsum("ik,ikt->it",init,c)
        old_unit=np.stack([covariance(x,1)-covariance(x,np.inf) for x in [a,b]])
        def mixture(basis,names):
            return np.stack([row[names].to_numpy(dtype=float)@block for row,block in zip([u,v],basis)])
        units=mixture(d,["white_unit","fast_unit","slow_unit","osc_unit"])
        pairs=mixture(c,["instant","fast","osc","slow"])
        lag=q.X*kernels[1]
        share=lag+u.fast_only*np.sqrt(a.B*b.B)*kernels[0]
        group="reserve" if q.state=="NREM" else "paired"
        tr=[]
        for animal in q.training.split("|"):
            assert animal!=q.test
            tr.append(np.mean([data[r["asset"],r["key"]] for r in rows
                      if r["animal"]==animal and r["state"]==q.state and r["sample"]==group],axis=0))
        s=BANDS["rhythm"]
        f=h[s]
        rho=np.clip(np.vdot(f,(np.mean(tr,axis=0)-base)[s]).real/np.vdot(f,f).real,0,1)
        for r in rows:
            if r["sample"]=="reserve" or r["animal"]!=q.test or r["state"]!=q.state:
                continue
            obs=data[r["asset"],r["key"]]
            n=np.array([r[a+"_n"] for a in AREAS])[:,None]
            before=spectrum(old_unit/n+old_pair)
            after=spectrum(units/n+pairs)
            for band in ("rhythm","fast","bridge"):
                s=BANDS[band]
                def mse(x):
                    return np.mean(abs(obs[s]-x[s])**2)*1e6
                def power(x):
                    return 2*x[s].real.sum()
                updated=base+rho*h
                row=dict(label(r),band=band,observed=actual.loc[(r["asset"],r["sample"],r["state"],band),"aligned"])
                for name,x,marginal in [("lag",lag,before),("sharing",share,before),
                                         ("combined",base,after),("rhythmic",updated,after)]:
                    den=np.sqrt(np.prod(marginal[:,s].sum(1)))
                    row[name]=x[s].real.sum()/den
                    assert abs(row[name])<=1+1e-10
                correlations.append(row)
                scores.append(dict(label(r),band=band,rho=rho,observed=power(obs),base=power(base),
                    updated=power(updated),prior_mse=mse(base),new_mse=mse(updated)))
    d=pd.DataFrame(scores)
    keys=["sample","state","band"]
    t=d.groupby(keys+["animal"]).mean(numeric_only=True)
    old=pd.read_csv("spectral_animals.csv").query("model=='combined'").set_index(keys+["animal"])
    assert np.allclose(old.loc[t.index,"cross"],t.prior_mse,atol=1e-12,rtol=0)
    t.to_csv("rhythm_animals.csv")
    s=t.groupby(keys).mean()
    s["wins"]=(t.new_mse<t.prior_mse).groupby(keys).sum()
    s["n"]=t.groupby(keys).size()
    s["rmse_old"]=np.sqrt(s.prior_mse)
    s["rmse_new"]=np.sqrt(s.new_mse)
    s.to_csv("rhythm_summary.csv")
    g=pd.DataFrame(correlations).groupby(keys+["animal"]).mean(numeric_only=True)
    for model in ("lag","sharing","combined","rhythmic"):
        g[model+"_mae"]=abs(g[model]-g.observed)
    g.to_csv("correlation_animals.csv")
    g.groupby(keys).mean().to_csv("correlation_summary.csv")
    print(s.query("band=='rhythm'").round(6).to_string())


if __name__=="__main__":
    run()
