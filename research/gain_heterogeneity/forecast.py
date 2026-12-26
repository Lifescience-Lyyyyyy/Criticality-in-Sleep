"""Reallocate modelled DG auto-minus-pair power, retaining the interregional numerator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.optimize import nnls
from rebalance import WEIGHTS,AREAS,read,label,T,spectrum,weights_for,common,projection
from rhythms import wave
from spectra import pair_power
from bands import BANDS

VARIANTS={"fastonly":("clean","stable",["fast"]),
          "stationary":("clean","stable",["fast","bridge"]),
          "halves":("clean","half",["fast","bridge"]),
          "shifted":("shift","half",["fast","bridge"])}
P=projection(T)[0]


def features(r):
    with np.load(r["asset"]+"_"+r["key"]+".npz") as z:
        # h does not enter the estimated spectra, only the optional shank statistic.
        u,c,_,_=pair_power(z["DG"].astype(float),np.zeros(r["DG_n"]))
        f=np.fft.rfft(z["CA3"].mean(2),axis=1)
        power=np.mean(abs(f)**2,axis=0)
    shapes={}
    for k in ("fast","bridge"):
        s=BANDS[k]
        b=np.zeros_like(power)
        b[s]=power[s]/(2*power[s].sum())
        shapes[k]=b
    return u-c,shapes


def refit(target,d,part):
    # The empirical band term is circulant, so the full-block kernel is irfft(part)*T.
    h=np.fft.irfft(part)*T
    assert 0<=h[0]<1 and np.isclose(P@h,h[0])
    v,_=nnls(spectrum(d)[:,1:].T,(target-part)[1:])
    rem=v@d
    adjusted=rem*((1-h[0])/(P@rem))+h
    assert np.isclose(P@adjusted,1.)
    return adjusted


def forecasts(rows):
    pars=pd.read_csv("parameters.csv").query("model=='lag'")
    comp=pd.read_csv("components.csv").set_index(["test","state","area"])
    rhythm=pd.read_csv("rhythm_animals.csv").query("sample=='paired' and band=='rhythm'").set_index(["animal","state"])
    estimates=pd.read_csv("dispersion.csv")
    features_by_date={(r["asset"],r["key"]):features(r) for r in rows}
    output,loadings,checks={},[],[]
    for _,q in pars.iterrows():
        key=q.test,q.state
        a,b=[WEIGHTS.loc[key+(area,)] for area in AREAS]
        u,v=[comp.loc[key+(area,)] for area in AREAS]
        d,c,_,kernels=weights_for([a,b],q)
        cross=u.rho_slow*np.sqrt(u.slow*v.slow)*kernels[1]+u.rho_fast*np.sqrt(u.fast*v.fast)*kernels[0]
        osc=cross+rhythm.loc[key,"rho"]*wave(a,b)*np.sqrt(u.osc*v.osc)
        def mix(basis,names):
            return np.stack([row[names].to_numpy(dtype=float)@block for row,block in zip([u,v],basis)])
        old=mix(d,["white_unit","fast_unit","slow_unit","osc_unit"])
        pair=mix(c,["instant","fast","osc","slow"])
        group="reserve" if q.state=="NREM" else "paired"
        train=q.training.split("|")
        assert len(set(train))==6 and q.test not in train and set(train)==set(u.training.split("|"))
        pool=[r for r in rows if r["sample"]==group and r["state"]==q.state and r["animal"] in train]
        def average(fn):
            return np.mean([np.mean([fn(features_by_date[r["asset"],r["key"]]) for r in pool
                                     if r["animal"]==m],axis=0) for m in train],axis=0)
        target=average(lambda t:t[0])
        shape={k:average(lambda t:t[1][k]) for k in ("fast","bridge")}
        assert np.allclose(refit(target,d[0],np.zeros_like(target)),old[0],rtol=0,atol=1e-9)
        # Synthetic recovery of a mixture with a known 2% in-band component.
        synthetic=spectrum(old[0])*.98+.02*shape["fast"]
        assert np.allclose(refit(synthetic,d[0],.02*shape["fast"]),
                           old[0]*.98+np.fft.irfft(.02*shape["fast"])*T,atol=1e-9)
        g=estimates[(estimates["sample"]==group)&(estimates.state==q.state)&estimates.animal.isin(train)]
        means=g.groupby(["cut","band","animal"])[["stable","half"]].mean().groupby(["cut","band"]).mean()
        new={"combined":old[0]}
        for name,(cut,column,bands) in VARIANTS.items():
            assigned={k:max(0.,means.loc[(cut,k),column]) if k in bands else 0. for k in shape}
            part=sum(assigned[k]*shape[k] for k in shape)
            new[name]=refit(target,d[0],part)
            loadings.append(dict(test=q.test,state=q.state,training=q.training,model=name,**assigned))
        output[key]=pair,old,new
        for r in rows:
            if r["sample"]=="reserve" or r["animal"]!=q.test or r["state"]!=q.state:
                continue
            ca=spectrum(pair[1]+old[1]/r["CA3_n"])
            for name,kernel in new.items():
                dg=spectrum(pair[0]+kernel/r["DG_n"])
                ac=projection(T)@kernel
                for band in ("fast","bridge","rhythm"):
                    s=BANDS[band]
                    den=np.sqrt(dg[s].sum()*ca[s].sum())
                    checks.append(dict(label(r),model=name,band=band,mid=ac[3:11].mean(),
                       base=cross[s].real.sum()/den,osc=osc[s].real.sum()/den))
    pd.DataFrame(loadings).to_csv("weights_dg.csv",index=False)
    return output,pd.DataFrame(checks)

def synchronization(x):
    keys=["sample","state","band","animal"]
    old=pd.read_csv("correlation_animals.csv").set_index(keys)
    z=x.groupby(keys+["model"])[["base","osc","mid"]].mean().reset_index("model")
    reference=z[z.model=="combined"]
    assert np.allclose(reference[["base","osc"]],old.loc[reference.index,["combined","rhythmic"]],atol=1e-10,rtol=0)
    z["observed"]=old.loc[z.index,"observed"].values
    for k in ["base","osc"]:
        assert z[k].abs().max()<=1+1e-10
        z[k+"_mae"]=abs(z[k]-z.observed)
    z.to_csv("synchrony_animals.csv")
    g=z.groupby(["sample","state","band","model"]).mean(numeric_only=True)
    g.to_csv("synchrony.csv")
    print(g.query("sample=='paired' and band!='bridge' and model in ['halves','combined']").round(6).to_string())


def project(output):
    prior={q["id"]:np.array(q["gamma"]) for q in read("fast")}
    plan=pd.read_csv("plan.csv")
    data,seen,errors=[],{},[]
    for i,r in plan.iterrows():
        pair,old,new=output[r.animal,r.state]
        j=AREAS.index(r.area)
        def gamma(kernel):
            v=projection(r.seconds*25)@(pair[j]+kernel/r.m)
            return v[1:11]/v[0]*(1-1/(T*r.blocks))
        errors.append(np.max(abs(gamma(old[j])-prior[r.combined])))
        for name in VARIANTS:
            if r.area=="CA3":
                plan.loc[i,name]=r.combined
                continue
            g=gamma(new[name])
            key=r.blocks,g.tobytes()
            if key not in seen:
                assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                uid="h"+str(len(data))
                data.append(dict(id=uid,bins=T*r.blocks,width_ms=40,gamma=g.tolist(),order=5,
                                 alternate_order=10,residual_5=None,residual_10=None))
                seen[key]=uid
            plan.loc[i,name]=seen[key]
    assert len(errors)==348 and max(errors)<1e-9
    for q in read("triad")[:8]:
        data.append(dict(q,id="audit_"+q["id"]))
    plan.to_csv("forecast_dg.csv",index=False)
    Path("hetero.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    print("Replayed",len(errors),max(errors),"submitted",len(data))


if __name__=="__main__":
    output,sync=forecasts(read("verified"))
    synchronization(sync)
    project(output)
