"""Block-disjoint DG coactivity, temporal persistence and spectral replacements."""
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.signal import hilbert,sosfiltfilt
from inputs import read,digest,STATES,band,groups,phase,adjusted,CUT,early_marker
from segments import gamma,population
from history import history

LAGS=(2,3,5)


def rates(x,ix):
    return np.stack([x[:,:,h].mean(-1) for h in ix],axis=2)


def lag(z):
    # No products across block boundaries. Use the full variance for each lag.
    return sum(np.mean(z[:,k:]*z[:,:-k]) for k in LAGS)/len(LAGS)


def describe(y):
    z=(y-y.mean((0,1)))/y.std((0,1))
    a,b=z.transpose(2,0,1)
    common,difference=(a+b)/2,(a-b)/2
    sync=(a*b).mean()
    w=(1+sync)/2
    m=lag(z)
    plus=lag(common)/w
    minus=lag(difference)/(1-w)
    assert np.isclose(w*plus+(1-w)*minus,m)
    mu=z.mean(1,keepdims=True)
    within=z-mu
    between=(mu**2).mean()
    local=lag(within)
    inner=within/within.std((0,1))
    return dict(sync=sync,memory=m,plus=plus,minus=minus,weight=w,
                baseline=between,within=local,edge=m-between-local,
                m_center=lag(inner),s_center=inner.prod(2).mean(),
                s_baseline=mu.prod(2).mean(),s_within=within.prod(2).mean())


def predictability(y,n):
    vals=[]
    for a in y.transpose(2,0,1):
        x=np.dstack([np.ones_like(a[:,6:]),history(a)])
        v=a[:,6:]
        b=np.linalg.lstsq(x[:n].reshape(-1,4),v[:n].ravel(),rcond=None)[0]
        vals.append(1-np.sum((v[n:]-x[n:]@b)**2)/np.sum((v[n:]-v[:n].mean())**2))
    return np.mean(vals)


def factors(x,seconds):
    n,t,k=x.shape
    z=x.reshape(n,-1,seconds*25,k)
    d=(z-z.mean(2,keepdims=True)).reshape(n,t,k)
    f=np.fft.rfft(d,axis=1)/t
    own=np.mean(abs(f)**2,axis=(0,2))
    pair=(k*np.mean(abs(f.mean(2))**2,axis=0)-own)/(k-1)
    gain=1+5*np.divide(pair,own,out=np.zeros_like(pair),where=own>0)
    assert k>=6 and gain.min()>-1e-12
    own[0]=0
    return own,gain


def correlation(own,gain,n):
    c=np.fft.irfft(own*gain/6)*500
    g=gamma(c[:16],n)
    assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
    return g


def observations(r):
    with np.load(r["asset"]+".npz") as data:
        x=data["DG"]
        field=data["field"]
    assert digest(x)==r["DG"] and digest(field)==r["field"]
    ix=groups(np.array(r["shank"]))
    n=(r["blocks"]+1)//2
    b=r["blocks"]-n
    states=[]
    responses=[]
    for i,s in enumerate(STATES[:2]):
        y=rates(x[i].reshape(len(x[i]),50,10,-1).sum(2),ix)
        # Early predictors never use the late rate, amplitude, or regression.
        early=describe(y[:n])
        late=describe(y[n:])
        f=field[i]
        z=adjusted(x[i],phase(f))
        env=abs(hilbert(sosfiltfilt(CUT,f[:n],padlen=1250),axis=1))
        ref=band(env.reshape(n,500,50).mean(2))
        pool=[band(z[:n,:,h].mean(2)) for h in ix]
        residual,_=early_marker(pool,(ref/ref.std())[:,:,None],n)
        power=np.mean(abs(np.fft.rfft(x[i,:n].mean(2),axis=1))**2,axis=0)
        tilt=np.log(power[11:41].sum()/power[1:11].sum())
        order=np.r_[0:n:2,1:n:2]
        rev=np.r_[1:n:2,0:n:2]
        prev=(predictability(y[order],(n+1)//2)+predictability(y[rev],n//2))/2
        states.append(dict(state=s,early_own=prev,early_inner=early["s_center"],
                           early_local=early["m_center"],early_sync=early["sync"],early_memory=early["memory"],
                           early_slow=residual,early_tilt=tilt,**late,
                           own_r2=predictability(y,n),
                           centered_r2=predictability(y-y.mean(1,keepdims=True),n)))
        responses.append(z[n:])
    mixes=[]
    for h,sec in enumerate((5,2),1):
        v=[factors(a,sec) for a in responses]
        for i,j in product(range(2),repeat=2):
            own,gain=v[i][0],v[j][1]
            g=correlation(own,gain,b)
            assert np.allclose(g,correlation(own,3*gain,b),atol=1e-12,rtol=0)
            if i==j:
                raw=population(responses[i],6).mean(0)[h]
                assert np.allclose(g,gamma(raw,b)[:15],rtol=0,atol=1e-11)
            mixes.append((sec,("W","N")[i]+("W","N")[j],g))
    return states,mixes


def run():
    rows,design,inputs=[],[],[]
    for r in read("fresh"):
        if r["reason"]!="pass":continue
        meta={k:r[k] for k in ["group","asset","animal","date","blocks"]}
        states,mixes=observations(r)
        rows.extend(dict(meta,**q) for q in states)
        b=r["blocks"]//2
        for sec,name,g in mixes:
            for p,q in ((5,10),(12,15)):
                key="mix"+str(len(inputs))
                design.append(dict(meta,id=key,seconds=sec,mix=name))
                inputs.append(dict(id=key,bins=b*500,width_ms=40,gamma=g.tolist(),order=p,
                       alternate_order=q,residual_5=None,residual_10=None,residual_12=None,residual_15=None))
    t=pd.DataFrame(rows)
    assert np.isfinite(t.select_dtypes("number")).all().all()
    assert np.allclose(t.s_baseline+t.s_within,t.sync)
    t.to_csv("observations.csv",index=False)
    pd.DataFrame(design).to_csv("mixes.csv",index=False)
    inputs.extend(dict(v,id="check_"+v["id"]) for v in read("transfer")[:8])
    Path("decouple.json").write_text(json.dumps(inputs,allow_nan=False,separators=(",",":"))+"\n")
    print("Reconstructed all observed lag vectors and checked scaling",len(rows),"record-states",len(inputs)*2,"fits")


if __name__=="__main__":
    run()
