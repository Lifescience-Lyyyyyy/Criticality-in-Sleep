"""Measure spatial structure and form covariance inputs without using test outcomes to fit."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.optimize import nnls
from extract import read, AREAS, STATES
from triad import curves
from response import windows
from dynamics import projection, rhythm, fit, covariance, FIT, P, T, WHITE, FAST, TIME, GLOBAL

GRID=(50,100,200,400,800,1600)
TYPES=("flat","step","space","fixed")
LAGS=np.arange(65)


def moments(x,h,w):
    # Distinct-shank sampling gives every occupied shank the same inclusion probability.
    n,t,k=x.shape
    sites,inv,size=np.unique(h,return_inverse=True,return_counts=True)
    y=x.reshape(n,t//w,w,k)
    z=np.fft.rfft((y-y.mean(2,keepdims=True)).reshape(n,t,k),axis=1)/t
    own=np.mean(abs(z)**2,axis=0)
    u=np.eye(len(sites))[inv]/size
    avg=z@u
    cross=np.einsum("nfi,nfj->fij",avg.conj(),avg).real/n
    sep=np.abs(sites[:,None]-sites)
    pairs=size[:,None]*size
    np.fill_diagonal(pairs,size*(size-1))
    def c(q):
        return (np.fft.irfft(q)*t)[:65]
    weighted=cross*size[:,None]*size
    for i in range(len(size)):
        weighted[:,i,i]-=own[:,inv==i].sum(1)
    freq=np.array([pairs[sep==d].sum() for d in range(8)])/(k*(k-1))
    pair=np.stack([c(weighted[:,sep==d].sum(1)/max(1,pairs[sep==d].sum())) for d in range(8)])
    auto=c(own.mean(1))
    other=freq@pair
    assert np.isclose(freq.sum(),1)
    if w==500:
        a,b,_=curves(x,w)
        assert np.allclose([auto-other,other],[a,b],atol=1e-10,rtol=0)
    if len(sites)>1:
        balanced=c((own@u).mean(1))
        distinct=c(cross[:,sep>0].mean(1))
    else:
        balanced=distinct=None
    return auto,other,balanced,distinct,freq,pair


def correlations(x,h,row):
    whole,l,r=[v.reshape(-1,len(h)) for v in windows(x)]
    i,j=np.triu_indices(len(h),1)
    for label,a,b in (("same",whole,whole),("gap",l,r)):
        def norm(y):
            v=np.linalg.norm(y,axis=0)
            return y/np.where(v>0,v,np.nan)
        raw=norm(a).T@norm(b)
        rho=((raw+raw.T)*.5)[i,j]
        pitch=np.abs(h[i]-h[j])
        for d in np.unique(pitch):
            vals=rho[(pitch==d)&np.isfinite(rho)]
            if vals.size:
                yield dict(row,window=label,pitch=d,pairs=len(vals),corr=vals.mean())


def spatial(index,length):
    if index=="flat":
        return np.ones((8,1))
    d=np.arange(8)
    design=np.column_stack([d==0,d>0]).astype(float)
    if index=="step":
        return design
    return np.column_stack([design,np.where(d>0,np.exp(-(d-1)*200/length),0.)])


def fit_fold(sample):
    own=np.mean([x[0] for x in sample],axis=0)
    mean=np.mean([p@c for _,p,c in sample],axis=0)
    pars,_=fit((own-mean,mean,np.zeros(65)))
    wave=rhythm(pars["hz"],pars["decay"])
    modes=np.array([WHITE,np.exp(-TIME/pars["tau"]),GLOBAL,wave])
    private=np.vstack([modes,FAST,np.exp(-TIME/pars["memory"])])
    auto=nnls(P@private.T,own[FIT])[0]@private
    weight=np.stack([p for _,p,_ in sample])
    count=weight.sum(0)
    avg=sum(p[:,None]*c for _,p,c in sample)/np.maximum(count[:,None],1e-15)
    def estimate(kind,length=0):
        geom=spatial(kind,length)
        X=np.kron(geom*np.sqrt(count[:,None]),P@modes.T)
        y=avg[:,FIT]*np.sqrt(count[:,None])
        coef=nnls(X,y.ravel())[0].reshape(-1,len(modes))
        pair=geom@coef@modes
        loss=sum((p[1:,None]*(c[1:,FIT]-pair[1:]@P.T)**2).sum() for _,p,c in sample)
        return auto,pair,loss,coef
    return estimate,pars,count


def freeze(data):
    folds,profile,params={},[],[]
    for mouse in sorted({k[0] for k in data}):
        fits={}
        for a in AREAS:
            for s in STATES:
                sample=[v for (m,b,t),v in data.items() if m!=mouse and a==b and s==t]
                assert len(sample)==6
                fn,p,count=fit_fold(sample)
                fits[a,s]={(kind,l):fn(kind,l) for kind,grid in [("flat",[0]),("step",[0]),("space",GRID)] for l in grid}
                for (kind,l),(_,_,loss,coef) in fits[a,s].items():
                    params.append(dict(test=mouse,area=a,state=s,model=kind,length=l,loss=loss,
                                       offsets="|".join(map(str,np.flatnonzero(count))),tau=p["tau"],
                                       hz=p["hz"],decay=p["decay"],memory=p["memory"],weights=json.dumps(coef.tolist())))
        scores={l:sum(v["space",l][2] for v in fits.values()) for l in GRID}
        best=min(scores,key=scores.get)
        for l,loss in scores.items():
            profile.append(dict(test=mouse,length=l,sse=loss,selected=l==best))
        for (a,s),v in fits.items():
            folds[mouse,a,s]=dict(flat=v["flat",0],step=v["step",0],space=v["space",best],fixed=v["space",400])
    pd.DataFrame(profile).to_csv("profile.csv",index=False)
    pd.DataFrame(params).to_csv("spatial_fit.csv",index=False)
    return folds

def run(rows,units):
    entries,design,cache,stats,train,targets=[],[],{},[],{},[]
    def add(row,kind,c):
        n=row["blocks"]
        gamma=c[1:11]/c[0]*(1-1/(n*T))
        key=(n,gamma.tobytes())
        if key not in cache:
            assert c[0]>0 and np.linalg.eigvalsh(toeplitz(np.r_[1.,gamma])).min()>0
            name="s"+str(len(entries))
            entries.append(dict(id=name,bins=n*T,width_ms=40,gamma=gamma.tolist(),order=5,
                                alternate_order=10,residual_5=None,residual_10=None))
            cache[key]=name
        design.append(dict(row,kind=kind,id=cache[key]))
    for r in rows:
        uid=r["asset"]
        u={a:units.loc[(uid,a),:] for a in AREAS}
        for s in (("NREM",) if r["day"] in ("other","reserve") else STATES):
            if r["day"]=="reserve":
                with np.load("rest_"+uid+".npz") as z:
                    raw={a:z[a] for a in AREAS}
            else:
                with np.load(uid+".npz") as z:
                    raw={a:z[a+"_"+s] for a in AREAS}
                assert all(sha256(x.tobytes()).hexdigest()==r[a+"_"+s] for a,x in raw.items())
            for cut in ("raw","clean","strict"):
                v={a:np.ones(len(u[a]),bool) if cut=="raw" else u[a][cut].to_numpy() for a in AREAS}
                m=min(mask.sum() for mask in v.values())
                small=min(u[a].shank[v[a]].nunique() for a in AREAS)
                if m<2:
                    assert cut=="strict"
                    continue
                for a in AREAS:
                    row=dict(asset=uid,day=r["day"],animal=r["animal"],state=s,area=a,blocks=r["blocks"],m=m,cut=cut)
                    h=u[a].shank.to_numpy()[v[a]]
                    x=raw[a][:,:,v[a]]
                    stats.extend(correlations(x,h,row))
                    if r["day"]=="reserve":
                        continue
                    for sec in (20,5,2):
                        w=sec*25
                        if cut!="clean" and sec==5:
                            continue
                        own,other,e,f,freq,pair=moments(x,h,w)
                        base=dict(row,seconds=sec)
                        add(base,cut,own/m+(1-1/m)*other)
                        if sec!=5 and cut!="strict":
                            matched=min(q["clean" if cut=="raw" else "strict"].sum() for q in u.values())
                            if matched>=2:
                                add(dict(base,m=matched),cut+"_matched",own/matched+(1-1/matched)*other)
                        if cut!="clean":
                            continue
                        if sec!=5 and small>=2:
                            add(dict(base,m=small),"few",own/small+(1-1/small)*other)
                            add(dict(base,m=small),"apart",e/small+(1-1/small)*f)
                        if r["day"]=="first" and sec==20:
                            scale=own[0]-other[0]
                            assert scale>0
                            train[r["animal"],a,s]=own/scale,freq,pair/scale
                        targets.append((base,freq,pair/(own[0]-other[0]) if sec==20 else None))
    assert len(train)==28
    pars=freeze(train)
    earlier=pd.read_csv("weights.csv").query("model=='gain'").set_index(["test","area","state"])
    transfer=[]
    for row,freq,c in targets:
        key=row["animal"],row["area"],row["state"]
        m=row["m"]
        proj=projection(row["seconds"]*25)
        for kind,(auto,cross,loss,coef) in pars[key].items():
            add(row,kind,proj@(auto/m+(1-1/m)*(freq@cross)))
        # Same training geometry in both regions, hence no sample-specific distance information.
        auto,cross,_,_=pars[key]["space"]
        shared=np.mean([q[1] for (mouse,_,_),q in train.items() if mouse!=key[0]],axis=0)
        add(row,"shared",proj@(auto/m+(1-1/m)*(shared@cross)))
        add(row,"gain",proj@covariance(earlier.loc[key],m))
        if c is not None and freq[1]>0 and freq[2:].sum()>0:
            def contrast(v):
                return v[1]-np.average(v[2:],axis=0,weights=freq[2:])
            measured=contrast(c)[FIT]
            pred=contrast(cross)@P.T
            transfer.append(dict(row,step_mse=np.mean(measured**2),space_mse=np.mean((measured-pred)**2),
                                 zero_lag=measured[0],predicted=pred[0]))
    pd.DataFrame(transfer).to_csv("transfer.csv",index=False)
    # Replay historical inputs before sending new profiles for estimation.
    prior={name:{v["id"]:v for v in read(name)} for name in ("gain","triad","modes")}
    table=pd.read_csv("plan.csv",dtype={"day":str})
    table=table[table.kind.eq("obs")&table.day.isin(["first","repeat","extra","other"])]
    lookup={(r.day,r.asset,r.state,r.area,r.seconds):prior[r.source][r.id] for r in table.itertuples()}
    diff=[]
    for q in design:
        if q["kind"]=="raw":
            old=lookup[q["day"],q["asset"],q["state"],q["area"],q["seconds"]]
            diff.append(max(abs(np.array(entries[int(q["id"][1:])]["gamma"])-old["gamma"])))
    print("Historical counts",len(diff),max(diff))
    assert len(diff)==240 and max(diff)<1e-9
    for r in list(prior["triad"].values())[:8]:
        entries.append(dict(r,id="audit_"+r["id"]))
    pd.DataFrame(design).to_csv("schedule.csv",index=False)
    pd.DataFrame(stats).to_csv("correlations.csv",index=False)
    Path("space.json").write_text(json.dumps(entries,separators=(",",":"),allow_nan=False)+"\n")
    print(len(design),"rows",len(entries),"unique fits")


def check():
    from itertools import combinations,product
    x=np.random.default_rng(487).poisson(.4,(3,500,6))
    h=np.array([1,1,1,2,2,4])
    for w in (500,50):
        a,b,e,f,p,_=moments(x,h,w)
        sample=[ix for s in combinations(np.unique(h),2) for ix in product(*(np.flatnonzero(h==i) for i in s))]
        def pop(ix):
            d,c,_=curves(x[:,:,ix],w)
            return d/2+c
        target=np.mean([np.mean([pop(ix) for ix in sample if tuple(h[list(ix)])==s],axis=0)
                        for s in combinations(np.unique(h),2)],axis=0)
        assert np.allclose(target,(e+f)/2)
    c=spatial("space",400)@np.array([.1,.01,.03])
    assert np.isclose(c[0],.1) and np.isclose(c[2],.01+.03*np.exp(-.5))


if __name__=="__main__":
    check()
    sessions=read("manifest")+[r for r in read("reserved") if r["day"]=="reserve"]
    run(sessions,pd.read_csv("units.csv").set_index(["asset","area"]).sort_index())
