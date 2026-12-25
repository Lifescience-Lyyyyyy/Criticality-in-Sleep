"""Transfer one- and two-component population models, without reading measured d2."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from colab_extract import fetch
from events import records, v1
from extend import moments
from prepare import write

STATES = ("Wake","NREM","REM")
REGIONS = ("V1","PoSub","CA1")
LAGS = np.arange(1,11)


def matrices():
    for r in records():
        for meta,blocks in v1(r,STATES):
            yield ("V1",meta["session"],meta["state"]),blocks
    work=defaultdict(list)
    for name,ds,offset in (("phase8","000552",0),("posub","000939",1000)):
        data=json.load(gzip.open(name+"-unit-windows-receipt.json.gz"))
        for r in data["verified"]:
            m=r["meta"]
            if m["dandiset"]==ds:
                work[m["asset_id"]].append(dict(r,index=r["index"]+offset))
    assert len(work)==17
    with ThreadPoolExecutor(4) as pool:
        for origin,restored in zip(work.values(),pool.map(fetch,work.values()),strict=True):
            for old,r in zip(origin,restored,strict=True):
                assert old["matrix_sha256"]==r["matrix_sha256"]
                m=r["meta"]
                with np.load(str(r["index"])+".npz") as f:
                    blocks=[x.astype(int).reshape(1500,2,-1).sum(1) for x in f.values()]
                yield (m["region"],m["subject"],m["state"]),blocks


def rotation_cov(blocks):
    # Average over all circular shifts exactly. Between-block population offsets survive.
    x=np.stack(blocks).astype(float)
    between=x.sum(2).mean(1).var()
    x-=x.mean(1,keepdims=True)
    fft=np.fft.rfft(x,axis=1)
    for power in (abs(fft.sum(2))**2,(abs(fft)**2).sum(2)):
        yield between+np.fft.irfft(power,axis=1)[:,:11].mean(0)/x.shape[1]


def fit_shape(a,first,model):
    if model=="single":
        result=minimize_scalar(lambda q:np.sum((a*q**LAGS[:2]-first)**2),
                               bounds=(np.exp(-4),np.exp(-.01)),method="bounded")
        assert result.success
        q=result.x
        return q**LAGS,-40/np.log(q)
    fast,slow=np.exp(-LAGS),np.exp(-LAGS/30)
    delta=a*(slow-fast)[:2]
    weight=np.clip(np.dot(first-a*fast[:2],delta)/np.dot(delta,delta),0,1)
    return (1-weight)*fast+weight*slow,weight


def predict(rows,features,region,target,model):
    # "all" is the descriptive swap experiment. "other" excludes the entire region.
    panel="swap" if target=="all" else "external" if target=="other" else "loo"
    shapes={}
    for state in STATES:
        if panel=="external":
            train=[np.mean(list(features[g,state].values()),axis=0) for g in REGIONS if g!=region]
        else:
            train=[v for sub,v in features[region,state].items() if sub!=target]
        a,r1,r2=np.mean(train,axis=0)
        assert 0<a<1
        shape,param=fit_shape(a,np.array([r1,r2]),model)
        shapes[state]=(a,shape,param)
    for magnitude,kernel in product(STATES,STATES):
        if panel!="swap" and magnitude!=kernel:
            continue
        a=shapes[magnitude][0]
        _,shape,param=shapes[kernel]
        uid="_".join([panel,model,region,target,magnitude,kernel])
        rows.append(dict(id=uid,mode=panel,model=model,region=region,subject=target,
                         magnitude=magnitude,kernel=kernel,amplitude=a,parameter=param,
                         gamma=(a*shape).tolist(),bins=0))


def main():
    old=Path("off.json").read_bytes()
    assert sha256(old).hexdigest()=="8e86a37ec70c17493ed453139e9b26914f32ae3e51d844cd4317266921edfa13"
    gamma={x["id"]:x["gamma"] for x in json.loads(old)}
    raw=Path("states.json").read_bytes()
    assert sha256(raw).hexdigest()=="c10bed5a279f2cfe8536ec72928fef33578a81c131de01083283a9ba1564255f"
    refs={(r["region"],r["subject"],r["state"]):r["id"] for r in json.loads(raw)
          if r["cohort"]=="three" and r["source"] in ("V1","000939","000552")}
    assert len(refs)==90
    rows=[]
    features=defaultdict(dict)
    for (region,subject,state),blocks in matrices():
        uid=refs.pop((region,subject,state))
        record,_=moments(uid,blocks)
        np.testing.assert_allclose(record["gamma"],gamma[uid],rtol=0,atol=1e-10)
        n=record["bins"]
        total=np.stack(blocks).sum(2)
        f=total.var()/total.mean()
        rho=np.array(gamma[uid])*n/(n-1)
        features[region,state][subject]=[1-1/f,*rho[:2]]
        joint,separate=rotation_cov(blocks)
        for mode,cov in (("joint",joint),("separate",separate)):
            rows.append(dict(id=mode+"_"+uid,mode=mode,region=region,subject=subject,
                             magnitude=state,kernel=state,bins=n,original=uid,original_rho200=rho[4],
                             fano=f,share=1-separate[0]/joint[0],gamma=(cov[1:]/cov[0]*(1-1/n)).tolist()))
    assert not refs
    for region,model in product(REGIONS,("single","mixture")):
        subjects=sorted(features[region,"Wake"])
        assert all(sorted(features[region,s])==subjects for s in STATES)
        for target in subjects+["all","other"]:
            predict(rows,features,region,target,model)
    for r in rows:
        r.update(order=5,alternate_order=10,width_ms=40,residual_5=None,residual_10=None)
    assert len(rows)==432
    write(rows,"transfer.json")


if __name__=="__main__":
    main()
