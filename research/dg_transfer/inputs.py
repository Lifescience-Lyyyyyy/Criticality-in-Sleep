"""Shared measured inputs, residuals and matched high-order targets. Colab CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.signal import hilbert,sosfiltfilt
from reference import cosine,project,band,groups,CUT
from markers import early_marker,STATES
from segments import read,digest,population,gamma,regress,phase


def split(y,refs,n):
    # Preserve the original denominator across the entire decomposition.
    a,b=[v[n:] for v in y]
    den=np.linalg.norm(a)*np.linalg.norm(b)
    raw=cosine(a,b)
    def fit(indices,misalign=False):
        x=np.stack([refs[k] for k in indices],axis=2)
        if misalign:
            for block in (x[:n],x[n:]):
                block[:]=np.roll(block,len(block)//2,axis=0)
        u,v=[project(x,z,n)[0] for z in y]
        return (u*v).sum()/den,cosine(u,v)
    all_idx=range(len(refs))
    remaining,late=fit(all_idx)
    off=fit(all_idx,True)[0]
    total=raw-remaining
    first=total
    if len(refs)==2:
        first=(total+fit([1])[0]-fit([0])[0])/2
    return dict(original=raw,first=first,second=total-first,remaining=remaining,
                late=late,shifted=raw-off,aligned=off-remaining)


def adjusted(x,p):
    return np.concatenate([regress(y,h,np.arange(len(h))%2==1)
             for y,h in zip(np.array_split(x.astype(float),2),np.array_split(p,2))])


def dg(d,i,r,n):
    f=d["field"][i]
    ph=phase(f)
    x=adjusted(d["DG"][i],ph)
    amp=abs(hilbert(sosfiltfilt(CUT,f,padlen=1250),axis=1))
    v=band(amp.reshape(len(f),500,50).mean(2))
    refs=[v/v[:n].std()]
    y=[band(x[:,:,idx].mean(2)) for idx in groups(np.array(r["shank"]))]
    mark,_=early_marker(y,np.stack(refs,axis=2),n)
    out=dict(marker=mark,early_raw=cosine(y[0][:n],y[1][:n]),amp_only=split(y,refs,n)["remaining"])
    if r["group"]=="train":
        refs.append(band(adjusted(d["CA3"][i],ph).mean(2)))
        out["full"],_=early_marker(y,np.stack(refs,axis=2),n)
    out.update(split(y,refs,n))
    return out,population(x[n:],6).mean(0)


def control(d,i,n,partitions):
    a=d["CA3"][i]
    refs=[band(d[k][i].mean(2)) for k in ["CA1","RSC"]]
    return pd.DataFrame([split([band(a[:,:,h].mean(2)) for h in group],refs,n)
                         for group in partitions]).mean().to_dict()


def run():
    raw=read('verified_transfer')
    inputs,design,rows=[],[],[]
    rng=np.random.default_rng(71651)
    for r in raw:
        if r["reason"]!="pass":continue
        with np.load(r["asset"]+".npz") as data:
            d=dict(data)
        assert {k:digest(a) for k,a in d.items()}==r["hash"]
        n=(r["blocks"]+1)//2
        b=r["blocks"]-n
        external=r["group"]=="external"
        if external:
            parts=[np.array_split(rng.permutation(d["CA3"].shape[-1]),2) for _ in range(32)]
        for i,s in enumerate(STATES[:2]):
            meta={k:r[k] for k in ['group','animal','date','asset','blocks']}
            meta["state"]=s
            if external:
                rows.append(dict(meta,**control(d,i,n,parts)))
                continue
            q,c=dg(d,i,r,n)
            rows.append(dict(meta,**q))
            for h,seconds in enumerate([5,2],1):
                g=gamma(c[h],b)[:15]
                assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                for p,alt in [(5,10),(12,15)]:
                    key="trial"+str(len(inputs))
                    design.append(dict(meta,id=key,seconds=seconds))
                    inputs.append(dict(id=key,bins=b*500,width_ms=40,gamma=g.tolist(),
                       order=p,alternate_order=alt,residual_5=None,residual_10=None,
                       residual_12=None,residual_15=None))
    q=pd.DataFrame(rows)
    assert np.isfinite(q[['original','first','second','remaining','late','shifted']]).all().all()
    assert np.allclose(q.original,q['first']+q.second+q.remaining)
    old=pd.read_csv("states.csv").query("area=='DG'").set_index(["asset","state"])
    train=q[q.group=="train"].set_index(["asset","state"])
    assert len(train)==40
    for a,k in [('full','marker'),('late','both'),('early_raw','early_raw'),('original','raw')]:
        diff=(train[a]-old.loc[train.index,k]).abs().max()
        print("replay",k,diff)
        assert diff<1e-10
    assert np.isfinite(q.loc[q.group!="external","marker"]).all()
    q.to_csv('components.csv',index=False)
    pd.DataFrame(design).to_csv('design.csv',index=False)
    inputs.extend(dict(j,id="check_"+j["id"]) for j in read("states")[:8])
    Path('transfer.json').write_text(json.dumps(inputs,allow_nan=False,separators=(',',':'))+"\n")
    print(len(inputs)*2,"fits")
    print(q.groupby(["group","state"]).animal.agg(["size","nunique"]))


if __name__=="__main__":
    run()
