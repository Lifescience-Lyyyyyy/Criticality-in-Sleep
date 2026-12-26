"""Retrieve labelled blocks and prepare counts in Colab. Do not export arrays."""
import json,time
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py,remfile
import pandas as pd
import numpy as np
from probes import eligible,access
from recoverstates import STATES,lfp_chunks,lfp_read,intervals,spaced
from segments import read,digest


def clean(u,ix,edges,raw,width):
    # Same duplicate rules as spatial_length/extract.py, allowing ten contacts.
    h=u["shank"][:].astype(int)
    ids=u["id"][:]
    assert np.array_equal(edges[1:],u["waveforms_index_index"][:])
    assert np.all(np.diff(np.r_[0,u["electrodes_index"][:]])[ix]==width)
    w=u["waveforms"]
    offsets=u["waveforms_index"]
    templates={}
    for i in ix:
        n=min(96,edges[i+1]-edges[i])
        lo=(edges[i]+edges[i+1]-n)//2
        start=int(offsets[lo-1]) if lo else 0
        stop=int(offsets[lo+n-1])
        assert stop-start==width*n
        y=w[start:stop].reshape(-1,width,32).astype(float)
        peak=np.abs(y).max((1,2))
        good=y[(peak>0)&(peak<=20000)]
        if len(good)>=20:
            t=np.median(good,axis=0)
            t-=t.mean(1,keepdims=True)
            if np.linalg.norm(t)>0:
                templates[i]=t.ravel()/np.linalg.norm(t)
    spikes={i:raw[edges[i]:edges[i+1]] for i in ix}
    drop=set()
    for i,k in combinations(ix,2):
        a,b=sorted([spikes[i],spikes[k]],key=len)
        test=a[np.linspace(0,len(a)-1,min(2048,len(a)),dtype=int)]
        def hits(x):
            return np.count_nonzero(np.searchsorted(b,x+.00020001)>np.searchsorted(b,x-.00020001))
        count=hits(test)
        if count>=.1*len(test) and len(test)<len(a):
            test,count=a,hits(a)
        suspect=count>=20 and count>=.2*len(test)
        if h[i]==h[k] and {i,k}<=templates.keys():
            suspect |= (templates[i]@templates[k]>=.95)
        if suspect:
            drop.add(min([i,k],key=lambda j:(len(spikes[j]),-ids[j])))
    return np.array([i for i in ix if i not in drop],dtype=int),len(templates)


def external(f):
    t=f['intervals/SleepStates']
    s={k:[] for k in STATES}
    pulses=f.get('acquisition/pulses')
    if pulses:
        a,z=pulses["start_time"][:],pulses["stop_time"][:]
    for k,l,h in zip(t['state'].asstr()[:],t["start_time"][:],t["stop_time"][:]):
        if k not in s: continue
        for x in np.arange(l+1,h-21+1e-6,20):
            if pulses is None or not ((a<x+25)&(z>x-5)).any():
                s[k].append(float(x))
    return s


def one(r):
    key=r["asset"]
    group=r['group']
    url=access(r)
    result={k:r[k] for k in ('asset','group','animal','sha256','ds')}
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        result['date']=f['session_start_time'].asstr()[()][:10]
        old=r.get('old')
        cortex=group=='external'
        slots=external(f) if cortex else intervals(f,"000003")
        if old:
            slots_orig={a:old[a]['starts'] for a in STATES}
            assert all(np.isin(slots_orig[k],slots[k]).all() for k in STATES)
            slots=slots_orig
        if cortex and not all(slots.values()):
            return dict(result,reason='insufficient post-stimulation intervals')
        n=min([len(slots[k]) for k in (STATES[:2] if cortex else STATES)])
        if not old:n=min(32,n)
        assert n>=12,(key,n)
        times=np.array([sorted(slots[k]) if old else spaced(sorted(slots[k]),n) for k in STATES[:2]])
        assert times.shape==(2,n) and np.diff(np.sort(times.ravel())).min()>=20-1e-7
        result.update(blocks=n,times=times.tolist(),rem_blocks=len(slots['REM']))
        u=f['units']
        region=u["cell_area" if cortex else "region"].asstr()[:]
        ids=u['id'][:]
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
        assert len(set(ids))==len(ids) and edges[-1]==len(raw)
        areas=('CA3','CA1','RSC') if cortex else (('DG','CA3') if old else ('DG',))
        out={}
        t=times[:,:,None]+np.arange(501)*.04-1e-10
        result["units"]={}
        for a in areas:
            ix=np.flatnonzero(region==a)
            if old:
                m=pd.read_csv("units.csv")
                q=m[(m.asset==key)&(m.area==a)]
                assert np.array_equal(ids[ix],q.unit)
                ix=ix[q.clean.to_numpy()]
            elif not cortex:
                ix,num=clean(u,ix,edges,raw,r['contacts'][0])
                result.update(templates=num,removed=int(np.sum(region==a)-len(ix)))
            if a=="DG":
                h=u["shank"][:][ix].astype(int)
                if len(ix)<6 or len(np.unique(h))<2:
                    return dict(result,reason="clean size or shanks")
                result['shank']=h.tolist()
            result["units"][a]=ids[ix].astype(int).tolist()
            x=[raw[edges[i]:edges[i+1]] for i in ix]
            assert all(np.all(np.diff(v)>=0) for v in x)
            counts=np.stack([np.diff(np.searchsorted(v,t),axis=-1) for v in x],axis=-1)
            assert 0<=counts.min()<=counts.max()<256
            out[a]=counts.astype("uint8")
        if not cortex:args=lfp_chunks(f,times.ravel())
    if not cortex:out["field"]=lfp_read(url,*args).reshape(2,n,-1)
    result["hash"]={a:digest(d) for a,d in out.items()}
    if old:
        for i,s in enumerate(STATES[:2]):
            ix=np.argsort(np.argsort(old[s]['starts']))
            for a,d in out.items():
                assert digest(d[i][ix])==old[s][a],(key,s,a)
    np.savez_compressed(key+".npz",**out)
    return dict(result,reason="pass")


def fetch(r):
    cache=Path(r['asset']+'.checked')
    if cache.exists():return json.loads(cache.read_text())
    for i in range(3):
        try:
            row=one(r)
            cache.write_text(json.dumps(row))
            print(row["group"],row['animal'],row['date'],row['reason'],flush=True)
            return row
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(4)


if __name__=='__main__':
    train={}
    for r in read('sessions'):
        if r['state']=='unstaged':continue
        train.setdefault(r['asset'],dict(r,group="train",ds="000003",old={}))["old"][r["state"]]=r
    layout={q["asset"]:q for q in read("layout")}
    items=[]
    for r in read("coverage"):
        if not eligible(r):continue
        if r['ds']=='001695':
            items.append(dict(r,group="external"))
        else:
            items.append(dict(r,group="test",contacts=layout[r['asset']]['contacts']))
    items+=list(train.values())
    assert len(items)==len({r['asset'] for r in items})==56
    with ProcessPoolExecutor(4) as p:
        rows=list(p.map(fetch,items))
    ok=[r for r in rows if r['reason']=='pass']
    groups={g:{a['animal'] for a in ok if a['group']==g} for g in ('test','train','external')}
    print(groups)
    assert len(groups['test'])>=5 and len(groups['train'])==7 and not groups['test']&groups['train']
    Path("verified_transfer.json").write_text(json.dumps(rows,indent=1)+"\n")
