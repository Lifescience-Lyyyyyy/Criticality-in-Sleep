"""Read each pinned NWB spike column once, validating against prior paired-session hashes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from collections import Counter
import json
import h5py, numpy as np, pandas as pd, remfile
from survey import source,V
V["001880"]="0.261007.1849"
from plan import spaced

def read(r):
    key=r["asset"]
    file=Path(key+".npz")
    note=Path(key+".manifest")
    if file.exists() and note.exists():
        return json.loads(note.read_text())
    ds=r["ds"]
    url,m=source(ds,{"asset_id":key})
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    region=r["area"]
    field={"000003":"region","001695":"cell_area","001880":"location"}[ds]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        events=list(f.get("processing/events",{}))
        labels=f["units/"+field].asstr()[:]
        u=f["units"]
        names=u["id"][:].astype(str)
        assert len(set(names))==len(names)
        j=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
        assert j[-1]==len(raw)
        assert all(np.all(np.diff(raw[a:b])>=0) for a,b in zip(j,j[1:]))
        detail={}
        if region=="explore":
            detail["columns"]=list(u)
            g=f["processing/ecephys/LFP"]
            detail["fields"]=list(g)
            for l in g:
                if "data" in g[l]:
                    a=g[l]
                    detail["lfp"]=[l,list(a),a["data"].shape,a["data"].chunks]
                    if "starting_time" in a:
                        detail["clock"]=[float(a["starting_time"][()]),float(a["starting_time"].attrs["rate"])]
            detail["firstlast"]=[float(raw.min()),float(raw.max())]
            starts=spaced(np.arange(np.ceil(raw.min())+2,raw.max()-122,120.),60)
            times=np.array([a+20*k for a in starts for k in range(6)])
            assert len(starts)>0
        else:
            times=np.array(r["starts"])
    dt=.005 if region=="CA3" else .04
    edges=times[:,None]+np.arange(round(20/dt)+1)*dt-1e-10
    areas={"CA3","DG","CA1","cortex","RSC"}.intersection(labels)
    counts={}
    ids={}
    for k in sorted(areas):
        idx=np.flatnonzero(labels==k)
        x=np.stack([np.diff(np.searchsorted(raw[j[i]:j[i+1]],edges),axis=1) for i in idx],axis=2)
        assert x.min()>=0 and x.max()<256 and x.sum()>0
        counts[k]=x.astype(np.uint8)
        ids[k]=names[idx].tolist()
    hashes={k:sha256(x.tobytes()).hexdigest() for k,x in counts.items()}
    if region!="explore":
        assert ids[region]==r["units"] and hashes[region]==r["arrays"]["counts"],(key,region)
    if region=="CA3":
        assert hashes["CA1"]==r["ca1_hash"] and ids["CA1"]==r["ca1_ids"].split()
    out=dict(asset=key,animal=r["animal"],group=r["day"],ds=ds,area=region,sha256=r["sha256"],
             starts=times.tolist(),units=ids,hashes=hashes,events=events,**detail)
    np.savez_compressed(file,**counts)
    note.write_text(json.dumps(out))
    return out

if __name__=="__main__":
    x=json.load(open("selected.json"))
    ca=pd.read_csv("control_sessions.csv").set_index("asset").to_dict("index")
    items=[dict(r,**{k:ca[r["asset"]][k] for k in ("ca1_hash","ca1_ids")}) for r in x if r["asset"] in ca]
    items+=[r for r in x if r["area"]=="DG"]
    items+=[dict(r,asset=r["asset_id"],animal=r["subject"],area="explore",day="unstaged") for r in
            json.load(open("external.json")) if r.get("areas",{}).get("DG") and r["areas"].get("cortex")]
    assert len(ca)==56 and len(items)==len({r["asset"] for r in items})==79
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(read,items),1):
            rows.append(r)
            if i%10==0: print("Validated",i,flush=True)
            if r["area"]=="explore":print(r["animal"],len(r["starts"]),r["lfp"],r["columns"],r["firstlast"])
    print(Counter((r["group"],tuple(sorted(r["units"]))) for r in rows))
    print("Event keys",Counter(k for r in rows for k in r["events"]))
    Path("pairs.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
