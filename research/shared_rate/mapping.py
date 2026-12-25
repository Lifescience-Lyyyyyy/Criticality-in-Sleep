"""Check whether author-assigned cortical units can be mapped to LFP columns."""
import json,h5py,remfile,numpy as np
from survey import source
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def mapping(r):
    url,meta=source("001695",r)
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        u=f["units"]
        e=f["general/extracellular_ephys/electrodes"]
        out=dict(asset=r["asset_id"],subject=r["subject"])
        k=u["maxWaveformCh"]
        out["description"]=str(k.attrs.get("description",""))
        labels=u["cell_area"].asstr()[:]
        peaks=k[:].ravel()
        out["peaks"]={a:sorted(set(map(int,peaks[labels==a]))) for a in sorted(set(labels))}
        out["coordinates"]={a:[np.min(u["y_position_probe"][:][labels==a]).item(),np.max(u["y_position_probe"][:][labels==a]).item()] for a in sorted(set(labels))}
        if "acquisition/ElectricalSeries/data" in f:
            g=f["acquisition/ElectricalSeries"]
            out["raw"]=[list(g),g["data"].shape,str(g.attrs.get("description",""))[:200]]
            if "starting_time" in g:
                out["raw"]+=[float(g["starting_time"][()]),float(g["starting_time"].attrs["rate"])]
        ids=e["id"][:]
        out["el"]=[int(min(ids)),int(max(ids)),len(ids)]
        out["eid"]=ids.tolist()
        out["location"]=Counter(e["location"].asstr()[:])
        for name,g in f.get("processing/ecephys/LFP",{}).items():
            if "data" not in g:continue
            d=g["data"]
            out["series"]=dict(path=g.name,shape=d.shape,chunks=d.chunks,dtype=str(d.dtype),compression=d.compression,
                               ids=g["electrodes"][:].tolist() if "electrodes" in g else [],desc=str(g.attrs.get("description",""))[:500])
            if "starting_time" in g:
                out["clock"]=[float(g["starting_time"][()]),float(g["starting_time"].attrs["rate"])]
        return out

if __name__=="__main__":
    tasks=[r for r in json.load(open("external.json")) if r.get('areas',{}).get('cortex') or
           (r.get("areas",{}).get("RSC") and "SleepStates" in r["blocks"])]
    with ThreadPoolExecutor(5) as pool:
        data=list(pool.map(mapping,tasks))
    for r in data:
        s=r.get("series",{})
        print(r["subject"],r["el"],s.get("shape"),r.get("clock"), {a:[min(v),max(v)] for a,v in r["peaks"].items()})
        if "cortex" in r["peaks"]: print(r.get("raw"),r["location"],r["coordinates"])
    stimulus=[]
    for row in json.load(open("pairs.json")):
        if row["area"]!="DG" or not row["events"] or "CA3" not in row["units"]: continue
        url,meta=source("000003",{"asset_id":row["asset"]})
        assert meta["digest"]["dandi:sha2-256"]==row["sha256"]
        with remfile.File(url) as z,h5py.File(z,"r") as f:
            for k in row["events"]:
                g=f["processing/events/"+k]
                obs=dict(asset=row["asset"],kind=k,fields=list(g))
                if "timestamps" in g:
                    a=g["timestamps"][:]
                    obs["hits"]=[t for t in row["starts"] if np.any((a>=t-6)&(a<t+25))]
                stimulus.append(obs)
    print(stimulus)
    data.append(dict(stimulus=stimulus))
    Path("mapping.json").write_text(json.dumps(data)+"\n")
