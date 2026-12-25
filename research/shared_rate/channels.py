"""Audit cortical channel identities on the original recordings, before analysing signals."""
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import h5py,remfile
from survey import source

def read(r):
    url,m=source(r["ds"],r)
    assert m['digest']['dandi:sha2-256']==r["sha256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        e=f["general/extracellular_ephys/electrodes"]
        g=f.get("processing/ecephys/LFP/lfp")
        row=dict(id=r["asset_id"],ds=r['ds'],subject=r['subject'],columns=list(e),
                 acquisition=list(f.get("acquisition",{})),processing=list(f.get("processing",{})),
                 behavior=list(f.get("processing/behavior",{})),ecephys=list(f.get("processing/ecephys",{})))
        for k in ("location","group_name","region","label","layer","brain_region"):
            if k in e:
                v=e[k].asstr()[:]
                row[k]=Counter(v)
                if g is not None and k=="location":
                    row["lfp"]=Counter(v[g["electrodes"][:]])
        return row

if __name__=="__main__":
    items=json.load(open("plan.json"))["DG"]
    items+=[r for r in json.load(open("external.json")) if r.get("areas",{}).get("DG")]
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(read,items))
    Path("channels.json").write_text(json.dumps(rows)+"\n")
    print(rows[0],rows[-1],flush=True)
    print(Counter(k for r in rows for k in r.get("location",{})))
    print(Counter(k for r in rows for k in r.get("acquisition",{})))
