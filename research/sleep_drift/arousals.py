"""External descriptive check using the lab's microarousal intervals in rat hippocampus."""
from concurrent.futures import ThreadPoolExecutor
import json

import h5py
import numpy as np
import pandas as pd
import remfile
from survey import source


def compare(item):
    day,r = item
    url,meta = source("000213",r)
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        b = f["processing/behavior/sleep_states"]
        labels = b["label"].asstr()[:]
        start,end = b["start_time"][:],b["stop_time"][:]
        k = b["meanings_tables/label_meanings"]
        assert "microarousal" in dict(zip(k["value"].asstr()[:],k["meaning"].asstr()[:]))["MA"]
        row = dict(day=day,animal=r["subject"],asset=r["asset_id"],sha256=r["sha256"],
                   MA=int((labels=="MA").sum()),pairs=0)
        good = np.flatnonzero((labels[1:]=="MA") & (labels[:-1]=="NREM") &
                             (end[:-1]-start[:-1]>=42) & (start[1:]-end[:-1]>=0) &
                             (start[1:]-end[:-1]<=2))
        row["pairs"] = len(good)
        if not len(good):
            return row
        u = f["units"]
        units = np.flatnonzero(u["region"].asstr()[:]=="hpc")
        assert set(map(str,u["id"][:][units]))==set(map(str,r["ids"]["hpc"]))
        edges = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    # Two contiguous 20 s windows, buffered from NREM boundaries by at least a second.
    t = end[good,None]+np.array([-41.,-21.,-1.])
    counts = sum(np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],t),axis=1) for i in units)
    rates = counts/(20*len(units))
    row.update(early=rates[:,0].mean(),near=rates[:,1].mean(),delta=np.diff(rates,axis=1).mean(),
               positive=int((rates[:,1]>rates[:,0]).sum()))
    return row


if __name__=="__main__":
    tasks = [(day,r) for day,name in [("first","sources"),("repeat","repeat_sources")]
             for r in json.load(open(name+".json")) if r["ds"]=="000213"]
    with ThreadPoolExecutor(4) as pool:
        df = pd.DataFrame(pool.map(compare,tasks))
    print(df.drop(columns=["asset","sha256"]).round(4).to_string(index=False))
    df.to_csv("arousals.csv",index=False,float_format="%.10g")
