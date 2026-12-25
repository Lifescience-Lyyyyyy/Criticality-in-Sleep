"""Verify the original 20 kHz V1 spike labels and reproduce the 26 NREM windows."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
import gzip
from pathlib import Path
import time
import urllib.request

import numpy as np
from scipy.io import loadmat


def get(row):
    target = Path(row["file"])
    for trial in range(3):
        try:
            if not target.exists():
                with urllib.request.urlopen(row["url"], timeout=90) as stream:
                    data = stream.read()
                assert len(data)==row["bytes"] and md5(data).hexdigest()==row["md5"]
                target.write_bytes(data)
            data = target.read_bytes()
            assert md5(data).hexdigest()==row["md5"]
            return dict(session=row["session"], md5=row["md5"], sha256=sha256(data).hexdigest())
        except OSError:
            if trial==2:
                raise
            time.sleep(3)


def load_v1(row):
    m = loadmat(row["file"],variable_names=["st","clu","WAKE","NREM","REM"])
    t = m["st"].ravel()*20000
    assert np.max(abs(t-np.rint(t))) < .0001 and np.all(np.diff(t)>=0)
    t = np.rint(t).astype(np.int64)
    ids, u = np.unique(m["clu"].ravel(),return_inverse=True)
    assert len(u)==len(t)==row["spikes"] and len(ids)==row["units"]
    intervals={}
    for state in ("NREM","REM","WAKE"):
        x=m[state]*20000
        assert np.max(abs(x-np.rint(x)),initial=0)<.0001
        intervals[state]=np.rint(x[x[:,1]>x[:,0]]).astype(np.int64)
    a=np.concatenate(list(intervals.values()))
    a=a[a[:,0].argsort()]
    assert np.all(a[1:,0]>=a[:-1,1])
    return t,u,ids,intervals


def records():
    return json.loads(Path("mouse-preparation.json").read_bytes())["sessions"]


if __name__=="__main__":
    refs={}
    for label,path in (("full","v1_counts.json.gz"),("late","v1check_counts.json.gz")):
        for x in json.load(gzip.open(path))["cases"]:
            if x["window"]==label and x["category"]=="v1_observed" and x["state"]=="NREM":
                refs[x["session"],label]=x
    rows=records()
    assert len(refs)==26 and len(rows)==13
    with ThreadPoolExecutor(3) as pool:
        receipts=list(pool.map(get,rows))
    for row,r in zip(rows,receipts):
        t,u,ids,iv=load_v1(row)
        for label in ("full","late"):
            x=refs[row["session"],label]
            start,end=iv["NREM"][x["segment_index"]]
            start+=x.get("start_bin",0)*800
            edges=start+np.arange(3001)*800
            assert edges[-1]<=end
            np.testing.assert_array_equal(np.diff(np.searchsorted(t,edges)),x["counts"][0])
        r.update(units=len(ids),seconds={k:float((a[:,1]-a[:,0]).sum()/20000) for k,a in iv.items()})
        print(r["session"],r["units"],r["seconds"],flush=True)
    Path("v1_sources.json").write_text(json.dumps(receipts,indent=2)+"\n")
    print("Verified 26 archived windows")
