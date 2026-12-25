"""Equal-duration test of states, with no concatenation across 60 s blocks."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import kurtosis

from events import analyse, dump, records, v1
from metrics import lag_cov

EXTRA = "b34d362747f1ef4d1ed33576d4d5b98af4d9482db8694e8a65dbf07e14b2dc07"


def regional(label,m,blocks):
    return dict(source=m["dandiset"],subject=m["subject"],session=m["session"],
                region=m["region"],context=m["context"],state=m["state"],units=len(m["unit_ids"]),
                blocks=len(blocks),start_s=[s[0] for s in m["intervals_s"]],cohort=label),blocks


def cases():
    for row in records():
        for meta,blocks in v1(row,["Wake","NREM","REM"]):
            yield dict(meta,cohort="three",context="ALL"),blocks
    with ZipFile("verified.zip") as z:
        receipt=json.loads(z.read("receipt.json"))
        assert not receipt["unavailable"] and len(receipt["verified"])==114
        for r in receipt["verified"]:
            data=z.read(str(r["index"])+".npz")
            assert sha256(data).hexdigest()==r["matrix_sha256"]
            with np.load(BytesIO(data)) as f:
                blocks=[x.astype(int).reshape(1500,2,-1).sum(1) for x in f.values()]
            yield regional("three",r["meta"],blocks)
    assert sha256(Path("extra.mat").read_bytes()).hexdigest()==EXTRA
    include={("000939","PoSub"),("000056","ADN"),("zenodo:19462601","PAG")}
    for item in loadmat("extra.mat",simplify_cells=True)["cohort"].values():
        m=json.loads(item["metadata"])
        if m["variant"]=="matched_controls" and (m["dandiset"],m["region"]) in include:
            yield regional("two",m,[x.T.astype(int) for x in item["counts"]])


def moments(uid,blocks):
    x=[a.sum(1).astype(float) for a in blocks]
    n=1500*len(x)
    local=lag_cov(x,5)
    cov=lag_cov(x,10,local=False)
    g=cov[1:]/cov[0]*(1-1/n)
    row=dict(id=uid,bins=n,order=5,alternate_order=10,width_ms=40,gamma=g.tolist())
    centered=[a-np.mean(x) for a in x]
    for p in (5,10):
        beta=np.linalg.solve(toeplitz(np.r_[1.,g[:p-1]]),g[:p])
        errors=[lfilter(np.r_[1.,-beta],[1.],a)[p:] for a in centered]
        ac=lag_cov(errors,20)
        row["residual_"+str(p)]=[kurtosis(np.concatenate(errors)),max(abs(ac[1:]/ac[0]))]
    return row,dict(rho200=local[5]/local[0],rho40=local[1]/local[0],fano=local[0]/np.mean(x),
                    mean_count=np.mean(x))


if __name__=="__main__":
    index={}
    for r in json.loads(Path("native_d2_input.json").read_bytes()):
        if r["layer"]=="NWB_matched" and r["width_ms"]==40:
            index[tuple(r["meta"][k] for k in ("dandiset","subject","region","session","context","state"))]=r
    out,series,seen=[],[],defaultdict(set)
    matched=0
    for meta,blocks in cases():
        key=tuple(meta[k] for k in ("source","subject","region","session","context","state"))
        uid="_".join((meta["cohort"],*key))
        if not blocks:
            print("No complete 60 s window",uid)
            continue
        seen[meta["cohort"],key[:-1]].add((meta["state"],len(blocks),meta["units"]))
        row,stats=moments(uid,blocks)
        if meta["cohort"]=="three" and meta["source"]!="V1":
            prev=index[key]
            np.testing.assert_allclose(row["gamma"],prev["gamma"],rtol=0,atol=1e-10)
            stats["native_id"]=prev["id"]
            matched+=1
        series.append(row)
        result,=analyse(dict(meta,id=uid,**stats),blocks,["main"])
        out.append(result)
        if len(out)%20==0:
            print("Completed",len(out),"records",flush=True)
    for (panel,key),items in seen.items():
        states={"Wake","NREM","REM"} if panel=="three" else {"Wake","NREM"}
        assert {v[0] for v in items}==states and len({v[1:] for v in items})==1,(key,items)
    assert matched==114 and len(series)==len({r["id"] for r in series})
    print("Replayed",matched,"archived inputs")
    dump("off.json",series)
    dump("states.json",out)
