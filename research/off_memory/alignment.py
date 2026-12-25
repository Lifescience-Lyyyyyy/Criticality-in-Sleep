"""Rate-preserving alignment check for the three larger W/N/R cohorts."""
from pathlib import Path
import json

import numpy as np

from events import detect, dump
from extend import cases


def quantities(x,groups):
    # x[block, time, unit]. The four seeded partitions give eight detectors.
    a=np.stack([x[:,:,ids].sum(axis=2) for ids in groups])
    count=sum(len(detect(block)[0]) for group in a for block in group)
    pop=x.sum(axis=2)
    pop=pop-pop.mean(1,keepdims=True)
    rho=np.mean(pop[:,:-5]*pop[:,5:])/np.mean(pop**2)
    return np.array([count/len(groups)/len(x),rho])


if __name__=="__main__":
    ref={r["id"]:r for r in json.loads(Path("states.json").read_bytes())}
    output=[]
    rng=np.random.default_rng(54123)
    for m,blocks in cases():
        if m["cohort"]!="three" or m["source"] not in ("V1","000939","000552"):
            continue
        uid="_".join(m[k] for k in ("cohort","source","subject","region","session","context","state"))
        x=np.stack(blocks)
        groups=[np.random.default_rng(s).permutation(m["units"])[k::2] for s in range(901,905) for k in range(2)]
        actual=quantities(x,groups)
        np.testing.assert_allclose(actual,[ref[uid][k] for k in ("per_min","rho200")],atol=1e-9,rtol=0)
        draws=[]
        for j in range(12):
            idx=(np.arange(1500)[None,:,None]+rng.integers(1500,size=(len(x),1,m["units"])))%1500
            rotated=np.take_along_axis(x,idx,axis=1)
            if not j:
                np.testing.assert_array_equal(rotated.sum(1),x.sum(1))
            draws.append(quantities(rotated,groups))
        output.append(dict(id=uid,per_min=actual[0],rho200=actual[1],shifted=np.array(draws).tolist()))
    assert len(output)==90
    dump("alignment.json",output)
