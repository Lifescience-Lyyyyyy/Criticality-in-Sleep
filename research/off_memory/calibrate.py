"""Follow-up diagnostics. Reuse matched V1 pairs and the preceding sleep model."""
from collections import defaultdict

import numpy as np

from events import dump, evaluate, records, v1
from model import sample


def profile(row, pairs):
    # Preserve event, control, pre-count and the sample across all five post delays.
    (meta,blocks),=v1(row,["NREM"])
    series=np.stack(blocks)
    output=[]
    for seed in range(901,905):
        ids=np.random.default_rng(seed).permutation(meta["units"])
        for side in range(2):
            cols=ids[1-side::2]
            b=series[:,:,cols].sum(2)
            c=np.pad(b.cumsum(axis=1),((0,0),(1,0)))
            p=pairs[(pairs[:,0]==seed)&(pairs[:,1]==side)]
            ib,x,y,y0,_,_,w,i,h=p[:,2:].T
            np.testing.assert_array_equal(c[ib,i]-c[ib,i-2],x)
            np.testing.assert_array_equal(c[ib,h]-c[ib,h-2],x)
            np.testing.assert_array_equal(c[ib,i+w+2]-c[ib,i+w],y)
            np.testing.assert_array_equal(c[ib,h+w+2]-c[ib,h+w],y0)
            keep=np.maximum(i,h)+w+6<=1500
            ib,x,w,i,h=(a[keep] for a in (ib,x,w,i,h))
            for k in range(5):
                post=[c[ib,t+w+k+2]-c[ib,t+w+k] for t in (i,h)]
                off,active=np.corrcoef([x,*post])[0,1:]
                output.append(dict(session=meta["session"],seed=seed,side=side,
                                   pairs=int(keep.sum()),delay_ms=40*k,off=off,active=active,delta=off-active))
    return output


def model_check(rep):
    samples=defaultdict(list)
    for j in range(6):
        seed=17100+6*rep+j
        for partial in (False,True):
            for name,x in sample(seed,follow_up=partial):
                if name not in ("gate","reset","dual","continuous","constant"):
                    continue
                # Equal Poisson thinning conditional on the simulated population intensity.
                x=x.astype(int)
                a=np.random.default_rng(seed+5000).binomial(x,.5)
                samples[name].extend(np.split(np.column_stack([a,x-a]),2))
    for name,blocks in samples.items():
        for direction in (0,1):
            for variant in ("main","guard"):
                yield dict(rep=rep,branch=name,**evaluate(blocks,901,direction,variant))


if __name__=="__main__":
    with np.load("matched.npz") as pairs:
        rows=[x for r in records() for x in profile(r,pairs[r["session"]])]
    assert len(rows)==520
    dump("delays.json",rows)
    sims=[r for rep in range(20) for r in model_check(rep)]
    assert len(sims)==400
    dump("calibration.json",sims)
