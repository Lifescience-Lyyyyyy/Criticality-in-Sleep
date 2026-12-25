"""Descriptive check of same-unit versus other-unit Wake calibration, no refits."""
from itertools import product
import numpy as np
from score import inputs, table, STATES, REGIONS


def pairing():
    units,_,subjects,dist,curves = inputs()
    rows, sensitivity = [], []
    for g,p,t,model in product(REGIONS,(5,10),STATES[1:],("total","within","split")):
        ids = subjects[g]
        obs = np.array([dist[units[g,s,t]["id"],p] for s in ids])
        pred = np.array([dist[curves[model,g,s,t]["id"],p] for s in ids])
        losses = abs(pred[:,None]-obs[None,:])
        same = losses.diagonal().mean()
        other = losses[~np.eye(len(ids),dtype=bool)].mean()
        # The first server returned flag=0 for one CA1 fit. Exclude the animal in all arms.
        keep = [not (g=="CA1" and s=="e14_1m1") for s in ids]
        sensitivity.append(dict(region=g,order=p,state=t,model=model,n=sum(keep),
                                mae=losses.diagonal()[keep].mean()))
        rows.append(dict(region=g,order=p,state=t,model=model,matched=same,
                         other=other,delta=same-other))
    table("pairing",rows)
    table("sensitivity",sensitivity)


if __name__=="__main__":
    pairing()
