"""Transfer normalized temporal contributions to an unseen region on Colab CPU."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz

from prepare import write

REGIONS = ("V1", "PoSub", "CA1")
STATES = ("Wake", "NREM", "REM")
TERMS = ("own", "cross", "between")
DIGEST = "984da4562d70f342e180c1fbf4d1c397e1d0fc4bf8afe710474e3b050fa580e4"


def vector(r):
    return np.array([r["own"], r["cross"], [r["between"]]*11])


def gain(x, y, weights):
    # x, y are centered, one row per training unit.
    den = weights @ (x*x).sum(1)
    return float(np.clip(weights @ (x*y).sum(1)/den, 0, 1)) if den else 0.


def forecast(train, weights, target_wake):
    """train: unit × state × term × lag. No sleep of the target enters here."""
    mean = np.average(train, axis=0, weights=weights)
    x = (train-mean)[:,:,:,1:]
    for i, state in enumerate(STATES):
        template = mean[i,:,1:].sum(0)
        normalized = train[:,i,:2,1:]/train[:,i,:2,:1]
        curves = np.average(normalized, axis=0, weights=weights)
        separate = mean[i,:2,0] @ curves + mean[i,2,0]
        yield "template", "all", state, template, None
        yield "factorized", "all", state, separate, None
        if i == 0:
            continue
        w, y = x[:,0], x[:,i]
        a = gain(w.sum(1), y.sum(1), weights)
        b = gain(w[:,:2].sum(1), y[:,:2].sum(1), weights)
        split = np.array([gain(w[:,j], y[:,j], weights) for j in range(3)])
        gains = dict(total=np.repeat(a,3), within=np.array([b,b,split[2]]), split=split)
        for j, term in enumerate(TERMS):
            gains["no_"+term] = split*(np.arange(3)!=j)
        for subject, wake in target_wake.items():
            offset = wake[:,1:]-mean[0,:,1:]
            for model, coefs in gains.items():
                pred = template + coefs @ offset
                yield model, subject, state, pred, coefs.tolist()


def run():
    raw = Path("components.json").read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    panel = {(r["region"],r["subject"],r["state"]): vector(r) for r in json.loads(raw)}
    subjects = {g:sorted(s for h,s,t in panel if g==h and t=="Wake") for g in REGIONS}
    assert len(panel)==90 and [len(subjects[g]) for g in REGIONS]==[13,11,6]
    rows = []
    for g in REGIONS:
        ids = [(h,s) for h in REGIONS if h!=g for s in subjects[h]]
        weights = np.array([.5/len(subjects[h]) for h,s in ids])
        train = np.array([[panel[h,s,t] for t in STATES] for h,s in ids])
        wake = {s:panel[g,s,"Wake"] for s in subjects[g]}
        for model, sub, state, pred, gains in forecast(train,weights,wake):
            uid = "_".join([model,g,sub,state])
            eig = np.linalg.eigvalsh(toeplitz(np.r_[1.,pred]))[0]
            assert eig>0, (uid,eig)
            rows.append(dict(id=uid,region=g,subject=sub,state=state,model=model,gains=gains,
                             min_eigenvalue=eig,gamma=pred.tolist(),bins=0,width_ms=40,
                             order=5,alternate_order=10,residual_5=None,residual_10=None))
    assert len(rows)==378
    print("Minimum Toeplitz eigenvalue", min(r["min_eigenvalue"] for r in rows))
    write(rows,"parts.json")


if __name__=="__main__":
    run()
