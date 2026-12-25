"""Animal-level scoring and exact paired sign tests, executed after MATLAB verification."""
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd

STATES = ["NREM","REM"]
LAGS = [f"rho{k}" for k in range(40,401,40)]
METRICS = ["d5","d10","rho40","rho200","rebound"]
NEW = ["DG-CA3","hpc-ls"]


def load():
    df = pd.DataFrame(json.loads(Path("pair.json").read_bytes())).set_index("id")
    fits = pd.read_csv("pair_fits.csv").pivot(index="id",columns="order",values="d2")
    assert set(fits.index) == set(df.index) and set(fits.columns) == {5,10}
    df[["d5","d10"]] = fits.loc[df.index].values
    g = np.stack(df.gamma)
    measured = df.bins.to_numpy()>0
    g[measured] /= 1-1/df.bins.to_numpy()[measured,None]
    df[LAGS] = g
    df["rebound"] = df.rho120-df.rho80
    return df.reset_index(drop=True)


def split(x):
    # x axes are animal, region, sleep state, feature.
    shared = x.mean(1,keepdims=True)
    offset = (x-shared).mean(2,keepdims=True)
    interaction = x-shared-offset
    assert np.allclose(interaction.mean(2),0) and np.allclose(interaction.mean(1),0)
    assert np.allclose(shared+offset+interaction, x)
    return shared, offset, interaction


def signs(x):
    flips = np.array(list(product([-1,1], repeat=len(x))))
    null = np.square(flips@x).sum(1)
    return np.mean(null >= null[-1]-1.e-12)


def decompose(data):
    components, effects, tests = [], [], []
    for (pair,model), d in data[data.model.isin(["full","matched"]) & data.state.isin(STATES)].groupby(["pair","model"]):
        areas = pair.split("-")
        animals = sorted(d.subject.unique())
        idx = pd.MultiIndex.from_product([animals,areas,STATES])
        fields = LAGS + ["rebound","d5","d10"]
        x = d.set_index(["subject","area","state"]).loc[idx,fields].values.reshape(len(animals),2,2,-1)
        assert np.isfinite(x).all()
        common, region, cross = split(x)
        for term, v in [("shared",common),("region",region),("interaction",cross)]:
            for i,block in enumerate(v.mean(0)):
                for j,row in enumerate(block):
                    components.append(dict(pair=pair,model=model,term=term,area=areas[i] if term!="shared" else "both",
                                           state=STATES[j] if term!="region" else "both",**dict(zip(fields,row))))
        for term,z in [("stable",2*region[:,0,0]),("interaction",4*cross[:,0,1])]:
            if term == "interaction":
                assert np.allclose(z,(x[:,0,1]-x[:,1,1])-(x[:,0,0]-x[:,1,0]))
            for subject,row in zip(animals,z):
                effects.append(dict(pair=pair,model=model,subject=subject,term=term,**dict(zip(fields,row))))
            if model == "matched" and pair in NEW:
                g = z[:,:10]
                tests.append(dict(pair=pair,term=term,n=len(z),rms=np.sqrt(np.mean(g.mean(0)**2)),p=signs(g)))
    tests.sort(key=lambda t:t["p"])
    assert len(tests) == 4
    high = 0
    for i,t in enumerate(tests):
        high = max(high,(len(tests)-i)*t["p"])
        t["holm"] = min(high,1.)
    return [pd.DataFrame(t) for t in (components,effects,tests)]


def evaluate(data):
    results = []
    for pair, d in data.groupby("pair"):
        areas = pair.split("-")
        animals = sorted(d.subject.unique())
        if len(animals)<3:
            continue
        for subject in animals:
            fold = d[d.subject==subject]
            def cells(frame,model,cols):
                return frame[frame.model==model].groupby(["area","state"])[cols].mean().loc[
                    pd.MultiIndex.from_product([areas,STATES])].values.reshape(2,2,-1)
            train = d[d.subject!=subject]
            y = cells(train,"matched",LAGS)
            mean, offset, _ = split(y[None])
            shared = np.broadcast_to(mean[0],y.shape)
            ref = {"shared":shared,"stable":shared+offset[0],"interaction":y,
                   "nrem_only":(y[::-1,1]+y[:,0]-y[::-1,0])[:,None],
                   "split":cells(train,"half",LAGS)[:,1:]}
            cols = LAGS+["d5","d10"]
            observed = cells(fold,"matched",cols)
            for model, expected in ref.items():
                states = STATES[-expected.shape[1]:]
                pred = fold[fold.model==model].set_index(["area","state"]).loc[
                    pd.MultiIndex.from_product([areas,states]),cols].to_numpy().reshape(2,len(states),-1)
                # Independent reconstruction from archived training cells checks leakage and axes.
                assert np.allclose(pred[:,:,:10],expected,atol=1.e-12,rtol=0)
                err = pred-observed[:,-len(states):]
                assert np.isfinite(err).all()
                targets = {"REM":err[:, -1]}
                if len(states)==2:
                    targets.update(sleep=err,change=err[:,1]-err[:,0])
                for task,e in targets.items():
                    a = abs(e).reshape(-1,len(cols)).mean(0)
                    results.append(dict(pair=pair,subject=subject,model=model,task=task,
                                        curve=a[:10].mean(),d5=a[-2],d10=a[-1]))
    return pd.DataFrame(results)

if __name__ == "__main__":
    data = load()
    print("Missing estimates", data[["d5","d10"]].isna().sum().to_dict())
    components, effects, tests = decompose(data)
    errors = evaluate(data)
    scores = errors.groupby(["pair","task","model"],as_index=False).agg(
        n=("subject","size"),curve=("curve","mean"),d5=("d5","mean"),d10=("d10","mean"))
    obs = data[data.model.isin(["matched","full"])]
    features = obs.groupby(["pair","area","state","model"],as_index=False)[METRICS].mean()
    for name in ["features","components","effects","tests","errors","scores"]:
        globals()[name].to_csv(name+".csv",index=False,float_format="%.10g")
    print(tests.to_string(index=False))
    print(scores[scores.task=="sleep"].to_string(index=False))
