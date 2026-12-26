"""Animal-held-out prediction. Each mouse contributes equal total training weight."""
import numpy as np
import pandas as pd
from scorelag import read,flips
from markers import STATES, KEY

BASE = ["log_hz","log_units","fraction","r2"]
MODELS = {"mean":[],"base":BASE,"plus":BASE+["marker"],"raw":BASE+["early_raw"],
          "only":["marker"]}
INDEX = ["state",*KEY]


def dataset():
    fits = read("states_fits")
    assert len(fits)==496 and fits.valid.all()
    v = read("targets").merge(fits[["id","d2","order"]].rename(columns={"order":"p"}),on="id")
    assert len(v)==480 and ((v.p==v.order)|(v.p==v.alternate)).all()
    t = v.groupby(["p",*INDEX,"seconds"]).d2.mean().unstack()
    t["W"] = t[2]-t[5]
    t = t.rename(columns={2:"two",5:"distance"}).reset_index()
    old = read("predictions").query("model=='test' and area=='DG'").set_index(["p",*KEY])
    r = t[(t.state=="REM")&~((t.animal=="YutaMouse54")&(t.date=="2016-07-02"))].set_index(["p",*KEY])
    replay = abs(r[["two","distance","W"]].values-old.loc[r.index,["2","5","W"]].values).max()
    assert len(r)==72 and replay<1e-5
    print("REM date replay",len(r)*2,replay)
    hi = t[t.p>=10].groupby(INDEX)[["two","distance","W"]].mean().reset_index()
    hi["p"] = "high"
    x = read("states").query("area=='DG'").groupby(INDEX).mean(numeric_only=True).reset_index()
    d = pd.concat([t,hi]).merge(x,on=INDEX,validate="many_to_one")
    assert len(d)==285 and d.animal.nunique()==7
    d.to_csv("features.csv",index=False)
    return d


def predict(train,test,cols,outcomes):
    # State intercepts are not penalized. Training mice have 2 or 3 dates.
    w = 1/train.groupby(["state","animal"]).animal.transform("size").to_numpy()
    w /= w.sum()
    means = train.groupby(["state","animal"])[cols+outcomes].mean().groupby("state").mean()
    def center(t):
        return t[cols+outcomes].to_numpy()-means.loc[t.state].to_numpy()
    baseline = means.loc[test.state,outcomes].to_numpy()
    if not cols:
        return baseline
    v = center(train)
    a,y = v[:,:len(cols)],v[:,len(cols):]
    scale = np.sqrt(w@(a*a))
    x = a/scale
    z = (test[cols].to_numpy()-means.loc[test.state,cols].to_numpy())/scale
    beta = np.linalg.solve((x.T*w)@x+.1*np.eye(len(cols)),(x.T*w)@y)
    return baseline+z@beta


def score(d):
    rows = []
    for p,t in d.groupby("p",sort=False):
        targets = ["distance","W","two"]
        for mouse in t.animal.unique():
            train,test = t[t.animal!=mouse],t[t.animal==mouse]
            assert train.animal.nunique()==6 and set(test.state)==set(STATES)
            for name,cols in MODELS.items():
                u = predict(train,test,cols,targets)
                a = test[INDEX+targets].copy()
                a["model"],a["p"] = name,p
                for j,k in enumerate(targets):
                    a["pred_"+k] = u[:,j]
                    a["err_"+k] = abs(a[k]-u[:,j])
                rows.append(a)
    data = pd.concat(rows)
    data.to_csv("forecasts.csv",index=False)
    keys = ["p","model","animal"]
    mouse = data.groupby(keys+["state"]).mean(numeric_only=True).reset_index()
    pooled = mouse.groupby(keys).mean(numeric_only=True).reset_index()
    pooled["state"] = "all"
    mouse = pd.concat([mouse,pooled],ignore_index=True)
    mouse.to_csv("forecast_mice.csv",index=False)
    summary = mouse.groupby(["p","state","model"]).mean(numeric_only=True)
    summary.to_csv("mae.csv")
    print(summary.loc["high",["err_distance","err_W"]].round(5))
    return mouse

def compare(mouse):
    rows = []
    for (p,state),d in mouse.groupby(["p","state"]):
        for k in ("distance","W","two"):
            w = d.pivot(index="animal",columns="model",values="err_"+k)
            for ref in ("base","mean","raw"):
                diff = w[ref]-w.plus
                omit = (diff.sum()-diff)/6
                rows.append(dict(p=p,state=state,metric=k,ref=ref,gain=diff.mean(),
                        wins=sum(diff>0),low=omit.min(),high=omit.max(),p_flip=flips(diff)))
    q = pd.DataFrame(rows)
    q.to_csv("gains.csv",index=False)
    print(q.query("p=='high' and state=='all'").round(6).to_string(index=False))


def contrasts():
    rows = []
    z = read("states").pivot(index=["state",*KEY,"asset"],columns="area",values="both").dropna()
    b = read("matchedstates").set_index(["state",*KEY,"asset"])
    assert len(z)==54 and set(z.index)==set(b.index)
    for label,data in [("paired",z),("balanced",b),("shift_adjusted",b.rename(
                columns={"CA3":"omitted_C","DG":"omitted_D","DG_net":"DG","CA3_net":"CA3"}))]:
        tab = data.groupby(level=INDEX)[["CA3","DG"]].mean().groupby(level=["state","animal"]).mean()
        for s in STATES:
            v = tab.loc[s]
            diff = v.DG-v.CA3
            rows.append(dict(analysis=label,state=s,CA3=v.CA3.mean(),DG=v.DG.mean(),
                             gap=diff.mean(),positive=sum(diff>0),p=flips(diff)))
    pd.DataFrame(rows).to_csv("regional.csv",index=False)
    q = read("states").query("area=='DG'").groupby(INDEX)[["marker","both"]].mean().reset_index()
    ref = []
    for state,t in q.groupby("state"):
        g = t.groupby("animal").mean(numeric_only=True)
        a,b = g.marker,g.both
        baseline = (b.sum()-b)/6
        def loss(x):
            return abs(t.both-t.animal.map(x)).groupby(t.animal).mean()
        advantage = loss(baseline)-abs(t.both-t.marker).groupby(t.animal).mean()
        ref.append(dict(state=state,correlation=a.corr(b),direct=loss(baseline).mean()-advantage.mean(),
                        benchmark=loss(baseline).mean(),wins=sum(advantage>0),gain=advantage.mean()))
    pd.DataFrame(ref).to_csv("continuity.csv",index=False)


if __name__=="__main__":
    compare(score(dataset()))
    contrasts()
