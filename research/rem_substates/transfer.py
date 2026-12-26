"""Chronological REM forecasting. No target spike summaries enter the predictors."""
import numpy as np
import pandas as pd
from evaluate import KEY, reliability
from itertools import product


def collect():
    p = pd.read_csv("profiles.csv")
    fits = pd.concat([pd.read_csv(name+"_fits.csv") for name in ("space","phase")])
    fits = fits[fits.id.isin(p.id)]
    assert fits.valid.all() and np.isfinite(fits.d2).all()
    ix = ["asset","animal","date","area","rule","kind","order"]
    values = p.merge(fits[["id","order","d2"]],on="id")
    assert len(values)==2*len(p)
    d = values.pivot(index=ix,columns="seconds",values="d2").reset_index()
    d["W"] = d[2]-d[5]
    old = pd.read_csv("effects.csv").query("mode=='regular' and state=='REM'")
    base = d[d.kind=="observed"].merge(old,on=["asset","area","order"])
    assert len(base)==80 and np.allclose(base.W,base.late,atol=1e-10,rtol=0)
    d.to_csv("distances.csv",index=False)
    return d


def estimates(d, meta):
    # A date is the unit within animal, including both sessions on July 2.
    g = d.groupby("animal")
    dates = g.size()
    assert len(d)==19 and len(dates)==7 and dates.min()>=2
    x = d.fraction-g.fraction.transform("mean")
    y = d.observed-g["observed"].transform("mean")
    xy = (x*y).groupby(d.animal).mean()
    xx = (x*x).groupby(d.animal).mean()
    avg = g.fraction.mean()
    slopes = (xy.sum()-xy)/(xx.sum()-xx)
    d["slope"] = d.animal.map(slopes)
    d["reference"] = d.animal.map((avg.sum()-avg)/6)
    d["adjusted"] = d.observed-d.slope*(d.fraction-d.reference)
    d["cal"] = g.cumcount()==0
    assert d[d.cal].equal.notna().all()
    # Check each date's presence explicitly before restricting mixture analyses.
    good = g.equal.count()
    matched = d[d.equal.notna() & d.animal.isin(good[good>=2].index)]
    st = []
    for cohort,frame,names in [("all",d,["observed","adjusted","fraction"]),
                                ("matched",matched,["observed","equal","bearing","free"]+
                                 [c for c in d if c.startswith("random")])]:
        for name in names:
            q = frame[KEY].assign(y=frame[name])
            info = dict(meta,cohort=cohort,measure=name,animals=q.animal.nunique(),dates=len(q))
            st.append(reliability(q,info))
    v = d.dropna(subset=["free","bearing"])
    animal = v.groupby("animal")[["bearing","free"]].mean()
    delta = animal.bearing-animal.free
    signs = np.array(list(product([-1,1],repeat=len(delta))))
    contrast = dict(meta,dates=len(v),mice=len(delta),bearing=animal.bearing.mean(),
                    free=animal.free.mean(),difference=delta.mean(),positive=(delta>0).sum(),
                    p=np.mean(abs(signs@delta)>=abs(delta.sum())-1e-12),
                    fraction_slope=xy.sum()/xx.sum(),slope_min=slopes.min(),slope_max=slopes.max())
    return st,contrast


def predict(d, meta):
    first = d[d.cal].set_index("animal")
    later = d[~d.cal].copy()
    assert len(later)==12 and (later.date>later.animal.map(first.date)).all()
    m = later.groupby("animal")[["observed","fraction"]].mean()
    methods = ["mean","raw","balanced","conditional"]+[c for c in d if c.startswith("random")]
    result = []
    for name in methods:
        for animal,q in later.groupby("animal"):
            train = m.drop(animal)
            i = train.index
            slope = first.loc[animal,"slope"] if name=="conditional" else 0.
            ref = first.loc[animal,"reference"]
            # One common slope from this fold's training animals applies to both sets.
            target = train.observed-slope*(train.fraction-ref)
            col = "equal" if name=="balanced" else name if name.startswith("random") else "observed"
            x = first[col]-slope*(first.fraction-ref)
            u = x.loc[i]-x.loc[i].mean()
            beta = 0. if name=="mean" else np.clip(u@target/(u@u),0,1)
            value = target.mean()+beta*(x[animal]-x.loc[i].mean())
            pred = value+slope*(q.fraction-ref)
            result.append(q[KEY].assign(**meta,method=name,initial=first.loc[animal,"date"],
                                        calibration=x[animal],slope=slope,beta=beta,observed=q.observed,
                                        fraction=q.fraction,predicted=pred,error=abs(q.observed-pred)))
    result = pd.concat(result,ignore_index=True)
    err = result.groupby(["animal","method"]).error.mean().unstack()
    scores = []
    for name in methods:
        gain = err.raw-err[name]
        scores.append(dict(meta,method=name,mae=err[name].mean(),gain=gain.mean(),
                           over_mean=(err["mean"]-err[name]).mean(),wins=(gain>1e-12).sum(),
                           ties=(abs(gain)<=1e-12).sum(),loo_min=(gain.sum()-gain.max())/6,
                           loo_max=(gain.sum()-gain.min())/6))
    return scores, result

def run():
    d = collect()
    occ = pd.read_csv("occupancy.csv")
    stable, contrasts, scores, dates, forecasts = [], [], [], [], []
    for (area,order),z in d.groupby(["area","order"]):
        for rule in ["first","local"]:
            meta = dict(area=area,order=order,rule=rule)
            v = z[z.rule.isin(["both",rule])].pivot(index=["asset"]+KEY,columns="kind",values="W")
            v = v.reset_index().merge(occ[occ.rule==rule][["asset","fraction"]],on="asset",validate="1:1")
            assert len(v)==20
            a = v.groupby(KEY).mean(numeric_only=True).reset_index()
            rows, stats = estimates(a,meta)
            stable.extend(rows)
            contrasts.append(stats)
            dates.append(a.assign(**meta))
            errs, pred = predict(a,meta)
            scores.extend(errs)
            forecasts.append(pred)
    for name, rows in [("stability",stable),("context",contrasts),("errors",scores)]:
        pd.DataFrame(rows).to_csv(name+".csv",index=False)
    pd.concat(dates,ignore_index=True).to_csv("dates.csv",index=False)
    pd.concat(forecasts,ignore_index=True).to_csv("forecasting.csv",index=False)
    print(pd.DataFrame(scores).query("area=='DG' and order==5 and rule=='first'")[["method","mae","wins"]])


if __name__ == "__main__":
    run()
