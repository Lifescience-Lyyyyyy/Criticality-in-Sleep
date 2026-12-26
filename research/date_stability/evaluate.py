"""Animal-weighted stability, variance contrasts and prospective calibration."""
from itertools import permutations

import numpy as np
import pandas as pd

KEY = ["animal", "date"]
REP = ["EA", "EB", "LA", "LB"]


def measure():
    w = pd.read_csv("windows.csv")
    fits = pd.concat([pd.read_csv(f+"_fits.csv") for f in ("space", "repeat")])
    fits = fits[fits.id.isin(w.id)]
    assert fits.valid.all() and np.isfinite(fits.d2).all()
    fit = fits.pivot(index="id", columns="order", values="d2")
    assert set(fit.columns) == {5, 10} and fit.notna().all().all()
    idx = [k for k in w.columns if k not in ("seconds", "id")]
    values = []
    for order in fit.columns:
        w["d2"] = w.id.map(fit[order])
        t = w.pivot(index=idx, columns="seconds", values="d2").reset_index()
        assert t.notna().all().all()
        t["order"] = order
        t["late"], t["total"] = t[2]-t[5], t[2]-t[20]
        values.append(t)
    return pd.concat(values, ignore_index=True)


def moments(d):
    g = d.groupby("animal").y
    within = g.var().mean()
    between = g.mean().var()-(g.var()/g.size()).mean()
    return dict(between=between, within=within, icc=between/(between+within))


def by_mouse(d):
    return d.groupby(KEY).mean().groupby("animal").mean()


def reliability(d, meta):
    a = d.groupby(KEY).y.mean().reset_index()
    est = moments(a)
    loo = [moments(a[a.animal != name])["icc"] for name in a.animal.unique()]
    return dict(meta, **est, loo_min=min(loo), loo_max=max(loo))


def alignment(d):
    return d["xy"].mean()/np.sqrt(d["xx"].mean()*d["yy"].mean())


def contrasts(u, endpoint, meta, stability, changes, panels):
    t = u[u.group.isin(REP)].pivot(index=KEY+["asset"], columns="group",
                                   values=[endpoint, "hz", "power"])
    w = t[endpoint]
    d = w.copy()
    d["y"] = w.mean(axis=1)
    d["S"] = ((w.EA-w.EB)**2+(w.LA-w.LB)**2)/4
    d["D"] = (w.EA-w.LA)*(w.EB-w.LB)/2
    x = (w[["LA", "LB"]].values-w[["EA", "EB"]].values)
    d["dw"] = x.mean(axis=1)
    for factor in ("hz", "power"):
        z = t[factor]
        y = z[["LB", "LA"]].values-z[["EB", "EA"]].values
        d["d"+factor] = y.mean(axis=1)
        v = pd.DataFrame(dict(xy=(x*y).mean(1), xx=(x*x).mean(1), yy=(y*y).mean(1)), index=t.index)
        b = by_mouse(v)
        loo = [alignment(b.drop(i)) for i in b.index]
        changes.append(dict(meta, factor=factor, alignment=alignment(b),
                            loo_min=min(loo), loo_max=max(loo), mean_dw=by_mouse(d.dw).mean(),
                            mean_change=by_mouse(d["d"+factor]).mean(), same_direction=int((b.xy > 0).sum())))
    panels.append(d.reset_index().assign(**meta))
    est = reliability(d.reset_index(), dict(meta, panel="four"))
    k = d.groupby(KEY).y.transform("size")
    s, drift = by_mouse(d.S/k).mean()/4, by_mouse(d.D/k).mean()/2
    stability.append(dict(est, sampling=s, epoch=drift, date_residual=est["within"]-s-drift,
                          single_noise=by_mouse(d.S).mean(), single_epoch=by_mouse(d.D).mean()))

def forecast(x, y):
    # Columns index the test animal. Each row is a reassignment of calibration IDs.
    n = len(y)-1
    mean = (x.sum(axis=1, keepdims=True)-x)/n
    base = (y.sum()-y)/n
    xx = (x*x).sum(axis=1, keepdims=True)-x*x-n*mean*mean
    xy = (x@y)[:, None]-x*y-n*mean*base
    beta = np.clip(np.divide(xy, xx, out=np.zeros_like(xx), where=xx > 1e-14), 0, 1)
    return base, x-mean, beta


def predict(x, d, info, predictions, scores):
    d = d.groupby(KEY).y.mean().reset_index()
    y = d.groupby("animal").y.mean()
    assert len(y) == 7 and x.index.equals(y.index) and x.notna().all()
    a = y.index.get_indexer(d.animal)
    actual = d.y.to_numpy()
    # Include the observed assignment as row zero.
    shuffle = info["minutes"] == 5 and info["target"] in ("NREM", "REM")
    mat = np.array(list(permutations(x))) if shuffle else x.to_numpy()[None, :]
    base, delta, beta = forecast(mat, y.to_numpy())
    d = d.assign(**info, calibration=x.to_numpy()[a], baseline=base[a], beta=beta[0, a])
    weights = 1/np.bincount(a)[a]/len(y)
    loss0 = abs(actual-base[a])
    for name, weight in [("baseline", 0.), ("half", .5), ("full", 1.), ("learned", beta)]:
        pred = (base+weight*delta)[:, a]
        d[name] = pred[0]
        err = abs(pred-actual)
        improvement = (loss0-err)@weights
        gains = np.bincount(a, weights=loss0-err[0])/np.bincount(a)
        scores.append(dict(info, model=name, dates=len(d), mae=err[0]@weights,
                           bias=(pred[0]-actual)@weights, gain=improvement[0],
                           wins=int((gains > 1e-12).sum()), ties=int((abs(gains) <= 1e-12).sum()),
                           min_drop=(gains.sum()-gains.max())/6, max_drop=(gains.sum()-gains.min())/6,
                           tail=np.mean(improvement >= improvement[0]-1e-12) if shuffle and name != "baseline" else np.nan))
    predictions.append(d)


def run():
    data = measure()
    data.to_csv("effects.csv", index=False)
    first = data.sort_values(KEY+["session"]).drop_duplicates("animal").set_index("animal")
    assert len(first) == 7
    stability, changes, panels, predictions, scores = [], [], [], [], []
    for (area, order, mode), u in data.groupby(["area", "order", "mode"]):
        for endpoint in ("late", "total"):
            meta = dict(area=area, order=order, mode=mode, endpoint=endpoint)
            f = u.assign(y=u[endpoint])
            full = f[f.group == "full"]
            stability.append(reliability(full, dict(meta, panel="full")))
            if area == "DG" and mode != "five":
                contrasts(f, endpoint, meta, stability, changes, panels)
            if mode == "equal":
                continue
            initial = f[f.asset.isin(first.asset)]
            future = f[f.date > f.animal.map(first.date)]
            targets = dict(NREM=future[future.group == "full"],
                           brief=future[(future.group == "paired") & (future.state == "NREM")],
                           REM=future[future.state == "REM"])
            main = area == "DG" and mode == "regular"
            if main:
                targets.update(early_B=initial[initial.group == "EB"],
                               late_pair=initial[initial.group.isin(["LA", "LB"])])
            for target, d in targets.items():
                doses = [("EA", 5)]
                if main and target in ("NREM", "REM"):
                    doses += [("short", 2), ("long", 10)]
                for group, minutes in doses:
                    x = initial[initial.group == group].set_index("animal").y.sort_index()
                    predict(x, d, dict(meta, target=target, minutes=minutes), predictions, scores)
    for name, result in (("stability", stability), ("changes", changes), ("scores", scores)):
        pd.DataFrame(result).to_csv(name+".csv", index=False)
    pd.concat(panels, ignore_index=True).to_csv("replicates.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv("predicted.csv", index=False)
    print(len(stability), len(changes), len(scores), "rows")


if __name__ == "__main__":
    run()
