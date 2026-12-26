"""Exploratory checks after primary scoring, using only previously fitted windows."""
from itertools import combinations
import numpy as np
import pandas as pd
from evaluate import KEY, REP, reliability, forecast, by_mouse, moments


def paired(t, meta, stability, comparisons):
    z = t[t.group == "paired"]
    pair = z.pivot(index=KEY+["asset"], columns="state", values="blocks")
    assert pair.shape == (20, 2) and (pair.NREM == pair.REM).all()
    w = z.pivot(index=KEY+["asset"], columns="state", values="late").groupby(KEY).mean()
    long = t[t.group == "full"].set_index("asset").late
    reserve = long.loc[pair.index.get_level_values("asset")].to_numpy()
    w["reserve"] = pd.Series(reserve, index=pair.index).groupby(KEY).mean()
    assert len(w) == 19 and w.groupby("animal").size().min() >= 2
    cal = w.groupby("animal").head(1)
    future = w.drop(cal.index)
    assert len(future) == 12 and future.index.get_level_values(0).nunique() == 7
    for target in w.columns:
        stability.append(reliability(w[target].rename("y").reset_index(), dict(meta, target=target)))
        for source in w.columns:
            x = cal[source].to_numpy()[None, :]
            y = future[target].groupby("animal").mean()
            assert list(y.index) == list(cal.index.get_level_values(0))
            base, dx, beta = forecast(x, y.to_numpy())
            for i, mouse in enumerate(y.index):
                v = future.loc[mouse, target].values
                pred = base[i]+beta[0, i]*dx[0, i]
                comparisons.append(dict(meta, source=source, target=target, animal=mouse,
                                        date=cal.index[i][1], paired_minutes=pair.loc[cal.index[i], "REM"].mean()/3,
                                        dates=len(v), beta=beta[0, i], calibration=x[0, i],
                                        baseline=abs(v-base[i]).mean(), learned=abs(v-pred).mean()))


def drift(t, order):
    z = t[t.group.isin(REP)].pivot(index=KEY+["asset"], columns="group", values=["hz","late"])
    # A response uses B's firing change and vice versa. Zero change is the null.
    x = z["hz"][["LB","LA"]].values-z["hz"][["EB","EA"]].values
    y = z["late"][["LA","LB"]].values-z["late"][["EA","EB"]].values
    b = by_mouse(pd.DataFrame(dict(xx=(x*x).mean(1), xy=(x*y).mean(1), yy=(y*y).mean(1)),index=z.index))
    b["slope"] = (b.xy.sum()-b.xy)/(b.xx.sum()-b.xx)
    b["mse"] = b.yy-2*b.xy*b.slope+b.slope**2*b.xx
    b["D"] = by_mouse(pd.Series(y[:, 0]*y[:, 1]/2, index=z.index))
    b["order"] = order
    return b.reset_index()


def influence(t):
    full = t[t.group == "full"][KEY+["late"]].rename(columns={"late":"y"}).groupby(KEY).mean().reset_index()
    d = pd.read_csv("predicted.csv").query(
        "area=='DG' and order==5 and mode=='regular' and endpoint=='late' and target=='NREM' and minutes==5")
    for a, b in combinations(sorted(d.animal.unique()), 2):
        keep = d[~d.animal.isin([a,b])]
        y = keep.groupby("animal").y.mean()
        x = keep.groupby("animal").calibration.first()
        base, delta, beta = forecast(x.to_numpy()[None, :], y.to_numpy())
        pred = base+delta[0]*beta[0]
        actual = keep.y.to_numpy()
        i = y.index.get_indexer(keep.animal)
        gain = pd.Series(abs(actual-base[i])-abs(actual-pred[i])).groupby(i).mean()
        yield dict(drop1=a, drop2=b, icc=moments(full[full.animal.isin(y.index)])["icc"],
                   gain=gain.mean(), wins=(gain > 1e-12).sum())


if __name__ == "__main__":
    d = pd.read_csv("effects.csv").query("area=='DG' and mode!='equal'")
    stability, comparisons, rates = [], [], []
    for (order, mode), t in d.groupby(["order","mode"]):
        paired(t, dict(order=order, mode=mode), stability, comparisons)
        if mode == "regular":
            rates.append(drift(t, order))
            if order == 5:
                pd.DataFrame(influence(t)).to_csv("influence.csv", index=False)
    pd.concat(rates).to_csv("drift.csv", index=False)
    pd.DataFrame(stability).to_csv("paired_stability.csv", index=False)
    res = pd.DataFrame(comparisons)
    res.to_csv("paired_transfer.csv", index=False)
    print(res.query("order==5 and mode=='regular'").groupby(["source","target"])[["baseline","learned"]].mean().round(5))
    for z in rates:
        print(z.order.iloc[0], z.yy.mean(), z.mse.mean(), sum(z.D > 0), (z.D.sum()-z.D.max())/6, (z.D.sum()-z.D.min())/6)
