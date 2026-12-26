"""Paired order decomposition and strict forward calibration of REM window effects."""
from itertools import product
import numpy as np
import pandas as pd

from evaluate import KEY, forecast, reliability


def readfits():
    p = pd.read_csv("windows_theta.csv")
    f = pd.concat([pd.read_csv(k+"_fits.csv") for k in ["space","phase","theta"]])
    f = f[f.id.isin(p.id)]
    assert f.valid.all() and np.isfinite(f.d2).all()
    q = p.merge(f[["id","order","d2"]],on="id")
    assert len(q)==2*len(p)
    model = q[q.signal=="synthetic"].pivot(index=["fraction","hz","tau","order"],columns="seconds",values="d2")
    model["W"] = model[2]-model[5]
    model.to_csv("synthetic.csv")
    ix = KEY+["asset","area","kind","signal","history","order"]
    j = q[q.signal!="synthetic"]
    t = j.pivot(index=ix,columns="seconds",values="d2")
    t["W"] = t[2]-t[5]
    t["extra_rms"] = j.groupby(ix).extra_rms.mean()
    t = t.reset_index()
    v = t.pivot(index=ix[:-2]+["order"],columns="history",values="W").dropna()
    diff = (v.continued-v.measured)[v.index.get_level_values("order")==5].abs()
    assert diff.max()<1e-5
    t.to_csv("criticality.csv",index=False)
    print("AR5 continuation check",diff.max())
    return t


def signflip(x):
    signs = np.array(list(product([-1,1],repeat=len(x))))
    return np.mean(abs(signs@np.asarray(x))>=abs(x.sum())-1e-12)


def orders(d):
    full = d[(d.kind=="observed") & (d.history=="measured")]
    a = full.pivot(index=["area","signal"]+KEY,columns="order",values="W")
    extra = d[(d.kind=="observed") & (d.history=="continued") & (d.order==10)]
    a["projected"] = extra.set_index(["area","signal"]+KEY).W
    a["gap"] = a[10]-a[5]
    a["embedding"] = a.projected-a[5]
    a["additional"] = a[10]-a.projected
    a["absolute"] = abs(a.gap)
    a["late_rms"] = full[full.order==5].set_index(["area","signal"]+KEY).extra_rms
    a.to_csv("order_dates.csv")
    a["embed_abs"] = abs(a.embedding)
    a["extra_abs"] = abs(a.additional)
    m = a.groupby(["area","signal","animal"]).mean()
    out = []
    for (area,signal),g in m.groupby(level=[0,1]):
        u = g.droplevel(["area","signal"])
        gain = m.xs((area,"raw"),level=["area","signal"]).absolute-u.absolute
        out.append(dict(area=area,signal=signal,W5=u[5].mean(),W10=u[10].mean(),
                        signed_gap=u.gap.mean(),absolute_gap=u.absolute.mean(),late_rms=u.late_rms.mean(),
                        embedding=u.embedding.mean(),additional=u.additional.mean(),
                        embed_abs=u.embed_abs.mean(),extra_abs=u.extra_abs.mean(),narrower=(gain>0).sum(),
                        p=signflip(gain)))
    pd.DataFrame(out).to_csv("order_summary.csv",index=False)


def forecast_pair(w, target, info):
    first = w.groupby("animal").head(1)
    held = target.drop(first.index)
    y = held.groupby("animal").mean()
    assert len(first)==7 and len(held)==12 and len(y)==7 and first.notna().all().all()
    assert list(first.index.get_level_values(0))==list(y.index)
    i = y.index.get_indexer(held.index.get_level_values(0))
    entries, loss = [],{}
    for name in ("observed","equal"):
        x = first[name].to_numpy()[None,:]
        base,dx,beta = forecast(x,y.to_numpy())
        pred = base+beta[0]*dx[0]
        for method,value in [(name,pred),("mean",base)]:
            if method in loss:
                continue
            err = abs(held-value[i])
            loss[method] = err.groupby("animal").mean()
            entries.append(held.rename("actual").reset_index().assign(**info,method=method,
                           first_date=first.index.get_level_values(1).to_numpy()[i],prediction=value[i],mae=err.values,
                           beta=beta[0,i] if method!="mean" else 0))
    result = pd.DataFrame(loss)
    out = dict(info,**result.mean().to_dict())
    for k in ("equal","observed"):
        out[k+"_wins"] = (result[k]<result["mean"]-1e-12).sum()
    gain = result.observed-result.equal
    out.update(gain=gain.mean(),wins=(gain>1e-12).sum(),p=signflip(gain),
               omit_min=(gain.sum()-gain.max())/6,omit_max=(gain.sum()-gain.min())/6)
    return pd.concat(entries),out

def run():
    data = readfits()
    d = data.groupby(["area","signal","history","order","kind"]+KEY)[["W","extra_rms"]].mean().reset_index()
    orders(d)
    dims = ["area","signal","order"]
    empirical = data.query("kind=='observed' and history=='measured'")
    animal = empirical.groupby(dims+KEY)[[2,5,"W"]].mean().groupby(dims+["animal"]).mean()
    animal.groupby(dims).mean().to_csv("averages.csv")
    power = pd.read_csv("removal.csv")
    cols = ["locked","band","variance","low"]
    means = power.groupby(dims[:2]+KEY)[cols].mean().groupby(dims[:2]+["animal"]).mean()
    means.groupby(dims[:2]).mean().to_csv("power.csv")
    ix = ["area","signal","history","order"]
    w = d.pivot(index=ix+KEY,columns="kind",values="W").sort_index()
    baseline = pd.read_csv("errors.csv").query("rule=='first'").set_index(["area","order","method"])
    st, records, scores = [],[],[]
    for key,g in w.groupby(level=ix):
        info = dict(zip(ix,key))
        area,signal,hist,order = key
        h = g.droplevel(ix)
        if hist=="continued" and order==5:
            continue
        raw = w.xs((area,"raw","measured",order),level=ix).observed
        est = reliability(h.observed.rename("y").reset_index(),info)
        sw = h.observed.groupby("animal").var()
        sv = raw.groupby("animal").var()
        est.update(less_variable=(sw<sv).sum(),p=signflip(sv-sw))
        st.append(est)
        for task,target in (("same",h.observed),("original",raw)):
            pred,stat = forecast_pair(h,target,dict(info,target=task))
            records.append(pred)
            scores.append(stat)
            if signal=="raw" and hist=="measured":
                for k,old in [("observed","raw"),("equal","balanced"),("mean","mean")]:
                    assert abs(stat[k]-baseline.loc[(area,order,old),"mae"])<1e-10
    pd.DataFrame(st).to_csv("repeatability.csv",index=False)
    pd.concat(records,ignore_index=True).to_csv("forecasts.csv",index=False)
    q = pd.DataFrame(scores)
    q.to_csv("mae.csv",index=False)
    print(q.query("target=='same' and area=='CA3'")[["signal","history","order","gain"]].round(5))


if __name__=="__main__":
    run()
