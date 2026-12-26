"""Audit final summaries, independently refitting each validation fold from small tables."""
import json
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent/"results"
ROOT = R.parents[2]


def read(name):
    return pd.read_csv(R/(name+".csv"))


def data(name):
    return json.loads((R/(name+".json")).read_text())


def verify():
    for f,h in data("inputs").items():
        assert sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    sessions = data("sessions")
    staged = sessions[:60]
    assert len(sessions)==63 and {r["state"] for r in sessions[60:]}=={"unstaged"}
    assert sum(r["blocks"] for r in staged)==1470
    assert all(np.diff(np.sort(q["starts"])).min()>=20-1e-7 for q in staged)
    t = read("states")
    old = pd.read_csv(ROOT/"research/rem_gap/results/shanks.csv").set_index(["asset","area"])
    replay = t[(t.state=="REM")&~t.asset.str.startswith("a7cc12a4")].set_index(["asset","area"])
    assert len(t)==114 and len(replay)==36
    assert np.allclose(replay.both,old.loc[replay.index].both,rtol=0,atol=1e-10)
    v = t[t.area=="DG"].groupby(["animal","date","state"]).both.mean().groupby(
        ["animal","state"]).mean().unstack()
    assert v.shape==(7,3)
    for r in read("effects").dropna(subset=["holm"]).itertuples():
        assert np.isclose((v[r.a]-v[r.b]).mean(),r.diff)
    ext = read("external_sessions")
    assert len(ext)==18 and ext.asset.nunique()==3 and ext.animal.nunique()==2
    rc = data("states_receipt")
    assert rc["input_sha256"]==sha256((R/"states.json").read_bytes()).hexdigest()
    assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
    fits = read("states_fits")
    assert rc["fits"]==rc["valid"]==len(fits)==496 and fits.valid.all()
    old = pd.read_csv(ROOT/"research/rem_history/results/memory_fits.csv").set_index(["id","order"]).d2
    errors = [abs(z.d2-old.loc[z.id[7:],z.order]) for z in fits.itertuples() if z.id.startswith("verify_")]
    assert len(errors)==16 and max(errors)<1e-5
    plan = read("targets")
    raw = plan.merge(fits[["id","order","d2"]].rename(columns={"order":"p"}),on="id")
    assert len(raw)==480
    k = ["animal","date","state","p"]
    d = raw.groupby(k+["seconds"]).d2.mean().unstack()
    z = read("features")
    a = z[z.p!="high"].copy()
    a.p = a.p.astype(int)
    q = a.set_index(k).loc[d.index]
    assert len(q)==228 and np.allclose(d[5],q.distance) and np.allclose(d[2]-d[5],q.W)
    prior = pd.read_csv(ROOT/"research/rem_gap/results/predictions.csv").query("area=='DG' and model=='test'")
    idx = ["animal","date","p"]
    rem = q.reset_index().query("state=='REM' and not (animal=='YutaMouse54' and date=='2016-07-02')").set_index(idx)
    assert np.allclose(prior.set_index(idx).loc[rem.index,["5","2"]],rem[["distance","two"]],rtol=0,atol=1e-5)
    print("Source hashes, state estimates, controls, 496 fits, 16 anchors and 144 REM distances verified")
    return z[z.p=="high"]


def forecast(d):
    ix = ["animal","date","state"]
    y = ["distance","W"]
    f = read("forecasts").query("p=='high' and model=='plus'").set_index(ix)
    for mouse in d.animal.unique():
        v = d[d.animal!=mouse]
        t = d[d.animal==mouse]
        x = ["log_hz","log_units","fraction","r2","marker"]
        means = v.groupby(["animal","state"])[x+y].mean().groupby("state").mean()
        h = v[x+y]-means.loc[v.state].set_axis(v.index)
        w = 1/v.animal.map(v.animal.value_counts()).to_numpy()
        w = np.sqrt(w/w.sum())[:,None]
        scale = np.linalg.norm(h[x].values*w,axis=0)
        A = np.vstack([w*h[x].values/scale,np.eye(len(x))*np.sqrt(.1)])
        B = np.vstack([w*h[y].values,np.zeros((len(x),2))])
        beta = np.linalg.lstsq(A,B,rcond=None)[0]
        mu = means.loc[t.state]
        expected = mu[y].values+(t[x].values-mu[x].values)/scale@beta
        assert np.allclose(f.loc[t.set_index(ix).index,["pred_distance","pred_W"]],expected)
    assert len(f)==57
    print("All seven held-out predictions reproduced with independent least-squares implementation")


def sensitivity():
    counts = read("thinning")
    assert len(counts)==60 and counts.valid.between(1,32).all()
    assert (counts.after<=counts.before).all() and counts.groupby("asset").after.nunique().eq(1).all()
    v = read("independent")
    rr = read("repeatability").set_index("state")
    for state,t in v.groupby("state"):
        loss = (t.marker-t.independent).abs().groupby(t.animal).mean()
        assert len(loss)==7 and np.isclose(loss.mean(),rr.loc[state,"same"])
    q = read("influence")
    assert len(q)==98 and not (q.omit==q.animal).any()
    full = q[q.omit=="none"].set_index(["metric","animal"])
    paired = read("specific_mice").query("state=='change'").set_index(["metric","animal"])
    assert np.allclose(full[["base","error"]],paired.loc[full.index,["mean","only"]])
    assert np.allclose(q.gain,q.base-q.error)
    print("Matched spike counts, split-half errors and paired forecast summaries verified")


if __name__=="__main__":
    forecast(verify())
    sensitivity()
