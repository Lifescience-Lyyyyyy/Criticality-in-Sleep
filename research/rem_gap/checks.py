"""Replay the date, prediction and estimator checks using only the small tables."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent/"results"
L = R.parents[1]/"rem_history/results"


def table(name,root=R):
    return pd.read_csv(root/(name+".csv"))


def data(name):
    return json.loads((R/(name+".json")).read_bytes())


def audit():
    for f,h in data("inputs").items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
    assert (R/"recovered.csv").read_bytes()==(L/"recovered.csv").read_bytes()
    chk = data("gap_receipt")
    fits = table("gap_fits")
    assert chk["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in chk["matlab"]
    assert chk["input_sha256"]==sha256((R/"gap.json").read_bytes()).hexdigest()
    inputs = {q["id"]:q for q in data("gap")}
    assert len(fits)==chk["valid"]==chk["fits"]==len(inputs)*2==1872 and fits.valid.all()
    old = table("memory_fits",L).set_index(["id","order"]).d2
    anchor = [abs(v.d2-old.loc[v.id[7:],v.order]) for v in fits.itertuples() if v.id.startswith("verify_")]
    assert len(anchor)==16 and max(anchor)<1e-5
    plan = table("mapping")
    blocks = table("recovered").set_index("asset").blocks
    for r in plan.itertuples():
        q = inputs[r.id]
        n = blocks[r.asset]
        assert r.blocks=={"early":(n+1)//2,"pooled":n}.get(r.model,n//2)
        assert q["bins"]==500*r.blocks and (q["order"],q["alternate_order"])==(r.order,r.alternate)
    raw = plan.merge(fits[["id","order","d2"]].rename(columns={"order":"p"}),on="id")
    k = ["model","p","area","animal","date"]
    a = raw.groupby(k+["seconds"]).d2.mean().unstack()
    b = table("predictions").set_index(k)
    prior = table("per_date",L).query("model in ('slow','test')").set_index(k)
    assert len(b)==1216 and len(a)==912
    assert np.allclose(a,b.loc[a.index,["2","5"]]) and np.allclose(prior,b.loc[prior.index,prior.columns])
    assert np.allclose(b.W,b["2"]-b["5"])
    print("Verified source checksums, 1,872 fits, 16 anchors and all dated outcomes")
    return b


def verify(b):
    high = b.reset_index().query("p>=10 and model=='test'").groupby(["animal","date","area"]).W.mean().unstack()
    d = high.CA3-high.DG
    q = table("stability")
    r = q.query("target=='gap' and p=='high' and split=='late'").iloc[0]
    g = d.groupby(level=0)
    within = g.var().mean()
    between = g.mean().var()-(g.var()/g.size()).mean()
    assert np.isclose(r.icc,between/(between+within))
    first = g.first()
    future = d[g.cumcount()>0]
    assert len(future)==12 and len(first)==7
    assert np.isclose(r["first"],abs(future-first.reindex(future.index,level=0)).groupby(level=0).mean().mean())
    s = table("errors").query("p=='high'").set_index(["mode","model"])
    t = b.reset_index().query("p>=10").set_index(["model","animal","date","p","area"]).sort_index()
    for mode in ["same","future"]:
        obs = t.loc["test"]
        if mode=="future":
            obs = obs[obs.index.droplevel(["p","area"]).isin(future.index)]
        for name in s.loc[mode].index:
            if name=="mean":
                m = obs.groupby(["animal","p","area"]).mean()
                u = (m.groupby(["p","area"]).transform("sum")-m)/6
                pred = u.loc[obs.index.droplevel("date")].set_axis(obs.index)
            else:
                pred = t.loc[name]
                if mode=="future":
                    u = pred.groupby(["animal","p","area"]).first()
                    pred = u.loc[obs.index.droplevel("date")].set_axis(obs.index)
            diff = pred-obs
            dist = abs(diff[["2","5"]]).groupby("animal").mean().mean().mean()
            e = diff.W.unstack()
            gap = abs(e.CA3-e.DG).groupby("animal").mean().mean()
            row = s.loc[mode,name]
            assert np.allclose([dist,gap],[row.distance,row.gap])
    assert len(table("shanks"))==38 and len(table("envelope"))==40
    assert len(table("weights"))==80 and len(table("paired"))==20
    s = table("shanks").pivot(index=["animal","date","asset"],columns="area",values="both").dropna()
    assert len(s)==18
    m = s.groupby(["animal","date"]).mean().groupby("animal").mean()
    row = table("matched").query("metric=='both'").iloc[0]
    assert np.allclose([m.CA3.mean(),m.DG.mean()],[row.CA3,row.DG])
    z = table("balanced").set_index(["animal","date","asset"])
    assert z.index.sort_values().equals(s.index.sort_values())
    assert z.valid.between(1,32).all() and np.isfinite(z).all().all()
    v = table("sequence").query("model=='test' and dates=='all'").iloc[0]
    assert np.isclose(v.gap,d.groupby("animal").mean().mean())
    print("Verified repeatability, chronological tests and 28 high-order model scores")


if __name__=="__main__":
    verify(audit())
