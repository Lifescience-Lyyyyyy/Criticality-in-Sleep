"""Verify audited inputs, sampling masks and held-out endpoints without raw data."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

A=Path(__file__).resolve().parent
R=A/"results"


def read(file):
    return pd.read_csv(R/(file+".csv"))


if __name__=="__main__":
    for f,h in json.loads((R/"inputs.json").read_text()).items():
        assert sha256((A.parents[1]/f).read_bytes()).hexdigest()==h,f
    r=json.loads((R/"space_receipt.json").read_text())
    assert sha256((R/"space.json").read_bytes()).hexdigest()==r["input_sha256"]
    assert r["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in r["matlab"]
    u=read("units")
    assert u.asset.nunique()==39 and not (u.strict&~u.clean).any()
    edges=read("candidates")
    for col,flag in [("clean","suspect"),("strict","stringent")]:
        keep=set(map(tuple,u[u[col]][["asset","unit"]].to_numpy()))
        assert all((q.asset,q.lower) not in keep for q in edges[edges[flag]].itertuples())
    f=read("space_fits")
    assert len(f)==r["valid"]==r["fits"] and f.valid.all() and np.isfinite(f.d2).all()
    assert not f.duplicated(["id","order"]).any()
    s=read("schedule")
    assert set(s.id)==set(f.id[~f.id.str.startswith("audit_")])
    prof=read("profile")
    assert len(prof)==42 and prof.groupby("test").selected.sum().eq(1).all()
    assert np.allclose(prof[prof.selected].set_index("test").sse.sort_index(),prof.groupby("test").sse.min(),atol=1e-14)
    b=read("animals")
    mae=read("mae")
    for row in mae.itertuples():
        group=b[(b.date==row.date)&(b.order==row.order)&(b.term==row.term)&(b.part==row.part)]
        assert len(group)==row.n and np.isclose((group[row.model]-group.clean).abs().mean(),row.mae,atol=1e-10)
    idx=b.query("date=='paired' and part=='W' and order==5").set_index(["term","animal"])
    assert len(idx.loc["G"])==len(idx.loc["I"])==7
    for k in ["clean","step","flat","space"]:
        assert np.allclose(idx.loc["G",k],idx.loc["DG_NREM",k]-idx.loc["CA3_NREM",k])
        assert np.allclose(idx.loc["I",k],idx.loc["CA3_REM",k]-idx.loc["CA3_NREM",k])
    print("Verified",len(u),"unit records,",len(f),"fits and",len(mae),"model comparisons")
