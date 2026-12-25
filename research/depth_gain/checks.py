"""Fast checks on existing small tables only."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/"results"


def read(key):
    return json.loads((R/(key+".json")).read_text())


def table(key):
    return pd.read_csv(R/(key+".csv"))


def inputs():
    for f,h in read("inputs").items():
        assert sha256((R.parents[2]/f).read_bytes()).hexdigest()==h,f
    c=table("coverage")
    assert len(c)==78 and c.asset.nunique()==38 and c.animal.nunique()==7
    assert c.groupby(["sample","phase"]).used.sum().to_dict()=={
        ("reserve","NREM"):4451,("other","NREM"):3520,("paired","NREM"):466,("paired","REM"):378}
    p=table("coeff")
    assert len(p)==84 and all(u.test not in u.training and len(set(u.training.split("|")))==6 for u in p.itertuples())
    q=table("modulation")
    assert q.holm.notna().sum()==3
    d=table("design")
    assert len(d)==348 and len(read("depth"))==704
    assert (d[d.seconds==5][["fixed","vary","shift"]].nunique(axis=1)==1).all()
    assert not d.duplicated(["asset","state","area","seconds"]).any()
    print("Verified coverage, folds, tests and predictions")


if __name__=="__main__":
    inputs()
