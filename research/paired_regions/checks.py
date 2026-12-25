"""Integrity and pairing checks for the published, non-raw results."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent/"results"
for name in ("inputs","score_inputs","repeat_score_inputs"):
    for path, expected in json.loads((R/f"{name}.json").read_bytes()).items():
        assert sha256((R.parents[2]/path).read_bytes()).hexdigest() == expected, path
rc = json.loads((R/"pair_receipt.json").read_bytes())
assert rc["input_sha256"] == sha256((R/"pair.json").read_bytes()).hexdigest()
sources = json.loads((R/"sources.json").read_bytes())
screen = json.loads((R/"screen.json").read_bytes())
assert len(screen)==266 and sum(x["reason"]=="eligible" for x in screen)==82
assert len(set(s["subject"] for s in sources)) == len(sources) == 17
for s in sources:
    ids = list(s["ids"].values())
    assert not set(ids[0]).intersection(ids[1]) and min(map(len,ids))==s["m"]>=5
    assert set(s["times"]) == {"NREM","REM","WAKE"}
    assert set(map(len,s["times"].values())) == {s["blocks_used"]}
    assert np.diff(np.sort(np.concatenate(list(s["times"].values())))).min()>=20-1.e-7
    if s["ds"] in {"000003","000213","000218"}:
        candidates = [x for x in screen if x["subject"]==s["subject"] and x["reason"]=="eligible"]
        top = min(candidates,key=lambda x:(-x["m"],-x["n"],x["ds"],x["path"]))
        assert top["sha256"] == s["sha256"] and top["asset_id"]==s["asset_id"]
fits = pd.read_csv(R/"pair_fits.csv")
assert not fits.duplicated(["id","order"]).any()
assert len(fits) == rc["fits"] == 1156 and rc["valid"]==fits.valid.sum()
assert set(fits.order)=={5,10}
scores = pd.read_csv(R/"scores.csv")
errors = pd.read_csv(R/"errors.csv")
for t in scores.itertuples():
    e = errors[(errors.task==t.task)&(errors.model==t.model)&(errors.pair==t.pair)]
    assert t.n == len(e) == e.subject.nunique()
    assert np.allclose(e[["curve","d5","d10"]].mean(),[t.curve,t.d5,t.d10])
print("17 subjects, 266 files, two AR orders and",len(scores),"error summaries checked.")

from collections import Counter
import re

other = json.loads((R/"repeat_sources.json").read_bytes())
second = json.loads((R/"repeat_receipt.json").read_bytes())
assert sha256((R/"repeat.json").read_bytes()).hexdigest()==second["input_sha256"]
assert second["valid"]==87 and second["fits"]==88
assert Counter(r["ds"] for r in other)=={"000003":7,"000213":4}
first = {r["subject"]:r for r in sources if r["ds"] in {"000003","000213"}}
assert set(first)=={r["subject"] for r in other}
for r in other:
    f = first[r["subject"]]
    pattern = r"(\d{6})_" if r["ds"]=="000003" else r"(20\d{6})-"
    assert f["ds"]==r["ds"] and f["sha256"]!=r["sha256"]
    assert re.search(pattern,r["path"])[1]!=re.search(pattern,f["path"])[1]
cross = pd.read_csv(R/"repeat_errors.csv")
assert len(cross)==33 and set(cross.subject)==set(first)
assert not cross.duplicated(["subject","model"]).any()
assert list(cross[cross.d5.isna()].subject)==["YutaMouse57"]*3
assert cross[["curve","d10"]].notna().all().all()
print("11 paired dates, 87/88 valid fits, 33 predictions with complete-case scoring per order.")
