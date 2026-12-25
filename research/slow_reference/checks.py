"""Offline integrity, matched sampling and mouse averaging checks (no raw data)."""
import json
from hashlib import sha256
from pathlib import Path
import pandas as pd
import numpy as np
from score import KEYS, METRICS

A = Path(__file__).resolve().parent
R = A/"results"
for path, h in json.loads((R/"inputs.json").read_bytes()).items():
    assert sha256((A.parents[1]/path).read_bytes()).hexdigest()==h
source = json.loads((A.parent/"slow_gain/results/reserved.json").read_bytes())
external = json.loads((A.parent/"shared_rate/results/pairs.json").read_bytes())
old = {x["asset"]:x for x in source+[x for x in external if x["area"]=="explore"]}
rows = json.loads((R/"reference.json").read_bytes())
assert len(old)==len(rows)==42
for r in rows:
    u = old[r["asset"]]
    assert (u["sha256"],u["animal"],len(u["starts"]))==(r["sha256"],r["animal"],r["blocks"])
ok = [r for r in rows if r["status"]=="ok"]
assert len(ok)==41 and sum(x["blocks"] for x in ok if x["day"]!="unstaged")==8234
s,m,t = [pd.read_csv(R/(name+".csv")) for name in ("sessions","animals","summary")]
assert set(s.asset)=={x["asset"] for x in ok}
assert (s.groupby(["asset","subset","reference"]).size()==2).all()
assert (s.groupby(["asset","subset"]).per_group.nunique()==1).all()
assert (s.units>=2*s.per_group).all() and s.per_group.min()>=2
assert np.allclose(s.net,s.r-s.null) and np.allclose(s.gap_net,s.gap-s.gap_null)
for r in ok:
    if r["day"]=="unstaged":
        continue
    for a in ("DG","CA3"):
        v = s[(s.asset==r["asset"])&(s.area==a)]
        assert (v[v.subset=="off_shank"].units==np.sum(np.array(r[a])!=r["shank"])).all()
        if (v.subset=="separate").any():
            assert len(set(r[a]))>=2
assert set(m[m.day=="combined"].animal).isdisjoint(m[m.day=="unstaged"].animal)
def compare(expected,got,keys):
    pd.testing.assert_frame_equal(expected.groupby(keys)[METRICS].mean().sort_index(),
                                  got.set_index(keys)[METRICS].sort_index(),check_exact=False,atol=1e-11)
compare(pd.concat([s,s[s.day!="unstaged"].assign(day="combined")]),m,KEYS+["animal"])
compare(m,t,KEYS)
for k,group in m.groupby(KEYS):
    u = t.set_index(KEYS).loc[k]
    assert len(group)==u.n and u.net_pos==(group.net>0).sum()
    if len(group)>1:
        loo = [group.drop(i).net.mean() for i in group.index]
        assert np.allclose([min(loo),max(loo)],[u.net_min,u.net_max])
print("Verified input digests, eligible blocks, population matching, mouse means and omissions.")
