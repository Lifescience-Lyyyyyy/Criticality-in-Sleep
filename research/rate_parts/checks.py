"""Lightweight checks on exported tables. No recordings or solver invocation needed."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

R=Path(__file__).parent.resolve()/"results"
for p,h in json.load(open(R/"inputs.json")).items():
    assert sha256((R.parents[2]/p).read_bytes()).hexdigest()==h
data=json.load(open(R/"components.json"))
rc=json.load(open(R/"components_receipt.json"))
assert len(data)==1288 and sha256((R/"components.json").read_bytes()).hexdigest()==rc["input_sha256"]
assert rc["toolkit"]=="f26c782dca3b1c9ab18cc92c6449591c44e0d507" and "R2024b" in rc["matlab"]
f=pd.read_csv(R/"components_fits.csv")
assert len(f)==rc["valid"]==rc["fits"]==2*len(data) and f.valid.all()
assert set(f.id)=={r["id"] for r in data} and not f.duplicated(["id","order"]).any()
m=pd.read_csv(R/"moments.csv")
assert len(m)==56 and m.error.max()<1e-9 and m.min_eig.min()>0
for row in m.itertuples():
    train=m[(m.state==row.state)&(m.day=="first")&(m.area==row.area)&(m.animal!=row.animal)]
    assert len(train)==6 and np.isclose(train["corr"].mean(),row.gain)
    assert np.isclose(2*row.gain*row.corr-row.gain**2,row.r2)
print("Verified matched inputs, held-out slopes, solver receipts and fit counts.")

def table(k):
    return pd.read_csv(R/(k+".csv"))

a=table("animals")
p=table("endpoints")
key=["day","animal","state","order"]
names=["shared","unit","local","time"]
assert len(a)==56 and len(p)==112
assert not a.duplicated(key).any()
v=p.set_index(key+["area"])
diff=v.xs("DG",level="area")-v.xs("CA3",level="area")
assert np.allclose(diff,a.set_index(key).loc[diff.index,diff.columns])
assert np.allclose(a.d2-a.d20,a.observed)
assert np.allclose(a[names].sum(axis=1),a.observed)
for term in names:
    assert np.allclose(a["two_"+term]-a["twenty_"+term],a[term])
    assert np.allclose(a["drop_"+term]+a["without_"+term],a.observed)
assert np.allclose(a.no_shared,a.without_shared)
prior=pd.read_csv(R.parents[1]/"nrem_waves/results/changes.csv").set_index(key)
assert np.allclose(prior.observed,a.set_index(key).loc[prior.index,"observed"])
group=["day","state","order"]
avg=a.groupby(group).mean(numeric_only=True)
assert np.allclose(table("summary").set_index(group).loc[avg.index,avg.columns],avg)
stats=table("stats")
t=stats.dropna(subset=["p"]).sort_values("p")
assert set(t.term)==set(names)
assert np.allclose(t.holm,np.minimum(1,np.maximum.accumulate(t.p.to_numpy()*[4,3,2,1])))
print("Verified 56 prior regional contrasts, endpoints, additivity and summaries.")


# Reconstruct all moment combinations and independently recompute group contributions.
from math import factorial
meta=pd.DataFrame(data)
for k,z in meta.groupby(["animal","day","area","state"]):
    h={x["mode"]:np.array(x["gamma"]) for _,x in z.iterrows()}
    base=h["m00"]
    delta=np.stack([h[f"m{1<<j:02}"]-base for j in range(4)])
    for code in range(16):
        assert np.allclose(h[f"m{code:02}"],base+np.array([(code>>j)&1 for j in range(4)])@delta)
    assert np.allclose(h["m14"]-h["m08"],h["shuffle20"]-h["short_only"])
    assert np.allclose(h["order_only"]-base,h["m14"]-h["shuffle20"])
q=f.merge(meta[["id","day","animal","state","area","mode"]],on="id")
b=q.pivot(index=key+["area"],columns="mode",values="d2")
c=b.xs("DG",level="area")-b.xs("CA3",level="area")
y=a.set_index(key).loc[c.index]
assert np.allclose(y.d20,c.m15) and np.allclose(y.d2,c.two)
s=[(c.two if i&8 else c.shuffle2)-c[f"m{i:02}"] for i in range(16)]
for j,name in enumerate(names):
    def weighted(i):
        n=bin(i).count('1')
        return factorial(n)*factorial(3-n)/24*(s[i+(1<<j)]-s[i])
    assert np.allclose(y[name],sum(weighted(i) for i in range(16) if not i&(1<<j)))
assert np.allclose(y.shuffled,c.shuffle2-c.intact_shuffle)
assert np.allclose(y.wrong,c.two-c.wrong)
synth=table("synthetic").set_index("case")
for k in names:
    assert synth.loc[k].idxmax()==k
print("Verified 896 covariance masks and independently reassembled all four contributions from fits.")

rc=json.load(open(R/"peercheck_receipt.json"))
assert rc["input_sha256"]==sha256((R/"peercheck.json").read_bytes()).hexdigest()
assert rc["valid"]==rc["fits"]==448 and table("peercheck_fits").valid.all()
for path,h in json.load(open(R/"recheck_inputs.json")).items():
    assert sha256((R.parents[2]/path).read_bytes()).hexdigest()==h
k=["day","order","animal"]
half=table("peer_animals").set_index(k)
end=table("peer_endpoints").set_index(k+["area"])
q=end.xs("DG",level="area")-end.xs("CA3",level="area")
for label in ("base","other","joint","matched","equal","local","wrong"):
    assert np.allclose(q.data2-q[label],half.loc[q.index,label])
assert len(half)==28 and np.allclose(half.peer_after_other,half.other-half.joint)
assert np.allclose(half.other_after_peer,half.local-half.joint)
assert np.allclose(half.peer_matched,half.matched-half.equal)
old=pd.read_csv(R.parents[1]/"nrem_waves/results/held_animals.csv").set_index(k)
assert np.allclose(half.base,old.loc[half.index,"data"])
assert np.allclose(half.groupby(level=[0,1]).mean(),table("peer_summary").set_index(["day","order"]).sort_index())
print("Verified disjoint-unit endpoint replay and both conditional directions.")
