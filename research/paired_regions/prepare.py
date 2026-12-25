"""On Colab, one complete simultaneous recording per subject, split only at exact block edges."""
import gzip
import json
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import remfile
from scipy.linalg import toeplitz

from metrics import lag_cov
from screen import AREAS, STATES, intervals, source, V

AREAS.update({"000056": ("PoSub", "ADN"), "000061": ("CA1", "BLA")})
SLEEP = STATES[1:]


def controls():
    for r in json.load(open("000056.json")):
        if r["gate"] != "READY_3STATE":
            continue
        u = {a: [x["id"] for x in r["units"] if x["eligible"] and x["region"] == a]
             for a in AREAS["000056"]}
        t = {s.upper(): [float(v) for l, h in d["intervals"] for v in np.arange(l+1, h-21+1e-5, 20)]
             for s, d in r["contexts"]["REST"].items()}
        yield dict(ds="000056", subject=r["subject"], asset_id=r["asset_id"], path=r["path"],
                   version=r["version"], sha256=r["digest"]["dandi:sha2-256"], ids=u, times=t)

    groups = defaultdict(list)
    with gzip.open("phase8-unit-windows-receipt.json.gz") as f:
        for item in json.load(f)["verified"]:
            m = item["meta"]
            if m["dandiset"] == "000061" and m["context"] == "PRE":
                groups[m["asset_id"]].append(m)
    for key, rows in groups.items():
        u, t = {}, {}
        for m in rows:
            a, s = m["region"], m["state"].upper()
            ids = list(map(str, m["unit_ids"]))
            seconds = [l+j for l,h in m["intervals_s"] for j in (0,20,40) if h-l == 60]
            assert u.setdefault(a, ids) == ids and t.setdefault(s, seconds) == seconds
        assert len(rows) == 6 and set(u) == set(AREAS["000061"])
        yield dict(ds="000061", subject=m["subject"], asset_id=key, path=m["session"],
                   version=m["version"], sha256=m["digest"]["dandi_sha2_256"], ids=u, times=t)


def choose():
    rows = json.load(open("screen.json"))
    assert len({r["asset_id"] for r in rows}) == len(rows) and not any(r["reason"]=="error" for r in rows)
    for ds in AREAS:
        print(ds, Counter(r["reason"] for r in rows if r["ds"] == ds))
    pool = [r for r in rows if r["reason"] == "eligible"]
    for r in controls():
        m = min(map(len, r["ids"].values()))
        n = min(len(r["times"][s]) for s in STATES)
        if m >= 5 and n >= 6:
            pool.append(dict(r, n=n, m=m))
    selected = {}
    for r in sorted(pool, key=lambda r: (-r["m"],-r["n"],r["ds"],r["path"])):
        selected.setdefault(r["subject"], r)
    print("Selected", Counter(AREAS[r["ds"]] for r in selected.values()))
    return sorted(selected.values(), key=lambda r:r["subject"])


def read(r):
    ds, m = r["ds"], r["m"]
    url, meta = source(ds, r)
    assert r["version"] == V[ds] and r["sha256"] == meta["digest"]["dandi:sha2-256"]
    with remfile.File(url) as remote, h5py.File(remote, "r") as f:
        u = f["units"]
        ids = list(map(str,u["id"][:]))
        if "ids" not in r:
            labels = u["region"].asstr()[:]
            r["ids"] = {a: [i for i,l in zip(ids,labels) if l == a] for a in AREAS[ds]}
            r["times"] = intervals(f, ds)
        edges = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    assert len(ids) == len(set(ids)) == len(edges)-1 and len(raw) == edges[-1]
    trains = {i: raw[a:b] for i,a,b in zip(ids,edges,edges[1:])}
    a, b = AREAS[ds]
    assert min(len(r["ids"][k]) for k in (a,b)) == m and not set(r["ids"][a]) & set(r["ids"][b])
    n = min(30, r["n"]//2*2)
    starts = {s:np.array(sorted(r["times"][s]))[np.linspace(0, len(r["times"][s])-1, n).round().astype(int)]
              for s in STATES}
    assert np.diff(np.sort(np.concatenate(list(starts.values())))).min() >= 20-1e-7, r["path"]
    r["times"] = {s:v.tolist() for s,v in starts.items()}
    r["pair"] = a+"-"+b
    r["blocks_used"] = n
    curves = {}
    for area in (a,b):
        spikes = [trains[i] for i in r["ids"][area]]
        assert all(len(t)>=2 and np.isfinite(t).all() and (np.diff(t)>=0).all() for t in spikes), r["path"]
        for state, v in starts.items():
            bins = [np.searchsorted(t, v[:,None]+np.arange(501)[None,:]*.04-1e-10) for t in spikes]
            x = np.diff(np.stack(bins,axis=2),axis=1).astype(float)
            assert x.shape == (n,500,len(spikes)) and (x.sum((1,2))>0).all(), (r["path"],area,state,x.sum((1,2)))
            curves[area,state] = moments(x,m)
    print(r["subject"], r["pair"], n, m, flush=True)
    return r, curves

def covariances(x, m):
    # A distinct unit pair has inclusion probability m*(m-1)/(k*(k-1)).
    k = x.shape[2]
    total = lag_cov(x.sum(2), 10, local=False)
    auto = lag_cov(x, 10, local=False).sum(1)
    matched = (m/k)*auto + (m*(m-1)/(k*(k-1)))*(total-auto)
    return matched, total


def moments(x, m):
    c, full = covariances(x,m)
    half, _ = covariances(x[::2],m)
    assert min(c[0],full[0],half[0]) > 0
    return dict(matched=c[1:]/c[0], full=full[1:]/full[0], half=half[1:]/half[0])


def predictions(y, half):
    # Train-only means. Dimensions are region, state, lag.
    shared = y.mean(0,keepdims=True) + np.zeros_like(y)
    stable = shared + (y-shared).mean(1,keepdims=True)
    assert np.allclose(stable.mean(1), y.mean(1)) and np.allclose((y-stable).mean(0),0)
    rem = y[::-1,1] + y[:,0]-y[::-1,0]
    return dict(shared=shared, stable=stable, interaction=y, nrem_only=rem[:,None], split=half[:,1:])


def build(data):
    rows, grouped = [], defaultdict(list)
    def add(model, area, state, g, bins):
        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min() > 0, (model, subject, area, state)
        name = "_".join((subject,area,state,model))
        rows.append(dict(id=name, subject=subject, pair=pair, area=area, state=state, model=model,
                         gamma=g.tolist(), width_ms=40, order=5, alternate_order=10, bins=bins,
                         residual_5=None, residual_10=None))
    for r, curves in data:
        pair, subject = r["pair"], r["subject"]
        grouped[pair].append((subject, curves))
        n = r["blocks_used"]*500
        for (a,s), d in curves.items():
            for model in ("matched","full","half"):
                bins = n//2 if model == "half" else n
                add(model,a,s,d[model]*(1-1/bins),bins)
    for pair, group in grouped.items():
        if len(group) < 3:
            continue
        areas = pair.split("-")
        for subject,_ in group:
            train = [c for animal,c in group if animal!=subject]
            def template(k):
                return np.mean([[[c[a,s][k] for s in SLEEP] for a in areas] for c in train],axis=0)
            for model, pred in predictions(template("matched"), template("half")).items():
                for a, block in zip(areas,pred):
                    for state, g in zip(SLEEP[-len(block):],block):
                        add(model,a,state,g,0)
    assert len(set(r["id"] for r in rows)) == len(rows)
    return rows


def check():
    from itertools import combinations
    x = np.random.default_rng(24).poisson(.35,(3,500,6)).astype(float)
    brute = np.mean([lag_cov(x[:,:,p].sum(2),10,local=False) for p in combinations(range(6),4)],0)
    assert np.allclose(covariances(x,4)[0], brute)
    y = np.array([[[1.],[4.]],[[2.],[7.]]])
    p = predictions(y,y)
    assert np.allclose(p["stable"][:,:,0],[[.5,4.5],[2.5,6.5]])
    assert np.allclose(p["nrem_only"].ravel(),[6,5])


if __name__ == "__main__":
    check()
    selection = choose()
    Path("selection.json").write_text(json.dumps(selection))
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(read,selection))
    rows = build(data)
    for path, values in [("pair.json",rows),("sources.json",selection)]:
        f = Path(path)
        f.write_text(json.dumps(values, allow_nan=False)+"\n")
        print(path,len(values),sha256(f.read_bytes()).hexdigest())
