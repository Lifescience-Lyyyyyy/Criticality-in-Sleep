"""Aggregate windows from hash-checked Colab blocks, including short disjoint repeats."""
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from unitslope import read, digest, times, T

SECONDS = (20, 5, 2)


def covariance(x, m):
    n, t, k = x.shape
    assert t == 500 and k >= m >= 2
    out = []
    for sec in SECONDS:
        w = sec * 25
        v = x.reshape(n, t//w, w, k)
        z = np.fft.rfft((v-v.mean(2, keepdims=True)).reshape(x.shape), axis=1)/t
        own = np.mean(abs(z)**2, axis=2)
        pair = (k*abs(z.mean(2))**2-own)/(k-1)
        out.append(np.fft.irfft(pair+(own-pair)/m, axis=1)[:, :11]*t)
    return np.stack(out, axis=1)


def test():
    x = np.random.default_rng(278).poisson(.05, size=(3, 500, 6))
    y = np.array([x[:, :, i].mean(2) for i in combinations(range(6), 5)])
    y -= y.mean(2, keepdims=True)
    exact = np.stack([(y*np.roll(y, i, axis=2)).mean((0, 2)) for i in range(11)], axis=1)
    assert np.allclose(covariance(x, 5)[:, 0], exact, atol=1e-14)


def run():
    assert read("verified") == read("old_verified")
    old = pd.read_csv("forecast.csv").set_index(["asset", "state", "area", "seconds"])
    curves = {q["id"]: q for q in read("space")}
    paths = {q["asset"]: q["path"] for q in read("reserved")}
    rows, inputs, cache, errors = [], [], {}, []
    for r in read("verified"):
        uid, state = r["asset"], r["state"]
        path = paths[uid]
        date = pd.to_datetime(re.search(r"(\d{6})_", path)[1], format="%y%m%d").date()
        t = np.array(times(r))
        ix = np.argsort(t)
        t = t[ix]
        n, m = len(t), r["m"]
        assert n == r["blocks"] and np.all(np.diff(t) >= 20-1e-7) and m >= 5
        rest = r["key"] == "rest"
        idx = np.arange(n)
        groups = {"full" if rest else "paired": idx}
        if rest:
            assert state == "NREM" and n >= 60
            groups.update(EA=idx[:30:2], EB=idx[1:30:2], LA=idx[-30::2], LB=idx[-29::2],
                          short=idx[:12:2], long=idx[:30])
            assert len(set(np.concatenate([groups[k] for k in ("EA", "EB", "LA", "LB")]))) == 60
        with np.load(uid+"_"+r["key"]+".npz") as z:
            for area in ("DG", "CA3"):
                raw = z[area]
                assert digest(raw) == r[area]
                x = raw[ix].astype(float)
                assert x.shape == (n, T, r[area+"_n"])
                hz = x.mean((1, 2))/.04
                base = covariance(x, m)
                fixed = covariance(x, 5) if area == "DG" and m != 5 else base
                for group, i in groups.items():
                    if area == "CA3" and group not in ("full", "paired", "EA"):
                        continue
                    modes = {"regular": (base, m)}
                    if area == "DG":
                        if group in ("full", "paired", "EA"):
                            modes["five"] = (fixed, 5)
                        if group in ("full", "EA", "EB", "LA", "LB"):
                            modes["equal"] = (base, m)
                    for mode, (arr, size) in modes.items():
                        v = arr[i]
                        power = v[:, 0, 0]
                        if mode == "equal":
                            v = v[power > 0]/power[power > 0, None, None]
                        bins = len(v)*T
                        for sec, c in zip(SECONDS, v.mean(0)):
                            g = c[1:]/c[0]*(1-1/bins)
                            assert c[0] > 0 and np.linalg.eigvalsh(toeplitz(np.r_[1., g])).min() > 0
                            key = (bins, g.tobytes())
                            if group in ("paired", "full") and r["sample"] != "reserve" and mode == "regular":
                                prior = old.loc[(uid, state, area, sec), "clean"]
                                assert curves[prior]["bins"] == bins
                                errors.append(abs(g-curves[prior]["gamma"]).max())
                                cache[key] = prior
                            if key not in cache:
                                name = "r"+str(len(inputs))
                                cache[key] = name
                                inputs.append(dict(id=name, bins=bins, width_ms=40, gamma=g.tolist(),
                                                   order=5, alternate_order=10, residual_5=None, residual_10=None))
                            rows.append(dict(asset=uid, session=Path(path).stem.split("_")[1],
                                             animal=r["animal"], date=date, state=state, area=area,
                                             group=group, mode=mode, m=size, blocks=len(v), silent=sum(power <= 0),
                                             span_s=t[i[-1]]-t[i[0]]+20, hz=hz[i].mean(), power=power.mean(),
                                             seconds=sec, id=cache[key]))
    df = pd.DataFrame(rows)
    assert len(errors) == len(old) == 348 and max(errors) < 1e-9
    assert df.animal.nunique() == 7 and len(df.drop_duplicates(["animal", "date"])) == 36
    inputs.extend(dict(q, id="audit_"+q["id"]) for q in read("triad")[:8])
    Path("repeat.json").write_text(json.dumps(inputs, separators=(",", ":"), allow_nan=False)+"\n")
    df.to_csv("windows.csv", index=False)
    print(len(df), len(inputs), len(errors), max(errors), df.silent.max())


if __name__ == "__main__":
    test()
    run()
