"""Colab preparation for controlled Gaussian AR distance experiments."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter
from scipy.stats import kurtosis, norm, rankdata

from metrics import integrated, lag_cov

SEEDS = range(6510, 6530)
SOURCES = {"v1": "308d01b6b748a55ef846fa982795a3fb8fb061ce636049423016e1eff37661fa",
           "v1check": "aa21f4d8d95e2f99bf83197b0e69ec7b7e1cc28070cd459b491372fb36a27b1b"}


def register(rows, group, sample, state, variant, x, width=40):
    x = np.asarray(x, float)
    dt = width / 1000
    cov = lag_cov([x], round(2/dt))
    rho = cov/cov[0]
    gamma = rho[1:11]*(1-1/len(x))  # pinned yw_ar uses sample SD but lag-zero correlation 1
    tau, capped = integrated(rho, dt)
    row = dict(id=f"{group}_{sample}_{state}_{variant}_{width}", group=group,
               sample=str(sample), state=state, variant=variant, width_ms=width, bins=len(x),
               order=5, alternate_order=2 if width == 200 else 10, gamma=gamma.tolist(),
               tau_ms=tau*1000, tau_capped=capped, excess=float(kurtosis(x)),
               mean=float(x.mean()), variance=float(cov[0]))
    for p in (row["order"], row["alternate_order"]):
        a = np.linalg.solve(toeplitz(np.r_[1., gamma[:p-1]]), gamma[:p])
        e = lfilter(np.r_[1., -a], [1.], x-x.mean())[p:]
        r = lag_cov([e], 20)
        row[f"residual_{p}"] = [float(kurtosis(e)), float(max(abs(r[1:]/r[0])))]
    rows.append(row)
    return row


def write(rows, output):
    assert len(rows) == len({r['id'] for r in rows})
    fields = sorted(set().union(*(r.keys() for r in rows)))
    uniform = [{k: r.get(k) for k in fields} for r in rows]
    data = (json.dumps(uniform, allow_nan=False, separators=(",", ":"))+"\n").encode()
    Path(output).write_bytes(data)
    print(output, len(rows), sha256(data).hexdigest())


def detrend(x, seconds):
    return x - uniform_filter1d(x, size=round(seconds/.04)+1, mode="reflect")


def empirical(rows):
    rng = np.random.default_rng(8831)
    for batch, expected in SOURCES.items():
        data = Path(batch+"_counts.json.gz").read_bytes()
        assert sha256(data).hexdigest() == expected
        doc = json.loads(gzip.decompress(data))
        assert all(doc["physiology_pass"].values())
        for m in doc["cases"]:
            if m["window"] not in ("full", "late"):
                continue
            if m["category"] == "v1_observed":
                group, sample = "V1_"+m["window"], m["session"]
                state = "wake" if m["state"] == "WAKE" else "sleep"
            elif m["n_units"] in (68, 23816):
                group, sample = "Bugnon"+str(m["n_units"]), m.get("sample_seed", 99)
                state = m["context"]
            else:
                continue
            x = np.array(m["counts"][0], float)
            assert len(x) == 3000
            key = (rows, group, sample, state)
            base = register(*key, "raw", x)
            for width in (80, 200):
                register(*key, "raw", x.reshape(-1, width//40).sum(1), width)
            for secs in (4, 20):
                register(*key, "hp"+str(secs), detrend(x, secs))
            register(*key, "rank", norm.ppf((rankdata(x)-.5)/len(x)))
            spectrum = np.fft.rfft(x)
            for rep in range(3):
                y = spectrum.copy()
                y[1:-1] *= np.exp(2j*np.pi*rng.random(len(y)-2))
                z = np.fft.irfft(y)
                np.testing.assert_allclose(abs(np.fft.rfft(z)), abs(spectrum), atol=1e-8)
                q = register(*key, "phase"+str(rep), z)
                q["gamma_error"] = float(np.max(np.abs(np.subtract(base["gamma"], q["gamma"]))))
    assert len(rows) == 60*9


def ar(noise, tau):
    phi = np.exp(-.04/tau)
    return lfilter([np.sqrt(1-phi**2)], [1, -phi], noise)[1000:]


def synthetic(rows):
    for tau in (.08, .24, .8):
        rows.append(dict(id=f"target_{tau}", group="target", sample="theory", state="na",
                         variant=f"tau{round(tau*1000)}", order=5, alternate_order=10,
                         width_ms=40, bins=0, gamma=np.exp(-np.arange(1,11)*.04/tau).tolist()))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        g = rng.normal(size=4000)
        noises = {"gauss": g, "skew": -np.log(norm.sf(g))-1,
                  "burst": g*np.where(rng.random(len(g)) < .05, 6., 1.)/np.sqrt(2.75)}
        key = (rows, "AR", seed, "na")
        for label, noise in noises.items():
            x = ar(noise, .24)
            register(*key, label, x)
            register(*key, label+"30", x[:750])
        for tau in (.08, .8):
            register(*key, f"tau{round(tau*1000)}", ar(g, tau))
        clean, slow = ar(g, .24), ar(rng.normal(size=4000), 4)
        register(*key, "slow05", clean+.5*slow)
        register(*key, "slow1", clean+slow)
        for sec in (4, 20):
            register(*key, f"clean_hp{sec}", detrend(clean, sec))
            register(*key, f"slow1_hp{sec}", detrend(clean+slow, sec))


if __name__ == "__main__":
    rows = []
    empirical(rows)
    synthetic(rows)
    write(rows, "method.json")
