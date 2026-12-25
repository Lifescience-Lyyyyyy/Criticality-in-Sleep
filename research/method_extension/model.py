"""Mesoscopic count model. Run next to prepare.py and metrics.py on Colab CPU."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import poisson

from prepare import SOURCES, detrend, register, write


def flanks(x, minimum=2, maximum=np.inf):
    low = x <= x.mean()/4
    starts, ends = np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2).T
    pairs = [(x[i-2:i].sum(), x[j:j+2].sum()) for i, j in zip(starts, ends)
             if minimum <= j-i <= maximum and i >= 2 and j+2 <= len(x)
             and not (low[i-2] or low[j+1])]
    r = float(np.corrcoef(np.array(pairs).T)[0,1]) if len(pairs) >= 20 else None
    return dict(events=len(pairs), flank_r=r)


def sample(seed, follow_up=False):
    rng = np.random.default_rng(seed)
    n, a = 14000, np.exp(-.01/2)
    up = rng.geometric(1/21, n//4)
    down = rng.geometric(3/14, (n//4, 3)).sum(1)
    active = np.repeat(np.tile([True, False], len(up)), np.column_stack([up, down]).ravel())[:n]
    gate = np.where(active, (1-.4*.04)/.6, .04)
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    assert sum(starts >= 2000) > 100 and .25 < 1-active[2000:].mean() < .55
    noise, initial = rng.normal(size=n), rng.normal()
    z = lfilter([np.sqrt(1-a*a)], [1,-a], noise, zi=[a*initial])[0]
    # At each reopening replace the OU initial condition and reuse all future innovations.
    k = np.cumsum(active & ~np.r_[False, active[:-1]])-1
    reset = z + (rng.normal(size=len(starts))-z[starts])[k]*a**(np.arange(n)-starts[k])
    u = rng.random(3000)
    conditions = [
            ("wake", z, .43, 1, 9), ("weak", z, .10, 1, 9),
            ("gate", z, .43, gate, 9), ("dual", z, .10, gate, 9),
            ("reset", reset, .43, gate, 9), ("wake12", z, .43, 1, 12.5)]
    if follow_up:
        conditions = [conditions[0], ("continuous", z, .25, gate, 9)]
        reopening = np.zeros(n)
        reopening[starts[1:]] = .14
        for name, exposure in (("constant", reopening), ("duration", .01*(~active))):
            decay = a*np.exp(-exposure/.20)
            eta = np.sqrt(1-decay**2)*noise
            path = np.empty(n)
            previous = initial
            for i in range(n):
                previous = path[i] = decay[i]*previous + eta[i]
            conditions.append((name, path, .25, gate, 9))
    for name, x, gain, multiplier, mu in conditions:
        rate = mu * multiplier * np.exp(gain*x-gain**2/2)
        yield name, poisson.ppf(u, rate[2000:].reshape(-1,4).mean(1))


def main():
    rows, checks = [], []
    for seed in range(8710, 8730):
        for name, x in sample(seed):
            assert np.all((x >= 0) & (x == np.floor(x)))
            key = rows, "model", seed, name
            register(*key, "raw", x)
            if name in ("wake", "gate", "dual", "reset"):
                checks.append(dict(group=name, sample=str(seed), **flanks(x)))
                register(*key, "hp4", detrend(x, 4))
                for w in (80, 200):
                    register(*key, "raw", x.reshape(-1,w//40).sum(1), w)
    assert len(rows) == 20*18
    for name in ("wake", "weak", "gate", "dual", "reset", "wake12"):
        obs = [r for r in rows if r["state"]==name and r["width_ms"]==40 and r["variant"]=="raw"]
        mu = 12.5 if name=="wake12" else 9
        avg = np.mean([r["mean"] for r in obs])
        assert len(obs)==20 and abs(avg/mu-1) <= .25
        print(name, round(avg,3), "Fano", round(np.mean([r["variance"]/r["mean"] for r in obs]),3))
    for batch, expected in SOURCES.items():
        data = Path(batch+"_counts.json.gz").read_bytes()
        assert sha256(data).hexdigest() == expected
        for m in json.loads(gzip.decompress(data))["cases"]:
            if m["category"]=="v1_observed" and m["window"] in ("full","late") and m["state"]!="WAKE":
                checks.append(dict(group="V1_"+m["window"], sample=m["session"], **flanks(np.array(m["counts"][0]))))
    assert len(checks) == 106
    write(rows, "model.json")
    payload = (json.dumps(checks, indent=2, allow_nan=False)+"\n").encode()
    Path("flanks.json").write_bytes(payload)
    print("flanks.json", len(checks), sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
