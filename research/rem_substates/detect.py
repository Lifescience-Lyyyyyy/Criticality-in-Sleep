"""LFP-only proxy. Exclude the outer second of each stored block."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 1250
CENTRE = (np.arange(500)+.5)*.04
CORE = (CENTRE>=1)&(CENTRE<19)


def features(field):
    x = sosfiltfilt(butter(4, [5,12], btype="bandpass", fs=FS, output="sos"), field, padlen=FS)
    z = hilbert(x, axis=1)
    amp = abs(z)
    cycles = []
    for v in z:
        # Positive progression through the Hilbert phase wrap at the trough.
        t = np.flatnonzero(np.diff(np.angle(v)) < -np.pi)+1
        smooth = np.convolve(np.diff(t)/FS, np.ones(11)/11, mode="valid")
        lo, hi = t[5:-6], t[6:-5]
        keep = (lo>=FS)&(hi<=19*FS)
        cycles.append((lo[keep],hi[keep],smooth[keep]))
    return cycles, amp


def thresholds(cycles):
    return np.percentile(np.concatenate([c for a,b,c in cycles]), [15,10])


def classify(cycles, amp, cut):
    mask = np.zeros((len(cycles),500),bool)
    buffer = np.zeros_like(mask)
    events = []
    reference = amp[:,FS:-FS].mean()
    for j,(lo,hi,sm) in enumerate(cycles):
        flag = sm<cut[0]
        edges = np.flatnonzero(np.diff(np.r_[False,flag,False]))
        for i,k in edges.reshape(-1,2):
            a,b = lo[i], hi[k-1]
            if b-a < .9*FS or sm[i:k].min() >= cut[1] or amp[j,a:b].mean() <= reference:
                continue
            events.append((b-a)/FS)
            mask[j] |= (CENTRE>=a/FS)&(CENTRE<b/FS)
            buffer[j] |= (CENTRE>=a/FS-1)&(CENTRE<b/FS+1)
    return mask, CORE&~buffer, events


def test():
    t = np.arange(20*FS)/FS
    active = (t>7)&(t<11)
    field = (1+active.astype(float))*np.cos(2*np.pi*np.cumsum(7+3*active)/FS)
    cycles,amp = features(np.stack([field,np.cos(2*np.pi*7*t)]))
    mask,tonic,d = classify(cycles,amp,[1/8,1/9])
    assert len(d)==1 and mask[0,250] and not mask[1].any() and not (mask&tonic).any()


if __name__ == "__main__":
    test()
    w = pd.read_csv("windows.csv").query("state=='REM'").drop_duplicates("asset")
    rows = []
    for animal, g in w.sort_values(["date","session"]).groupby("animal"):
        first = None
        for r in g.itertuples():
            with np.load(r.asset+".npz") as f:
                c,a = features(f["field"])
            local = thresholds(c)
            if first is None:
                first = local
            out = {}
            for name,cut in (("first",first),("local",local)):
                p,t,d = classify(c,a,cut)
                out[name+"P"],out[name+"T"] = p,t
                n = len(p)
                rows.append(dict(animal=animal,asset=r.asset,date=r.date,rule=name,blocks=n,
                                 candidate_ms=cut[0]*1000,peak_ms=cut[1]*1000,events=len(d),
                                 positive=int(p.any(1).sum()),negative=int((~p.any(1)).sum()),
                                 fraction=p.sum()/(450*n),phasic_s=p.sum()*.04,tonic_s=t.sum()*.04,
                                 median_s=np.median(d) if d else np.nan))
            np.savez(r.asset+"_class.npz",**out)
    q = pd.DataFrame(rows)
    assert len(q)==40 and q.animal.nunique()==7
    q.to_csv("occupancy.csv",index=False)
    print(q.groupby("rule")[["events","positive","negative","fraction"]].agg(["sum","min","max"]).T)
