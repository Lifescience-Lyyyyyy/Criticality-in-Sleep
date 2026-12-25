"""Post hoc check of retained block means, computed from exactly the same Colab blocks."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz
from fetch import AREAS, STATES, covariances
from spectral import spectra, components, cov, white


if __name__=="__main__":
    sessions = json.load(open("sessions.json"))
    refs = {x["id"]:x for x in json.load(open("dg.json"))}
    out = []
    for r in sessions:
        animal, day, m = r["animal"], r["day"], r["m"]
        with np.load(day+"_"+animal+".npz") as z:
            for a in AREAS:
                for s in STATES:
                    x = z[a+"_"+s].reshape(r["blocks"],500,8,-1).sum(2).astype(float)
                    centered = x-x.mean(1,keepdims=True)
                    p, u, _ = spectra(x,m)
                    q, v, _ = spectra(centered,m)
                    t, low, _ = components(u)
                    t0, low0, _ = components(v)
                    curves = {"111":(p.mean(0),q.mean(0)), "110":(u,v),
                              "000":(white(u,t+low),white(v,t0+low0))}
                    name = "_".join((day,animal,a,s))
                    n = r["blocks"]*500
                    w = 1-1/n
                    direct,_ = covariances(centered,m)
                    for mask in ("111","110","000","linear"):
                        base,new = curves["111" if mask=="linear" else mask]
                        b = base[0]/cov(base)[0]
                        c = direct if mask=="linear" else cov(new)
                        g = c[1:11]/c[0]*w
                        if mask!="linear":
                            old = np.array(refs[name+"_"+mask]["gamma"])/w
                            assert np.allclose((old-b)/(1-b),g/w,atol=1.e-11,rtol=0)
                        assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
                        out.append(dict(id=name+"_"+mask,animal=animal,day=day,area=a,state=s,mask=mask,
                                        block_fraction=b,bins=n,gamma=g.tolist(),width_ms=40,order=5,
                                        alternate_order=10,residual_5=None,residual_10=None))
    assert len(set(r["id"] for r in out))==len(out)==224
    print("168 centered spectral checks and 56 direct noncircular curves passed")
    Path("dc.json").write_text(json.dumps(out,allow_nan=False)+"\n")
