"""Complete the five missing centered masks using the verified DC identity."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import toeplitz

if __name__=="__main__":
    prior = {r["id"]:r for r in json.load(open("dc.json"))}
    rows = []
    checked = 0
    for r in json.load(open("dg.json")):
        if r["mask"] in ("narrow","uncoupled"):
            continue
        # Spectral whitening preserves variance and DC. Only alignment changes their ratio.
        ref = "111" if r["mask"][2]=="1" else "110"
        b = prior[r["id"][:-3]+ref]["block_fraction"]
        g = (np.array(r["gamma"])-b*(1-1/r["bins"]))/(1-b)
        if r["id"] in prior:
            assert np.allclose(g,prior[r["id"]]["gamma"],rtol=0,atol=1.e-11)
            checked += 1
        else:
            assert np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            rows.append(dict(r,gamma=g.tolist(),block_fraction=b))
    assert checked==168 and len(rows)==280
    Path("four.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    print("168 replicated masks and 280 new positive definite inputs")
