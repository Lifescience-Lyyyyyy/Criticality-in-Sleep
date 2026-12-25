"""Score direct peer subtraction on independent neural subpopulations."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd

if __name__=="__main__":
    rc=json.load(open('peercheck_receipt.json'))
    assert rc["input_sha256"]==sha256(Path("peercheck.json").read_bytes()).hexdigest()
    x=pd.read_csv("peercheck_fits.csv")
    assert len(x)==rc["valid"]==448 and x.valid.all()
    old=pd.read_csv("held_fits.csv").set_index(["id","order"])
    ref=x[x.id.str.endswith(("_base","_data2"))].set_index(["id","order"])
    assert len(ref)==112 and np.max(abs(ref.d2-old.loc[ref.index].d2))<1e-5
    k=["day","order","animal"]
    meta=pd.DataFrame(json.load(open("peercheck.json")))
    d=x.merge(meta[["id","day","animal","area","mode"]],on="id",validate="m:1")
    t=d.pivot(index=k+["area"],columns="mode",values="d2")
    u=t.xs("DG",level="area")-t.xs("CA3",level="area")
    v=u.drop(columns="data2").rsub(u.data2,axis=0)
    v["peer_after_other"]=v.other-v.joint
    v["other_after_peer"]=v.local-v.joint
    v["peer_matched"]=v.matched-v.equal
    v["wrong_drop"]=v.other-v.wrong
    v["alone_peer"]=v.base-v.local
    v["alone_other"]=v.base-v.other
    v["joint_drop"]=v.base-v.joint
    assert np.allclose(v.alone_peer+v.other_after_peer,v.joint_drop)
    g=v.groupby(level=k[:2]).mean()
    print(g.round(5).T.to_string())
    print((v>0).groupby(level=k[:2]).sum().T)
    print(v.xs(5,level="order")[["base","other","joint","peer_after_other","other_after_peer","peer_matched"]].round(4))
    a=pd.read_csv("peer_rates.csv")
    m=a.groupby(["day","area"])[["other","local","joint","matched","equal","peer_gain","other_gain"]].mean()*100
    m.to_csv("rate_means.csv",float_format="%.12g")
    t.to_csv("peer_endpoints.csv",float_format="%.12g")
    v.to_csv("peer_animals.csv",float_format="%.12g")
    g.to_csv("peer_summary.csv",float_format="%.12g")
