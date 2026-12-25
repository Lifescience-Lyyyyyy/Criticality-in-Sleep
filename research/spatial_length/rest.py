"""Recreate the held-out NREM blocks. Raw counts remain on Colab."""
from extract import read, source, sha256, AREAS, ProcessPoolExecutor
from contextlib import chdir
from tempfile import TemporaryDirectory
import h5py, remfile, numpy as np, pandas as pd
from matched import matched


def rest(r):
    key=r["asset"]
    if r["day"]=="other":
        with np.load(key+".npz") as z:
            x={a:z[a+"_NREM"] for a in AREAS}
    else:
        url,m=source("000003",{"asset_id":key})
        assert m["digest"]["dandi:sha2-256"]==r["sha256"]
        with remfile.File(url) as z,h5py.File(z,"r") as f:
            u=f["units"]
            reg=u["region"].asstr()[:]
            assert np.array_equal(u["id"][:],np.arange(len(reg)))
            edges=np.r_[0,u["spike_times_index"][:]].astype(int)
            spikes=u["spike_times"][:]
            for a in AREAS:
                assert list(u["id"][:][reg==a])==units.loc[(key,a),"unit"].tolist()
        t=np.array(r["starts"])[:,None]+np.arange(501)*.04-1e-10
        x={a:np.stack([np.diff(np.searchsorted(spikes[edges[i]:edges[i+1]],t),axis=1)
                       for i in np.flatnonzero(reg==a)],axis=2).astype("uint8") for a in AREAS}
    assert all(sha256(x[a].tobytes()).hexdigest()==r["arrays"][a] for a in AREAS)
    np.savez_compressed("rest_"+key+".npz",**x)
    return key


if __name__=="__main__":
    units=pd.read_csv("units.csv").set_index(["asset","area"]).sort_index()
    with ProcessPoolExecutor(4) as pool:
        assert len(set(pool.map(rest,read("reserved"))))==39
    log=[]
    for r in read("reference"):
        if r["status"]!="ok" or r["day"]=="unstaged":
            continue
        uid=r["asset"]
        with np.load("rest_"+uid+".npz") as z:
            for cut in ("raw","clean","strict"):
                obs=dict(r)
                filtered={}
                for a in AREAS:
                    g=units.loc[(uid,a),:]
                    assert np.array_equal(g.shank,r[a])
                    mask=np.ones(len(g),bool) if cut=="raw" else g[cut].to_numpy()
                    obs[a]=g.shank.to_numpy()[mask]
                    filtered[a]=z[a][:,:,mask]
                with TemporaryDirectory() as tmp,chdir(tmp):
                    np.savez(uid+".npz",**filtered)
                    log.extend(dict(row,cut=cut) for row in matched(obs))
    out=pd.DataFrame(log)
    keys=["asset","separate","window"]
    old=pd.read_csv("matched_sessions.csv").set_index(keys).sort_index()
    raw=out.query("cut=='raw'").set_index(keys).sort_index()
    assert old.index.equals(raw.index) and np.allclose(old.delta,raw.delta,atol=1e-10,rtol=0)
    out.to_csv("tetrads.csv",index=False)
    x=out.query("window=='same'").pivot(index=["asset","animal","cut"],columns="separate",values="delta")
    common=x.index.get_level_values(0).value_counts()
    x=x[x.index.get_level_values(0).isin(common[common==3].index)]
    print("Common dates",len(x)//3,x.groupby(["animal","cut"]).mean().groupby(level=1).mean().round(5))
