"""Read two fixed anterior cingulate LFP contacts and check alignment to author staging."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json,numpy as np,remfile,h5py
from scipy.signal import periodogram
import zlib,requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from screen import intervals
from survey import source

def power(x):
    f,p=periodogram(x.astype(float),fs=1250,window="hann")
    d=p[...,(f>=.5)&(f<=4)].sum(-1)
    s=p[...,(f>=.5)&(f<=30)].sum(-1)
    assert np.all((s>d)&(d>0))
    return np.stack([d/s,np.log(d)],axis=-1)

def read(url,ch,t,h,w,chunks):
    # Same verified byte ranges as dg_steps.extract.lfp_read. Keep the block axis for QC.
    parts={}
    with requests.Session() as session:
        session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.6,status_forcelist=[429,500,502,503,504])))
        for k,chunk in chunks.items():
            assert chunk.filter_mask==0
            a=chunk.byte_offset
            span=f"{a}-{a+chunk.size-1}"
            with session.get(url,headers={"Range":"bytes="+span},timeout=100,stream=True) as resp:
                assert resp.status_code==206 and resp.headers["Content-Range"].startswith("bytes "+span+"/")
                parts[k]=np.frombuffer(zlib.decompress(resp.content),dtype="<i2").reshape(h,w)[:,ch%w].copy()
    out=[]
    for p in t:
        k,i=divmod(p,h)
        v=parts[k][i:i+25000]
        if len(v)<25000:v=np.r_[v,parts[k+1][:25000-len(v)]]
        out.append(v)
    return np.stack(out)

def load(pair):
    r,ch=pair
    uid=r["asset"]
    dst=Path(f"{uid}_{ch}.json")
    if dst.is_file():
        return dict({'bad_n':[],'bad_w':[]},**json.loads(dst.read_text()))
    url,m=source("000213",{"asset_id":uid})
    assert m["digest"]["dandi:sha2-256"]==r["sha"]
    with remfile.File(url) as stream,h5py.File(stream,"r") as f:
        g=f["processing/ecephys/LFP/lfp"]
        e=f["general/extracellular_ephys/electrodes"]
        i=g["electrodes"][ch]
        assert e["location"].asstr()[i]=="anterior cingulate cortex" and e["region"].asstr()[i]=="acg"
        assert not e["ref_channel"][i] and (ch==118)==bool(e["lfp_channel"][i])
        d=g["data"]
        assert d.dtype=="<i2" and d.compression=="gzip" and not d.shuffle and not d.fletcher32
        assert g["starting_time"].attrs["rate"]==1250 and g["starting_time"][()]==0
        parts=intervals(f,"000213")
        assert sorted(parts["NREM"])==r["starts"]
        seq=r["starts"]+sorted(parts["WAKE"])
        t=np.rint(np.array(seq)*1250).astype(int)
        assert t.min()>=0 and t.max()+25000<=len(d) and np.diff(np.sort(t)).min()>=25000
        h,w=d.chunks
        ids=sorted({p//h for start in t for p in (start,start+24999)})
        chunks={k:d.id.get_chunk_info_by_coord((k*h,ch)) for k in ids}
    waves=read(url,ch,t,h,w,chunks)
    assert waves.shape==(len(t),25000)
    split=len(r["starts"])
    ok=(waves.min(1)>-32768)&(waves.max(1)<32767)&(waves.std(1)>0)
    bad_n=np.flatnonzero(~ok[:split]).tolist()
    bad_w=np.flatnonzero(~ok[split:]).tolist()
    n=int(ok[:split].sum())
    assert n>=30 and ok[split:].sum()>0
    y=waves[ok].reshape(-1,4,6250)
    full=power(y)
    early,late=power(y[:n,:,:2500]),power(y[:n,:,-2500:])
    info=dict(asset=uid,channel=ch,electrode=int(i),nrem=n,wake=int(ok[split:].sum()),bad_n=bad_n,bad_w=bad_w,
              nrem_rel=full[:n,:,0].mean(),wake_rel=full[n:,:,0].mean(),
              digest=sha256(waves.tobytes()).hexdigest())
    np.savez(f"{uid}_{ch}.npz",full=full[:n],early=early,late=late)
    dst.write_text(json.dumps(info))
    return info
if __name__=="__main__":
    pairs=[(r,c) for r in json.load(open("sites.json")) if len(r.get("starts",[]))>=30 for c in (118,102)]
    assert len(pairs)==8
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(load,pairs))
    for r in data:
        print(r["asset"][:6],r["channel"],r["nrem"],r["wake"],len(r["bad_n"]),len(r["bad_w"]),round(r["nrem_rel"]-r["wake_rel"],4))
    Path("contacts.json").write_text(json.dumps(data,indent=1))
