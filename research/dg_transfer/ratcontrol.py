"""Complementary field-event analysis on G-Node 10.12751/g-node.xzmv31 (CC BY 4.0)."""
import hashlib,io,zipfile,json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scorelag import flips

URL="https://doi.gin.g-node.org/10.12751/g-node.xzmv31/10.12751_g-node.xzmv31.zip"
PIN="2379c49ca5c8bf88a419ff6e6c726cb91f6534fd7360a51fb8aaf19de210a534"
with urlopen(URL,timeout=60) as response:
    raw=response.read(4000000)
assert hashlib.sha256(raw).hexdigest()==PIN
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    tables={name:pd.read_parquet(io.BytesIO(z.read(name))) for name in z.namelist() if name.endswith('.pqt')}
    fields={k:{"rows":len(t),"columns":list(t.columns)} for k,t in tables.items()}
    Path("rat_schema.json").write_text(json.dumps(dict(url=URL,sha256=PIN,tables=fields),indent=1)+"\n")

key=["subject","experiment"]
rates=tables["dspk_state_rates.pqt"]
m=tables["condition_measures.pqt"]
print("sessions",len(rates[key].drop_duplicates()),rates.subject.nunique(),rates.state.value_counts().to_dict())
print(m.condition.value_counts().to_dict())
print(tables['firing_rates.pqt'].region.value_counts().to_dict())
assert not rates.duplicated(key+["state"]).any()
r=rates.pivot(index=key,columns="state",values="DSPK.Rate")
states=[]
for s in r:
    if s=="NREM":continue
    t=r[["NREM",s]].dropna()
    u=t.groupby("subject").mean()
    d=u.NREM-u[s]
    if not len(u):continue
    states.append(dict(state=s,animals=len(u),sessions=len(t),nrem=u.NREM.mean(),
                      other=u[s].mean(),contrast=d.mean(),positive=sum(d>0),p=flips(d)))
q=pd.DataFrame(states)
q.to_csv("rat_states.csv",index=False)
print(q.round(5).to_string(index=False))
measures=["Cortical.SWA","DSPK.Rate"]
x=m.set_index(["condition",*key])[measures]
assert x.index.is_unique
summary=[]
contrast=[]
for s in ["Early.REC.NREM","Early.BSL.NREM"]:
    b=(x.loc[s]-x.loc['Late.BSL.NREM']).dropna()
    t=b.groupby("subject").mean().rename(columns={"Cortical.SWA":"swa","DSPK.Rate":"events"})
    t["comparison"]=s
    contrast.append(t)
    def assoc(z):
        return spearmanr(z.swa,z.events).statistic
    drop=[assoc(t.drop(i)) for i in t.index]
    summary.append(dict(comparison=s,animals=len(t),sessions=len(b),
                    swa=t.swa.mean(),events=t.events.mean(),rho=assoc(t),low=min(drop),high=max(drop)))
pd.concat(contrast).to_csv("rat_paired.csv")
v=pd.DataFrame(summary)
v.to_csv("rat_swa.csv",index=False)
print(v.round(5).to_string(index=False))
