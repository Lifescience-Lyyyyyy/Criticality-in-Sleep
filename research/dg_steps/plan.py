"""Choose animals, sessions and blocks from metadata only, with no access to spike times."""
import json
from pathlib import Path
import numpy as np
from survey import assets,V
V["001880"]="0.261007.1849"


def spaced(v,n):
    return np.array(v)[np.linspace(0,len(v)-1,min(n,len(v))).round().astype(int)].tolist()


def main():
    old = json.load(open("sessions.json"))
    known = {r["asset"]:r["day"] for r in old}
    original = {r["animal"] for r in old}
    inventory = json.load(open("inventory.json"))
    dg,ca = [],[]
    for subject in sorted({r["subject"] for r in inventory}):
        candidates = [r for r in inventory if r["subject"]==subject]
        def ready(r):
            return r["units"].get("DG",0)>=15 and len(r.get("refs",[]))==1 and len(r.get("runs",[]))>=2
        pool = sorted([r for r in candidates if ready(r)],key=lambda r:(-len(r["runs"]),-r["units"]["DG"],r["path"]))
        pick = [r for r in pool if r["asset_id"] in known] if subject in original else pool[:1]
        for r in pick:
            dg.append(dict(r,day=known.get(r["asset_id"],"new"),chosen=spaced(r["runs"],8)))
        for r in candidates:
            label = "ca3" if r["ds"]=="000213" else "CA3"
            if r["asset_id"] not in known and r["n"]>=6 and r["units"].get(label,0)>=10:
                ca.append(dict(r,label=label,group="rat" if label=="ca3" else "date"))
    assert len({r["asset_id"] for r in dg+ca})==len(dg)+len(ca)
    assert not any(r["subject"] in original for r in ca if r["group"]=="rat")
    for label,rows in [("DG",dg),("CA3",ca)]:
        print(label,len(rows),len({r["subject"] for r in rows}),flush=True)
        for r in rows:
            print(r["subject"],r.get("day",r.get("group")),r["n"],r["units"].get("DG",0),len(r.get("chosen",[])))
    for r in json.load(open("external.json")):
        if r["ds"]=="001695" and "SleepStates" in r["blocks"] and r.get("areas",{}).get("CA3",0)>=10:
            ca.append(dict(ds=r["ds"],asset_id=r["asset_id"],path=r["path"],version=r["version"],sha256=r["sha256"],
                           subject=r["subject"],group="mouse1695",label="CA3"))
    for r in sorted(assets("001880"),key=lambda x:x["path"]):
        ca.append(dict(ds="001880",asset_id=r["asset_id"],path=r["path"],version=V["001880"],group="mouse1880",label="CA3"))
    print("Total files",len(dg),len(ca))
    Path("plan.json").write_text(json.dumps(dict(DG=dg,CA3=ca),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
