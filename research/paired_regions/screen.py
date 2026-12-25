"""Eligibility only. No outcome or spike train used for ranking sessions."""
from survey import V, assets, source
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import h5py, remfile, numpy as np, json, time
from pathlib import Path

AREAS = {"000003": ("DG", "CA3"), "000213": ("hpc", "ls"), "000218": ("hpc", "ls")}
STATES = ("WAKE", "NREM", "REM")

def intervals(f, ds):
    b = f["processing/behavior/" + ("brain_states" if ds == "000003" else "sleep_states")]
    labels = np.char.upper(b["label"].asstr()[:].astype(str))
    lo, hi = b["start_time"][:], b["stop_time"][:]
    out = {k: [] for k in STATES}
    pulses = f.get("intervals/light_pulses")
    if pulses is not None:
        a, z = pulses["start_time"][:], pulses["stop_time"][:]
    for state, left, right in zip(labels, lo, hi):
        state = "WAKE" if state == "AWAKE" else state
        if state not in out:
            continue
        for start in np.arange(left+1, right-20+0.00001-1, 20):
            if pulses is None or not ((a < start+25) & (z > start-5)).any():
                out[state].append(float(start))
    return out

def check(item):
    ds, asset = item
    rec = dict(ds=ds, version=V[ds], path=asset["path"], subject=asset["path"].split("/")[0][4:], asset_id=asset["asset_id"])
    for attempt in range(2):
        try:
            url, meta = source(ds, asset)
            rec["sha256"] = meta["digest"]["dandi:sha2-256"]
            with remfile.File(url) as r, h5py.File(r, "r") as f:
                if "units/region" not in f:
                    return dict(rec, reason="no region")
                counts = Counter(f["units/region"].asstr()[:])
                rec["units"] = counts
                rec["m"] = min(counts[k] for k in AREAS[ds])
                if rec["m"] < 5:
                    return dict(rec, reason="units")
                if "processing/behavior/" + ("brain_states" if ds == "000003" else "sleep_states") not in f:
                    return dict(rec, reason="no scores")
                starts = intervals(f, ds)
                rec["blocks"] = {k:len(v) for k,v in starts.items()}
                rec["n"] = min(rec["blocks"].values())
                return dict(rec, reason="eligible" if rec["n"] >= 6 else "time")
        except Exception as e:
            if attempt:
                return dict(rec, reason="error", error=repr(e)[:200])
            time.sleep(2)

if __name__ == "__main__":
    items = [(ds,a) for ds in AREAS for a in sorted(assets(ds), key=lambda a:a["path"])]
    print(len(items), "files")
    rows = []
    with ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(check, items)):
            rows.append(row)
            if i%25==0 or i+1==len(items):
                Path("screen.json").write_text(json.dumps(rows))
                print(i+1, Counter(r["reason"] for r in rows), Counter((r["ds"], r["subject"]) for r in rows if r["reason"]=="eligible"))
    print([r["error"] for r in rows if r["reason"]=="error"][:3])
