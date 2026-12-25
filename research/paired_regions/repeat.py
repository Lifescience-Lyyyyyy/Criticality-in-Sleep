"""Use a second recording date without refitting any predictor."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import toeplitz

from prepare import read, SLEEP


def date(r):
    name = r["path"].split("_ses-")[1].split("_")[0]
    pattern = r"(\d{6})$" if r["ds"]=="000003" else r"(20\d{6})(?:-|$)"
    return re.search(pattern,name).group(1)


if __name__ == "__main__":
    pool = json.load(open("screen.json"))
    other = []
    for first in json.load(open("sources.json")):
        if first["ds"] not in {"000003","000213"}:
            continue
        choices = [r for r in pool if r["ds"]==first["ds"] and r["subject"]==first["subject"]
                   and r["reason"]=="eligible" and date(r)!=date(first)]
        second = min(choices,key=lambda x:(-x["m"],-x["n"],x["path"]))
        assert second["sha256"] != first["sha256"]
        print(first["subject"],date(first),date(second))
        other.append(second)
    assert len(other)==11
    rows = []
    with ThreadPoolExecutor(4) as threads:
        for r, curves in threads.map(read,other):
            for (a,s), g in curves.items():
                if s not in SLEEP:
                    continue
                n = r["blocks_used"]*500
                gamma = g["matched"]*(1-1/n)
                assert np.linalg.eigvalsh(toeplitz(np.r_[1.,gamma])).min() > 0
                rows.append(dict(id="_".join((r["subject"],a,s,"matched")),subject=r["subject"],area=a,
                                 state=s,pair=r["pair"],model="matched",gamma=gamma.tolist(),bins=n,
                                 width_ms=40,order=5,alternate_order=10,residual_5=None,residual_10=None))
    for name, data in [("repeat.json",rows),("repeat_sources.json",other)]:
        f = Path(name)
        f.write_text(json.dumps(data, allow_nan=False)+"\n")
        print(name,len(data),sha256(f.read_bytes()).hexdigest())
