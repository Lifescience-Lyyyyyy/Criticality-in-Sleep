"""One exploratory follow-up to separate duration-dependent and fixed memory loss."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from model import SOURCES, flanks, register, sample, write


def split(group, sample_id, x):
    return dict(group=group, sample=str(sample_id), all=flanks(x),
                short=flanks(x, 2, 3), long=flanks(x, 4))


if __name__ == "__main__":
    rows, checks = [], []
    for seed in range(8830, 8850):
        for name, x in sample(seed, follow_up=True):
            assert np.all((x >= 0) & (x == np.floor(x)))
            register(rows, "partial", seed, name, "raw", x)
            if name != "wake":
                checks.append(split(name, seed, x))
    assert len(rows) == 80
    for name in ("wake", "continuous", "constant", "duration"):
        obs = [r["mean"] for r in rows if r["state"]==name]
        assert len(obs)==20 and abs(np.mean(obs)/9-1) <= .25
        print(name, round(np.mean(obs),3))
    for batch, expected in SOURCES.items():
        data = Path(batch+"_counts.json.gz").read_bytes()
        assert sha256(data).hexdigest() == expected
        for m in json.loads(gzip.decompress(data))["cases"]:
            if m["category"]=="v1_observed" and m["window"] in ("full","late") and m["state"]!="WAKE":
                checks.append(split("V1_"+m["window"], m["session"], np.array(m["counts"][0])))
    assert len(checks) == 86
    write(rows, "partial.json")
    payload = (json.dumps(checks, indent=2, allow_nan=False)+"\n").encode()
    Path("split.json").write_bytes(payload)
    print("split.json", len(checks), sha256(payload).hexdigest())
