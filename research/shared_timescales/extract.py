"""Colab CPU. Separate within-unit, cross-unit and between-block contributions."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from events import dump
from extend import moments
from transfer import matrices


def separate(blocks):
    x = np.stack(blocks).astype(float)
    y = x.sum(2)
    var = y.var()
    between = y.mean(1).var()/var
    x -= x.mean(1, keepdims=True)
    # Circular products reproduce the preceding shift experiment without sample shifts.
    y = x.sum(2)
    own, cross = [], []
    for k in range(11):
        diag = np.mean((x*np.roll(x, k, axis=1)).sum(2))/var
        total = np.mean(y*np.roll(y, k, axis=1))/var
        own.append(diag)
        cross.append(total-diag)
    return np.array(own), np.array(cross), between


def checked(file, digest):
    raw = Path(file).read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def main():
    refs = checked("transfer.json","ad409848f724bc59ac22f604a0b1ebaeb2f4038ebe5c44d8a64ac26c6126f370")
    old = checked("off.json","8e86a37ec70c17493ed453139e9b26914f32ae3e51d844cd4317266921edfa13")
    lookup = {r["id"]:r for r in refs}
    original = {r["id"]:r for r in old}
    cases = {(r["region"],r["subject"],r["magnitude"]):r for r in refs if r["mode"]=="joint"}
    assert len(cases)==90
    out, errors = [], []
    for key, blocks in matrices():
        ref = cases.pop(key)
        uid = ref["original"]
        n = ref["bins"]
        row,_ = moments(uid,blocks)
        own,cross,b = separate(blocks)
        assert row["bins"]==n and own[0]>0 and cross[0]>0
        err = [abs(own[0]+cross[0]+b-1), abs(cross[0]-ref["share"]),
               max(abs(np.array(row["gamma"])-original[uid]["gamma"]))]
        for mode, curve in (("joint",own+cross+b),("separate",own+b)):
            g = curve[1:]/curve[0]*(1-1/n)
            err.append(max(abs(g-lookup[mode+"_"+uid]["gamma"])))
        assert max(err)<1e-10, (key,err)
        errors.append(err)
        out.append(dict(id=uid,region=key[0],subject=key[1],state=key[2],bins=n,
                        cells=blocks[0].shape[1],own=own.tolist(),cross=cross.tolist(),between=b))
    assert not cases
    print("Max reconstruction errors (sum, share, original, joint, separate)",np.max(errors,axis=0))
    dump("components.json",sorted(out,key=lambda r:r["id"]))


if __name__=="__main__":
    main()
