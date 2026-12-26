"""Verify cloud MATLAB fits and export paired method estimates."""
import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.linalg import toeplitz

HERE = Path(__file__).resolve().parent
R = HERE/"results"
sys.path.insert(0, str(HERE.parent/"criticality_dynamics_atlas"))
from summarize import PIN, fit_ok


def table(name, rows, folder=R):
    with (folder/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verified(batch, path, folder=R):
    receipt = folder/f"{batch}_receipt.json"
    rc = json.loads(receipt.read_text())
    assert sha256(path.read_bytes()).hexdigest() == rc["digest"].removeprefix("sha256:")
    with ZipFile(path) as z:
        data = json.loads(z.read("native-d2-fits.json"))
    raw = (folder/f"{batch}.json").read_bytes()
    assert data["input_sha256"] == sha256(raw).hexdigest()
    assert (str(rc["id"]), rc["commit"]) == (str(data["run_id"]), data["commit"])
    assert data["toolkit_commit"] == PIN and "R2024b" in data["matlab"]
    fits = {x["id"]: x for x in data["rows"]}
    inputs = json.loads(raw)
    assert len(fits) == len(inputs) == len(data["rows"])
    rows, errors = [], []
    for m in inputs:
        result = fits.pop(m["id"])
        for key, p in (("fit", m["order"]), ("alternate", m["alternate_order"])):
            f = result[key]
            valid = fit_ok(f, p)
            gamma = np.array(m["gamma"][:p])
            a = np.linalg.solve(toeplitz(np.r_[1., gamma[:-1]]), gamma)
            errors.append(float(max(abs(a-f["ar_coefficients"]))))
            assert abs(f["duration"] - m["bins"]*m["width_ms"]/1000) < 1e-8
            k, ac = m[f"residual_{p}"] or (None, None)
            rows.append(dict(id=m["id"], order=p, d2=f["d2"] if valid else None,
                             flag=f["flag"], valid=bool(valid), excess=k, max_acf=ac,
                             kurtosis_warning=abs(k)>1 if k is not None else None,
                             acf_warning=ac>.1 if ac is not None else None))
    assert max(errors) < 1e-7
    table(batch+"_fits.csv", rows, folder)
    rc.update(matlab=data["matlab"], toolkit=PIN, input_sha256=data["input_sha256"],
              fits=len(rows), valid=sum(r["valid"] for r in rows), max_ar_error=max(errors))
    values = {(r["id"],r["order"]): r["d2"] for r in rows}
    if batch == "method":
        previous = HERE.parent/"neuron_rnn_criticality/results/v1_windows.csv"
        diffs = []
        with previous.open() as stream:
            for r in csv.DictReader(stream):
                if r["window"] not in ("full", "late") or int(r["n"]) not in (68, 23816) and r["sample"]=="Bugnon":
                    continue
                if r["sample"] == "Bugnon":
                    prefix = "Bugnon"+r["n"]+"_"+(r["seed"] or "99")
                else:
                    prefix = "V1_"+r["window"]+"_"+r["sample"]
                for state in ("wake", "sleep"):
                    key = f"{prefix}_{state}_raw_40", int(r["order"])
                    diffs.append(abs(values[key]-float(r[state+"_d2"])))
        rc.update(replays=len(diffs), max_replay_error=max(diffs))
        print("Replay", len(diffs), max(diffs))
        assert len(diffs) == 120 and max(diffs) < 1e-5
    receipt.write_text(json.dumps(rc, indent=2)+"\n")
    print(rc)
    return inputs, values


def describe(x, rng, bootstrap=True):
    x = np.array(x, float)
    lo, hi = (np.quantile(rng.choice(x, (5000,len(x))).mean(1), [.025,.975])
              if bootstrap and len(x)>1 else (None,None))
    return dict(n=len(x), mean=x.mean(), median=np.median(x), positive=sum(x>0),
                low=lo, high=hi, minimum=x.min(), maximum=x.max())


def contrasts(inputs, values):
    series = defaultdict(list)
    for r in inputs:
        if r["state"] == "na":
            continue
        v = "phase" if r["variant"].startswith("phase") else r["variant"]
        for p in (5, r["alternate_order"]):
            x = values[r["id"],p]
            if x is not None:
                series[r["group"], r["sample"], v, r["width_ms"], p, r["state"]].append(x)
    paired, groups = [], defaultdict(list)
    for key in sorted(series):
        group, sample, v, width, order, state = key
        if state != "wake" or (*key[:-1],"sleep") not in series:
            continue
        w,s = (np.mean(series[*key[:-1],t]) for t in ("wake","sleep"))
        paired.append(dict(group=group,sample=sample,variant=v,width=width,order=order,wake=w,sleep=s,delta=s-w))
        groups[group, v, width, order].append(s-w)
    table("paired.csv", paired)
    rng = np.random.default_rng(119)
    table("contrasts.csv", [dict(group=g,variant=v,width=w,order=p,**describe(x,rng,g.startswith("V1")))
                           for (g,v,w,p),x in sorted(groups.items())])


def controls(inputs, values):
    rng = np.random.default_rng(802)
    result = []
    for p in (5,10):
        ref = {m["variant"]: values[m["id"],p] for m in inputs if m["group"]=="target"}
        samples = defaultdict(dict)
        for r in inputs:
            if r["group"]=="AR" and values[r["id"],p] is not None:
                samples[r["variant"]][r["sample"]] = values[r["id"],p]
        for v, group in sorted(samples.items()):
            base = samples["gauss30" if v.endswith("30") else "gauss"]
            paired = [group[i]-base[i] for i in sorted(group.keys() & base.keys())]
            target = ref.get(v,ref["tau240"])
            err = np.abs(np.array(list(group.values()))-target)
            result.append(dict(variant=v,order=p,level=np.mean(list(group.values())),clean_target=target,
                               mae=err.mean(),p90=np.quantile(err,.9),**describe(paired,rng)))
    table("controls.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=["method","model","partial"])
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    inputs, values = verified(args.batch, args.artifact)
    if args.batch == "method":
        contrasts(inputs, values)
        controls(inputs, values)
