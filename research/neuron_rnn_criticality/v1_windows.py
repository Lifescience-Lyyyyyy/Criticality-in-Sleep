"""Build 40 ms Bugnon and mouse V1 inputs from audited recordings on Colab."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

WINDOWS = {"first": slice(0, 1500), "second": slice(1500, 3000), "full": slice(0, 3000)}


def windows(cases, meta, counts, *, full_only=False):
    assert len(counts) == 3000 and counts.min() >= 0
    for label, part in WINDOWS.items():
        if full_only and label != "full":
            continue
        x = counts[part]
        cases.append({**meta, "id": meta["id"]+"_"+label, "window": label,
                      "duration_seconds": len(x)*.04, "counts": [x.tolist()]})


def prepare(source, out):
    with ZipFile(source) as z:
        def checked(name, expected):
            data = z.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch: {name}")
            return BytesIO(data)

        archive = checked("bugnon_counts.json.gz",
                          "389792f8de1ed6216a1296a89da4c8074d6a714c4719f0a07279ae951c04a45d")
        old = json.load(gzip.GzipFile(fileobj=archive))
        assert all(old["physiology_pass"].values()) and len(old["cases"]) == 14
        ref = json.loads(z.read("bugnon_source_verification.json"))
        mouse = json.loads(z.read("mouse-preparation.json"))
        fixture = checked("mouse_population_40ms.mat", mouse["fixture_sha256"])
        cohort = loadmat(fixture, simplify_cells=True)["cohort"]
        cases = []
        sizes = set()
        for row in mouse["sessions"]:
            session, n = row["session"], row["units"]
            sizes.add(n)
            for state in ("WAKE", "NREM"):
                # The last histc bin is an endpoint, never a complete 40 ms bin.
                i, x = next((i, a) for i, a in enumerate(cohort[session][state]) if len(a) > 3000)
                meta = dict(id=session+"_"+state, session=session, region="V1", context="mouse",
                            state=state, category="v1_observed", bin_seconds=.04, variant="reference",
                            n_units=n, segment_index=i, provenance_sha256=mouse["fixture_sha256"])
                windows(cases, meta, x[:3000])
        assert len(cohort) == 13 and len(cases) == 78
        for condition in ("wake", "sleep"):
            info = ref[condition]
            with np.load(checked(f"bugnon-{condition}-cortical-spikes.npz", info["sha256"])) as s:
                gids = s["neuron_ids"]
                times = s["spike_times_seconds"]
                bins = np.rint(times/.0002).astype(np.int64)//200
                assert len(bins) == info["stable_window_spikes"] and bins.min() >= 0 and bins.max() < 3000
                cells = np.repeat(gids, np.diff(s["spike_times_offsets"]))
            if condition == "wake":
                ids = gids
            else:
                np.testing.assert_array_equal(ids, gids)

            def population(selected):
                part = bins[np.isin(cells, selected)] if selected is not None else bins
                return np.bincount(part, minlength=3000)

            for case in old["cases"]:
                if case["context"] != condition:
                    continue
                meta = case.copy()
                first, = meta.pop("counts")
                x = population(meta.get("sampled_gids"))
                np.testing.assert_array_equal(x[:1500], first)
                meta["category"] = "bugnon_window"
                windows(cases, meta, x)
                if case["category"] == "bugnon_original":
                    base = meta

            # Nested uniform samples. A repeated N gets one common set of model fits.
            for seed in (2401, 2402, 2403):
                order = np.random.default_rng(seed).permutation(gids)
                for n in sorted(sizes):
                    sample = np.sort(order[:n])
                    meta = dict(base, id=f"bugnon_{condition}_v1_{n}_{seed}", n_units=n,
                                category="bugnon_v1_size", sample_seed=seed, sampled_gids=sample.tolist())
                    windows(cases, meta, population(sample), full_only=True)
            print(condition, len(bins), "spikes, seven first halves verified")
    doc = dict(physiology_pass=old["physiology_pass"], cases=cases)
    out.write_bytes(gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0))
    print(len(cases), "cases", sorted(sizes), sha256(out.read_bytes()).hexdigest())


def late_check(source, out):
    """Non-overlapping end windows and the train halves needed for one-step forecasts."""
    root = source.parent
    assert sha256(source.read_bytes()).hexdigest() == "308d01b6b748a55ef846fa982795a3fb8fb061ce636049423016e1eff37661fa"
    prior = json.load(gzip.open(source))
    mouse = root / "mouse_population_40ms.mat"
    cohort = loadmat(mouse, simplify_cells=True)["cohort"]
    checksum = sha256(mouse.read_bytes()).hexdigest()
    cases = []
    for m in prior["cases"]:
        if m["window"] != "full":
            continue
        if m["category"] == "v1_observed":
            assert checksum == m["provenance_sha256"]
            segments = cohort[m["session"]][m["state"]]
            i = max(j for j, x in enumerate(segments) if len(x) > 3000)
            start = len(segments[i])-3001
            assert i > m["segment_index"] or (i == m["segment_index"] and start >= 3000)
            x = segments[i][start:-1].tolist()
            m = dict(m, segment_index=i, start_bin=start, counts=[x], window="late",
                     id=m["id"].removesuffix("full")+"late")
            cases.append(m)
        elif m["category"] != "bugnon_v1_size":
            continue
        cases.append(dict(m, id=m["id"]+"_train", counts=[m["counts"][0][:1500]],
                          window="train", duration_seconds=60))
    assert len(cases) == 124
    data = dict(prior, cases=cases)
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(len(cases), "cases including 26 non-overlapping V1 windows", sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--late-check", action="store_true")
    args = parser.parse_args()
    (late_check if args.late_check else prepare)(args.source, args.out)
