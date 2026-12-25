"""Pair validated MATLAB fits and score one-step prediction in the second 60 seconds."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from join_fits import info, read_artifact, verify_fit_input
from metrics import integrated, lag_cov

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def prediction_gain(series, coefficients):
    # Common test points for both orders. The control predicts the training mean.
    test = series[1500:] - series[:1500].mean()
    error = lfilter(np.r_[1., -np.asarray(coefficients)], [1.], test)[10:]
    return 100 * (1 - error @ error / (test[10:] @ test[10:]))


def paired_results(artifacts):
    counts, fits = {}, {}
    for batch, path in zip(("v1", "v1check"), artifacts, strict=True):
        receipt = json.loads((R/f"{batch}_matlab_receipt.json").read_text())
        records, _, _ = read_artifact(path, receipt)
        inputs = json.load(gzip.open(R/f"{batch}_counts.json.gz"))["cases"]
        raw = {r["record"]["id"]: r for r in records}
        assert len(raw) == len(records) == len(inputs)
        for meta in inputs:
            key = meta["id"]
            r = raw.pop(key)
            counts[key] = meta.pop("counts")
            assert key not in fits and meta == r["record"]
            verify_fit_input(r, counts[key])
            fits[key] = r
    assert len(fits) == 316
    old = json.loads((R/"bugnon_fits.json").read_text())["records"]
    for m in old:
        new = fits[m["id"]+"_first"]
        for src, dst in (("fit", "fit"), ("ar10", "long_reach")):
            assert abs(new[dst]["d2"] - m[src]["d2"]) < 1e-7
    print("Checked all input series and reproduced 28 prior estimates")
    for record in fits.values():
        m = record["record"]
        if m["window"] == "train":
            continue
        observed = m["category"] == "v1_observed"
        if (m["state"] if observed else m["context"]) not in ("WAKE", "wake"):
            continue
        wake = m["id"]
        sleep = wake.replace("WAKE", "NREM") if observed else wake.replace("wake", "sleep")
        other = fits[sleep]["record"]
        assert m["n_units"] == other["n_units"] and m.get("sampled_gids") == other.get("sampled_gids")
        for field, order in (("fit", 5), ("long_reach", 10)):
            row = dict(group=m["category"], sample=m["session"] if observed else "Bugnon",
                       n=m["n_units"], seed=m.get("sample_seed"), window=m["window"], order=order)
            for label, key in (("wake", wake), ("sleep", sleep)):
                f = fits[key][field]
                q = info(f)
                x = np.asarray(counts[key][0], float)
                cov = lag_cov([x], 50)
                row[label+"_d2"] = q["d2"]
                row[label+"_tau_ms"] = 1000*integrated(cov/cov[0], .04)[0]
                row[label+"_fano"] = f["fano"]
                row[label+"_excess_kurtosis"] = q["residual_excess_kurtosis"]
                row[label+"_max_residual_acf"] = q["max_residual_acf"]
                row[label+"_test_gain_pct"] = None
                if m["duration_seconds"] == 120:
                    train_key = key+"_train"
                    if train_key not in fits:
                        prefix = key.removesuffix("full")
                        train_key = prefix+"first"
                        assert counts[prefix+"second"][0] == x[1500:].tolist()
                    assert counts[train_key][0] == x[:1500].tolist()
                    train = fits[train_key][field]
                    if info(train)["numerical_pass"]:
                        row[label+"_test_gain_pct"] = prediction_gain(x, train["ar_coefficients"])
            w, s = row["wake_d2"], row["sleep_d2"]
            row["delta_d2"] = s-w if None not in (w, s) else None
            yield row


def plot(rows):
    from plot_snn import grid, save, scope

    fig, (a, b, c, d) = grid(2, 2, (9.1, 5.9))
    fig.suptitle("Sleep–wake differences in critical distance", weight="bold", fontsize=13)
    for ax in (a, b, c, d):
        ax.axhline(0, color="#657780", lw=.85, ls="--", zorder=0)
        ax.set_ylabel("Δd₂  (bits/s)")
        ax.grid(axis="y", alpha=.13)
    a.set_title("Mouse V1  ·  13 sessions", loc="left")
    b.set_title("Bugnon  ·  23,816 cortical cells", loc="left")
    labels = ["First 60 s", "Next 60 s", "Full 120 s", "Late 120 s"]
    a.set_xticks(range(4), labels)
    b.set_xticks(range(3), labels[:3])
    a.set_xlim(-.48, 3.48)
    b.set_xlim(-.48, 2.48)
    b.set_ylim(-4, .8)
    for order, ax, color, dx in ((5, c, "#135d80", -.15), (10, d, "#bd521f", .15)):
        sub = [r for r in rows if r["order"] == order and r["delta_d2"] is not None]
        real = [r for r in sub if r["group"] == "v1_observed"]
        model = [r for r in sub if r["group"] == "bugnon_v1_size"]
        for j, w in enumerate(("first", "second", "full", "late")):
            y = [r["delta_d2"] for r in real if r["window"] == w]
            a.scatter(j+dx+np.linspace(-.08, .08, len(y)), y, s=13, color=color, alpha=.52)
            a.plot(j+dx, np.mean(y), "_", ms=16, mew=2.3, color=color,
                   label=f"AR({order}) mean" if not j else None)
            if w != "late":
                value, = [r["delta_d2"] for r in sub if r["window"] == w and r["n"] == 23816]
                b.bar(j+dx, value, width=.27, color=color)
                b.text(j+dx, value+.13*np.sign(value), f"{value:+.3f}", ha="center",
                       va="bottom" if value >= 0 else "top", color=color, weight="bold")
        ax.set_title(f"Matched unit counts  ·  AR({order})  ·  120 s", loc="left")
        ax.set_xlabel("Recorded or sampled units")
        full = [r for r in real if r["window"] == "full"]
        ax.scatter([r["n"] for r in full], [r["delta_d2"] for r in full],
                   s=24, color="#09766e", label="Mouse V1")
        sizes = sorted({r["n"] for r in model})
        values = [[r["delta_d2"] for r in model if r["n"] == n] for n in sizes]
        ax.vlines(sizes, list(map(min, values)), list(map(max, values)), lw=1.3, color="#8753a1")
        ax.scatter(sizes, list(map(np.median, values)), marker="D", s=18,
                   color="#8753a1", label="Bugnon", zorder=3)
        ax.set_xlim(30, 109)
        ax.margins(y=.16)
    a.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.02))
    a.set_ylim(top=max(r["delta_d2"] for r in rows if r["delta_d2"] is not None)+1.15)
    c.legend(frameon=False, ncol=2, loc="lower center", fontsize=7)
    scope(fig, "Mouse V1: NREM − Wake, one dot per session. Bugnon: Sleep-like − Wake, one network (seed 99), author parameters.\n"
          "40 ms bins. C–D: first 120 s, median and range across three nested draws (2401–2403) at each of 12 sizes.")
    save(fig, ROOT/"figures", 9, "bugnon_v1_windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs=2, metavar=("V1_ZIP", "CHECK_ZIP"))
    rows = list(paired_results(parser.parse_args().artifacts))
    with (R/"v1_windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "contrasts,", sum(r["delta_d2"] is None for r in rows), "unavailable")
    plot(rows)
