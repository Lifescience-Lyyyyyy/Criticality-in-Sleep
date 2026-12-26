"""Render the audited summary tables. No source recordings required."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

A = Path(__file__).resolve().parent
dark, blue, orange, gray = "#162D44", "#007F86", "#C55625", "#697D90"
plt.rcParams.update({"font.size": 10, "text.color": dark, "axes.labelcolor": dark,
                     "xtick.color": dark, "ytick.color": dark, "axes.edgecolor": "#BDCAD5",
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    return pd.read_csv(A/"results"/(name+".csv")).query(
        "area=='DG' and order==5 and mode=='regular'")


fig, axs = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
a, b, c, d = axs.ravel()
for ax, label in zip(axs.ravel(), ["A    NREM across recording dates", "B    Early to late change in NREM",
                                    "C    Variance of the four-sample mean", "D    Forecast error on later dates"]):
    ax.set_title(label, loc="left", weight="bold", pad=12, fontsize=12)
    ax.grid(axis="y", color="#E2E9EF", linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

t = read("effects").query("group=='full'").groupby(["animal", "date"]).late.mean()
rep = read("replicates").query("endpoint=='late'").groupby(["animal","date"])[["EA","EB","LA","LB"]].mean()
for i, (name, group) in enumerate(t.groupby(level=0)):
    x = np.linspace(i-.31, i+.31, len(group))
    a.plot(x, group.values, "o-", color=blue, lw=1, ms=4)
    a.plot([i-.32, i+.32], [group.mean()]*2, color=dark, lw=2)
a.set_xticks(range(7), [k[-2:] for k in t.index.levels[0]])
a.set(xlabel="Mouse   /   dates in chronological order", ylabel="Window effect W")
x, y = rep.LA-rep.EA, rep.LB-rep.EB
lim = max(abs(x).max(), abs(y).max())*1.08
b.axhline(0, color=gray, lw=.65)
b.axvline(0, color=gray, lw=.65)
b.plot([-lim, lim], [-lim, lim], "--", color=gray, lw=1)
b.scatter(x, y, s=25, color=np.where(x*y > 0, blue, orange), alpha=.85, edgecolor="white", lw=.5)
b.set(xlabel="Change in W, split A", ylabel="Change in W, split B", xlim=(-lim, lim), ylim=(-lim, lim))
v = read("stability").query("panel=='four' and endpoint=='late'").iloc[0]
vals = 1000*v[["between","date_residual","epoch","sampling"]].to_numpy(float)
c.bar(["Mouse","Date residual","Epoch","Sampling"], vals, color=[dark, blue, orange, gray], width=.63)
c.axhline(0, color=dark, lw=.8)
c.set_ylabel("Estimated variance  (× 10⁻³)")
s = read("scores").query("endpoint=='late' and model in ('baseline','learned')")
for state, color, offset in [("NREM", blue, -.18), ("REM", orange, .18)]:
    q = s[s.target == state]
    vals = [q[q.model == "baseline"].mae.iloc[0], *q[q.model == "learned"].sort_values("minutes").mae]
    d.bar(np.arange(4)+offset, vals, .34, label=state, color=color)
d.set_xticks(np.arange(4), ["None", "2 min", "5 min", "10 min"])
d.set(xlabel="First-date NREM used for calibration", ylabel="Mean absolute error in W")
d.set_ylim(0, d.get_ylim()[1]*1.22)
d.legend(frameon=False, ncol=2, loc="upper right")
fig.savefig(A/"dates.png", dpi=200, facecolor="white")
