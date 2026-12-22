# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Figure for the planted-signal sweep: (a) test IC of the top-1 formula vs plant strength (0 = real data),
(b) recovery of the plant vs strength, (c) running-best train IC vs evaluations at the strongest plant."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results_snr")
ARMS = [("llm", "LLM loop", "#2a78d6", "o"), ("llm_shuf", "LLM loop, shuffled scores", "#eb6834", "s"),
        ("llm_noevo", "LLM best-of-N (no loop)", "#1baf7a", "^"), ("gp", "GP (blind operators)", "#eda100", "D"),
        ("random", "Random formulas", "#e87ba4", "v")]
PLANT_TEST = {0.0: 0.0, 0.02: 0.0228, 0.05: 0.0536, 0.10: 0.1049}
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e6e5e0"

R = pd.read_csv(os.path.join(OUT, "table_runs.csv"))
real = pd.read_csv(os.path.join(HERE, "results", "table_runs.csv"))


def mse(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0)


def curve(arm, level, n=1000):
    cs = []
    for d in glob.glob(os.path.join(HERE, "runs_snr", "ic%.2f" % level, arm + "_s*")):
        if os.path.basename(d).rsplit("_s", 1)[0] != arm or not os.path.exists(os.path.join(d, "summary.json")):
            continue
        best, c = -np.inf, np.full(n, np.nan)
        for r in map(json.loads, open(os.path.join(d, "evals.jsonl"))):
            if r["valid"]:
                best = max(best, r["fit"])
            if r["n"] <= n and np.isfinite(best):
                c[r["n"] - 1] = best
        cs.append(pd.Series(c).ffill().values)
    return np.nanmean(cs, axis=0)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
lv = [0.0, 0.02, 0.05, 0.10]
# (a)
a = ax[0]
a.plot(lv, [PLANT_TEST[l] for l in lv], ls="--", color=MUTED, lw=1.5)
a.text(0.10, 0.1049, " planted formula itself", color=MUTED, va="center", fontsize=9)
real_col = "top1_test_ic" if "top1_test_ic" in real.columns else None
for arm, lab, col, mk in ARMS:
    ys, es = [], []
    for l in lv:
        if l == 0.0:
            m, e = mse(real[real.arm == arm][real_col]) if real_col else (np.nan, 0)
        else:
            m, e = mse(R[(R.level.round(2) == l) & (R.arm == arm)]["top1_test_ic"])
        ys.append(m); es.append(e)
    a.errorbar(lv, ys, yerr=es, color=col, marker=mk, ms=7, lw=2, capsize=3, label=lab,
               markeredgecolor="white", markeredgewidth=1)
a.set_xticks(lv); a.set_xticklabels(["0\n(real data)", "0.02", "0.05", "0.10"])
a.set_xlabel("Strength of planted signal (its train IC)"); a.set_ylabel("Test IC 2024-25 of best formula")
a.set_title("(a) What the search finds out of sample", loc="left", color=INK)
a.grid(axis="y", color=GRID); a.set_xlim(-0.005, 0.135)
# (b)
b = ax[1]
for arm, lab, col, mk in ARMS:
    ys, es = zip(*[mse(R[(R.level.round(2) == l) & (R.arm == arm)]["recovery"]) for l in lv[1:]])
    b.errorbar(lv[1:], ys, yerr=es, color=col, marker=mk, ms=7, lw=2, capsize=3, markeredgecolor="white")
b.set_xticks(lv[1:]); b.set_ylim(0, 1)
b.set_xlabel("Strength of planted signal (its train IC)"); b.set_ylabel("Similarity of best formula to the plant")
b.set_title("(b) Does it recover the hidden formula?", loc="left", color=INK)
b.grid(axis="y", color=GRID)
# (c)
c = ax[2]
for arm, lab, col, mk in ARMS:
    y = curve(arm, 0.10)[:990]
    c.plot(np.arange(1, len(y) + 1), y, color=col, lw=2)
    off = {"llm": 0.002, "llm_shuf": -0.002, "gp": 0.0022, "random": -0.0022}.get(arm, 0)
    c.text(1005, y[-1] + off, lab.split(" (")[0].split(",")[0] + (" (shuffled)" if arm == "llm_shuf" else ""),
           color=INK, fontsize=8.5, va="center")
c.axhline(0.10, ls="--", color=MUTED, lw=1.5)
c.set_xlim(0, 1350); c.set_xlabel("Formulas evaluated"); c.set_ylabel("Best train IC so far")
c.set_title("(c) Search progress, plant IC 0.10", loc="left", color=INK)
c.grid(axis="y", color=GRID)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "fig_snr.png"), dpi=160)
print("saved")
