# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Figure: top-10 IC per arm on train / test 2024-25 / fresh 2026 (seed dots, mean bar), and similarity to Alpha101."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
H = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
R = pd.read_csv(os.path.join(H, "table_runs.csv"))
ARMS = ["random", "gp", "llm_noevo", "llm", "llm_shuf", "llm_mask"]
LAB = {"random": "random", "gp": "GP", "llm_noevo": "LLM\nno loop", "llm": "LLM\nloop",
       "llm_shuf": "LLM loop\nshuffled\nscores", "llm_mask": "LLM loop\nmasked\nnames"}
COL = {"random": "#9e9e9e", "gp": "#2b6cb0", "llm_noevo": "#c05621", "llm": "#d69e2e", "llm_shuf": "#38a169", "llm_mask": "#805ad5"}
panels = [("top10_train_ic", "Train 2017-21 (selected on)"), ("top10_test_ic", "Test 2024-25"),
          ("top10_fresh_ic", "Fresh 2026 (after LLM cutoff)"), ("top10_maxcorr", "Similarity to Alpha101")]
fig, axs = plt.subplots(1, 4, figsize=(18, 5))
rng = np.random.default_rng(0)
for ax, (m, title) in zip(axs, panels):
    for i, a in enumerate(ARMS):
        v = R[R.arm == a][m].values
        ax.bar(i, v.mean(), color=COL[a], alpha=0.35, width=0.7)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, color=COL[a], s=22, zorder=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([LAB[a] for a in ARMS], fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("max |rank corr| with an Alpha101 signal" if m == "top10_maxcorr" else "mean daily rank IC, top-10 formulas")
fig.text(0.5, 0.005, "bar = mean over 5 seeds, dot = one seed", ha="center", fontsize=9)
fig.suptitle("Where the gain comes from: 6 arms x 5 seeds, 1000 formula evaluations each (S&P 500 daily, qwen3:14b)", fontsize=12)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(H, "fig_arms.png"), dpi=130)
