# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Outcomes of the planted-signal sweep (DESIGN_SNR.md).

Per run: best train IC on R_syn, test IC (2024-25, R_syn) of the top-1 formula, recovery of the plant
(mean daily |rank corr| with the plant on test days), exact recovery (same form as the plant up to windows),
evaluations until the running best first reaches recovery > 0.8.
Writes results_snr/table_runs.csv, contrasts.csv, fig_snr.png.
"""
import glob, json, os, warnings
import numpy as np
import pandas as pd
from scipy import stats
import core

warnings.filterwarnings("ignore")
OUT = os.path.join(core.HERE, "results_snr"); os.makedirs(OUT, exist_ok=True)
P, _ = core.build_panel(os.path.join(core.ROOT, "data", "panel.pkl"))
IDX = P["close"].index
DAYS = IDX[core.mask_of(IDX, "test")][::3]
PLANT_T = core.parse_text(core.PLANT)
PLANT_ABS = core.abstract_key(PLANT_T)
PR = core.ops.ev(PLANT_T, P).loc[DAYS].rank(axis=1).values


def recovery(t):
    try:
        S = core.ops.ev(t, P)
        X = S.replace([np.inf, -np.inf], np.nan).loc[DAYS].rank(axis=1).values
    except Exception:
        return 0.0
    c = []
    for d in range(len(DAYS)):
        ok = np.isfinite(X[d]) & np.isfinite(PR[d])
        if ok.sum() > 100 and np.std(X[d][ok]) > 0:
            c.append(abs(np.corrcoef(X[d][ok], PR[d][ok])[0, 1]))
    return float(np.mean(c)) if c else 0.0


def one_run(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    L = [json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))]
    best, best_fit, first80, recs = None, -9, None, {}
    for r in L:
        if r["valid"] and r["fit"] > best_fit:
            best, best_fit = r, r["fit"]
            rec = recovery(core.parse_text(r["expr"]))
            recs[r["n"]] = rec
            if first80 is None and rec > 0.8:
                first80 = r["n"]
    top = core.parse_text(best["expr"])
    tag = os.path.basename(d).rsplit("_s", 1)[0]
    return dict(level=s["snr"], arm=tag, seed=s["seed"], calls=s["calls"], secs=s["secs"],
                best_train_ic=best["fit"], top1_test_ic=best["test_ic"], top1_val_ic=best["val_ic"],
                recovery=recs[best["n"]], exact=core.abstract_key(top) == PLANT_ABS,
                evals_to_rec80=first80 if first80 is not None else np.nan, top1_expr=best["expr"],
                n_best_changes=len(recs))


def contrast(A, B, name, m, level):
    a, b = A[m].dropna().values.astype(float), B[m].dropna().values.astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    rng = np.random.default_rng(1)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return dict(level=level, contrast=name, metric=m, mean_a=a.mean(), mean_b=b.mean(), diff=a.mean() - b.mean(),
                ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5),
                welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue, mw_p=stats.mannwhitneyu(a, b).pvalue,
                cohen_d=(a.mean() - b.mean()) / sd if sd > 0 else np.nan)


def main():
    from concurrent.futures import ProcessPoolExecutor
    dirs = [d for d in sorted(glob.glob(os.path.join(core.HERE, "runs_snr", "ic*", "*_s*")))
            if os.path.exists(os.path.join(d, "summary.json"))]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one_run, dirs))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "table_runs.csv"), index=False)
    metrics = ["best_train_ic", "top1_test_ic", "recovery", "exact", "evals_to_rec80"]
    pairs = [("llm", "llm_shuf", "score feedback"), ("llm", "llm_noevo", "selection loop (LLM)"),
             ("gp", "random", "selection loop (blind)"), ("llm", "gp", "LLM vs blind operator"),
             ("llm_noevo", "random", "LLM prior, no loop"),
             ("llm_qwen332b", "llm_shuf_qwen332b", "score feedback (32B)"), ("llm_qwen332b", "llm", "32B vs 14B")]
    C = []
    for lv, G in R.groupby("level"):
        for a, b, name in pairs:
            for m in metrics:
                c = contrast(G[G.arm == a], G[G.arm == b], name, m, lv)
                if c:
                    C.append(c)
    pd.DataFrame(C).to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    # dose-response: does the llm - llm_shuf gap grow with level? bootstrap of (gap at top level - gap at 0.02)
    dose = []
    for m in ["recovery", "top1_test_ic", "best_train_ic"]:
        g = {}
        for lv, G in R.groupby("level"):
            a, b = G[G.arm == "llm"][m].values, G[G.arm == "llm_shuf"][m].values
            if len(a) and len(b):
                g[lv] = (a, b)
        if len(g) >= 2:
            lo, hi = min(g), max(g)
            rng = np.random.default_rng(2)
            bs = []
            for _ in range(5000):
                f = lambda ab: rng.choice(ab[0], len(ab[0])).mean() - rng.choice(ab[1], len(ab[1])).mean()
                bs.append(f(g[hi]) - f(g[lo]))
            dose.append(dict(metric=m, low=lo, high=hi, gap_low=g[lo][0].mean() - g[lo][1].mean(),
                             gap_high=g[hi][0].mean() - g[hi][1].mean(), ci_lo=np.percentile(bs, 2.5),
                             ci_hi=np.percentile(bs, 97.5)))
    pd.DataFrame(dose).to_csv(os.path.join(OUT, "dose_response.csv"), index=False)
    S = R.groupby(["level", "arm"])[metrics + ["calls", "secs"]].mean()
    S.to_csv(os.path.join(OUT, "summary.csv"))
    print(S.round(4).to_string())
    print(pd.DataFrame(dose).round(4).to_string())


if __name__ == "__main__":
    main()
