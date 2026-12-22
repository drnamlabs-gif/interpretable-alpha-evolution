# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Outcomes of the LLM-operator ablation, computed once after the runs are frozen (DESIGN.md).

Per run: top-1 and top-10 formulas by train IC ->
  IC on val / test (2024-25) / fresh (2026, outside the LLM's training data),
  residual IC on test and fresh after per-day OLS on the 5 Alpha101 signals most correlated with it on val,
  recall: abstract form found in the formula corpus, max |rank corr| with any Alpha101 signal (val days).
Writes results/table_runs.csv, results/table_formulas.csv, results/contrasts.csv, results/summary.json.
"""
import glob, json, os, warnings
import numpy as np
import pandas as pd
from scipy import stats
import core

warnings.filterwarnings("ignore")
OUT = os.path.join(core.HERE, "results"); os.makedirs(OUT, exist_ok=True)
ARMS = ["random", "gp", "llm_noevo", "llm", "llm_shuf", "llm_mask"]
TOPK = 10


def cs_rank(S):
    return S.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True)


class World:
    def __init__(self):
        self.Jm = core.Judge(splits=("train", "val", "test"))
        self.Jr = core.Judge(os.path.join(core.ROOT, "data", "panel_recent.pkl"), splits=("fresh",))
        idx = self.Jm.R.index
        self.val_days = idx[core.mask_of(idx, "val")][::3]
        self.test_days = idx[core.mask_of(idx, "test")]
        ridx = self.Jr.R.index
        self.fresh_days = ridx[core.mask_of(ridx, "fresh")]
        corpus = json.load(open(os.path.join(core.ROOT, "data", "formula_corpus.json")))
        self.corpus_abs = {c["abstract"] for c in corpus}
        self.a101 = {}
        from search import sexpr
        for c in corpus:
            if c["corpus"] != "alpha101":
                continue
            t = sexpr(c["tree"])
            try:
                Sm, Sr = self.Jm.signal(t), self.Jr.signal(t)
            except Exception:
                continue
            Rm = cs_rank(Sm)
            if Rm.loc[self.test_days].notna().mean().mean() < 0.5:
                continue
            self.a101[c["id"]] = dict(val=Rm.loc[self.val_days].values.astype(np.float32),
                                      test=Rm.loc[self.test_days].values.astype(np.float32),
                                      fresh=cs_rank(Sr).loc[self.fresh_days].values.astype(np.float32))
        print("alpha101 reference signals:", len(self.a101), flush=True)

    def ic_split(self, S, R, days):
        ic = core.daily_ic(S.loc[days], R.loc[days])
        return ic

    def residual_ic(self, x, regs, r):
        """x, r: (T, N) arrays (rank of signal, target); regs: list of (T, N). Per-day OLS residual -> Spearman IC."""
        out = np.full(x.shape[0], np.nan)
        for d in range(x.shape[0]):
            cols = [x[d], r[d]] + [g[d] for g in regs]
            ok = np.all(np.isfinite(np.vstack(cols)), axis=0)
            if ok.sum() < 100:
                continue
            X = np.column_stack([np.ones(ok.sum())] + [g[d][ok] for g in regs])
            beta, *_ = np.linalg.lstsq(X, x[d][ok], rcond=None)
            e = x[d][ok] - X @ beta
            out[d] = stats.spearmanr(e, r[d][ok])[0]
        return out

    def describe(self, t):
        Sm, Sr = self.Jm.signal(t), self.Jr.signal(t)
        Rm, Rr = cs_rank(Sm), cs_rank(Sr)
        res = {}
        for name, S, R, days in (("val", Sm, self.Jm.R, self.Jm.R.index[core.mask_of(self.Jm.R.index, "val")]),
                                 ("test", Sm, self.Jm.R, self.test_days), ("fresh", Sr, self.Jr.R, self.fresh_days)):
            ic = self.ic_split(S, R, days)
            res[name + "_ic"] = float(ic.mean())
            res[name + "_t"] = float(ic.mean() / ic.std() * np.sqrt(ic.notna().sum()))
        # nearest Alpha101 signals, chosen on val days only
        xv = Rm.loc[self.val_days].values
        cors = {}
        for k, a in self.a101.items():
            ok = np.isfinite(xv) & np.isfinite(a["val"])
            with np.errstate(all="ignore"):
                c = [np.corrcoef(xv[d][ok[d]], a["val"][d][ok[d]])[0, 1] for d in range(0, len(xv), 4) if ok[d].sum() > 100]
            cors[k] = abs(np.nanmean(c)) if c else 0.0
        near = sorted(cors, key=lambda k: -cors[k])[:5]
        res["max_corr_a101"] = float(cors[near[0]]) if near else 0.0
        res["nearest_a101"] = near[0] if near else None
        rt = self.Jm.R.loc[self.test_days].values
        rf = self.Jr.R.loc[self.fresh_days].values
        res["test_res_ic"] = float(np.nanmean(self.residual_ic(Rm.loc[self.test_days].values, [self.a101[k]["test"] for k in near], rt)))
        res["fresh_res_ic"] = float(np.nanmean(self.residual_ic(Rr.loc[self.fresh_days].values, [self.a101[k]["fresh"] for k in near], rf)))
        res["recall_exact"] = core.abstract_key(t) in self.corpus_abs
        return res


def load_runs():
    runs = []
    for d in sorted(glob.glob(os.path.join(core.HERE, "runs", "*_s*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        L = [json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))]
        runs.append((s, L))
    return runs


def boot_ci(x, n=5000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def contrast(a, b, name, metric):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    rng = np.random.default_rng(1)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
    return dict(contrast=name, metric=metric, mean_a=a.mean(), mean_b=b.mean(), diff=a.mean() - b.mean(),
                ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5),
                welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue,
                mw_p=stats.mannwhitneyu(a, b).pvalue, cohen_d=d)


def main():
    W = World()
    runs = load_runs()
    frows, rrows = [], []
    for s, L in runs:
        arm, seed = s["arm"], s["seed"]
        valid = [r for r in L if r["valid"]]
        prop = [r for r in L if r["src"] != "init"]
        top = sorted(valid, key=lambda r: -r["fit"])[:TOPK]
        for rank, r in enumerate(top):
            t = core.parse_text(r["expr"])
            d = W.describe(t)
            frows.append(dict(arm=arm, seed=seed, rank=rank, expr=r["expr"], train_ic=r["fit"], **d))
        # recall over everything the operator proposed (not just the winners)
        rec = np.mean([core.abstract_key(core.parse_text(r["expr"])) in W.corpus_abs for r in prop]) if prop else np.nan
        best_curve = np.maximum.accumulate([r["fit"] for r in L])
        rrows.append(dict(arm=arm, seed=seed, evals=s["evals"], calls=s["calls"], secs=s["secs"],
                          valid_frac=np.mean([r["valid"] for r in prop]) if prop else np.nan,
                          proposed_recall=rec, best_train_at_250=best_curve[min(249, len(L) - 1)],
                          best_train_final=best_curve[-1]))
        print(arm, seed, "done", flush=True)
    F = pd.DataFrame(frows); F.to_csv(os.path.join(OUT, "table_formulas.csv"), index=False)
    R = pd.DataFrame(rrows)
    agg = F.groupby(["arm", "seed"]).agg(
        top1_test_ic=("test_ic", lambda x: x.iloc[0]), top1_fresh_ic=("fresh_ic", lambda x: x.iloc[0]),
        top1_test_res=("test_res_ic", lambda x: x.iloc[0]), top1_fresh_res=("fresh_res_ic", lambda x: x.iloc[0]),
        top10_train_ic=("train_ic", "mean"), top10_val_ic=("val_ic", "mean"), top10_test_ic=("test_ic", "mean"),
        top10_fresh_ic=("fresh_ic", "mean"), top10_test_res=("test_res_ic", "mean"),
        top10_fresh_res=("fresh_res_ic", "mean"), top10_maxcorr=("max_corr_a101", "mean"),
        top10_recall=("recall_exact", "mean")).reset_index()
    R = R.merge(agg, on=["arm", "seed"])
    R["shrink_test"] = R["top10_train_ic"] - R["top10_test_ic"]
    R.to_csv(os.path.join(OUT, "table_runs.csv"), index=False)
    metrics = ["best_train_final", "top10_train_ic", "top10_val_ic", "top10_test_ic", "top10_fresh_ic",
               "top10_test_res", "top10_fresh_res", "top1_test_ic", "top1_fresh_ic", "top10_maxcorr",
               "top10_recall", "proposed_recall", "shrink_test"]
    pairs = [("llm", "llm_noevo", "selection (LLM)"), ("gp", "random", "selection (blind)"),
             ("llm", "llm_shuf", "score feedback in prompt"), ("llm", "llm_mask", "names / recall"),
             ("llm", "gp", "LLM vs blind operator"), ("llm_noevo", "random", "LLM prior, no loop"),
             ("llm_mask", "gp", "masked LLM vs blind")]
    C = []
    for a, b, name in pairs:
        A, B = R[R.arm == a], R[R.arm == b]
        if len(A) < 2 or len(B) < 2:
            continue
        for m in metrics:
            C.append(contrast(A[m].dropna(), B[m].dropna(), name, m))
    pd.DataFrame(C).to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    summ = R.groupby("arm")[metrics + ["secs", "calls", "valid_frac"]].mean().reindex(ARMS)
    summ.to_csv(os.path.join(OUT, "summary_by_arm.csv"))
    print(summ.round(4).T.to_string())


if __name__ == "__main__":
    main()
