# Interpretable Alpha Evolution

**Where does the gain come from when a large language model is the mutation operator in a search for
interpretable trading formulas?**

Nam H. Le · University of Vermont · [drnamlabs.com](https://drnamlabs.com)

LLM-guided evolution (FunSearch, AlphaEvolve and their many descendants in quantitative finance) replaces the
blind mutation and crossover of genetic programming (GP) with a language model. The model sees a few parent
programs and their scores and is asked to write better ones. The usual story is that the model *reads the
scores and reasons about what to improve*. This repository tests that story with placebo controls on formulaic
equity alphas: short, human-readable expressions such as

```
rank(correlation(ts_rank((high - low), 10), delta(volume, 3), 20))
```

that map daily price and volume data to a cross-sectional ranking of S&P 500 stocks.

## The question, split into three

A gain from an LLM operator can come from

1. **selection**: the evolutionary loop keeps the better formulas and feeds them back as parents;
2. **score feedback**: the model actually uses the numbers it is shown;
3. **the prior**: what the model already knows about formulas, including published alphas it may recall.

Each is removed by one arm, at an equal budget of 1000 unique formula evaluations:

| Arm | What it is | What it removes |
|---|---|---|
| `random` | random formulas from the grammar | everything |
| `gp` | steady-state GP, blind subtree crossover and mutation | the LLM |
| `llm_noevo` | the LLM writes formulas from the task text alone; keep the best (best-of-N) | selection |
| `llm` | steady-state evolution, the LLM is the variation operator | nothing (full method) |
| `llm_shuf` | as `llm`, but the parents' scores are randomly permuted before the LLM sees them | score feedback |
| `llm_mask` | as `llm`, but every operator and field name is replaced by an opaque token | name prior and recall |

LLM: `qwen3:14b` (local, via Ollama, thinking off), with a `qwen3:32b` check. Fitness: mean daily
cross-sectional rank IC on 2017-2021; validation 2022-2023; test 2024-2025; a fresh 2026 window after the
model's training cutoff.

## Two experiments

**Real data.** The six arms on the real S&P 500 target. Out of sample everything is close to zero, so a null
for the LLM loop cannot tell "the operator does not work" from "there is nothing to find".

**A planted signal (positive control).** A hidden formula, chosen before any run and absent from every public
alpha corpus we checked, is added to next-day returns with a controlled strength (its train IC is set to 0.02,
0.05 or 0.10). The planted formula is the ground truth, so we can ask whether each arm *finds it*.

![planted-signal results](results_snr/fig_snr.png)

## Findings

1. **On real data the LLM loop is no better than best-of-N.** Evolution with the LLM operator reached the same
   best train IC as simply sampling the LLM 1000 times, and it generalised worse. No arm survives into 2026.
2. **With a strong enough signal the loop works, and the LLM beats GP by a wide margin.** At plant IC 0.10 the
   LLM loop's best formula reaches a test IC of 0.071 (the plant itself: 0.105), against 0.044 for best-of-N and
   0.029 for GP. One run rewrote the hidden formula almost verbatim inside its answer.
3. **The model does not use the scores.** Shuffling the scores it sees costs nothing measurable at any signal
   strength, and the gap does not grow with signal strength. The gain is *selection acting on proposals drawn
   from the model's prior*, not reasoning about fitness.
4. **The prior is not recall.** Hiding every operator and field name changed no outcome, and exact recall of
   any of 443 published formulas (Alpha101, GTJA191, Alpha158) is essentially zero.
5. **Interpretability pays for itself as an audit tool.** Because every candidate is a readable formula, the
   apparent out-of-sample lead of GP on real data could be traced to a disguised version of a known short-term
   reversal alpha (rank correlation 0.85 with Alpha101 #33), which then vanished in 2026.

Full numbers: [`RESULTS.md`](RESULTS.md). Pre-registered designs: [`design/`](design/).

## What a recovered formula looks like

Planted (hidden from every arm):
```
rank(correlation(ts_rank((high - low), 10), delta(volume, 3), 20))
```
Best formula of the LLM loop, seed 3 (rank correlation with the plant 0.9999 on test days):
```
scale(((rank(correlation(ts_rank((high - low), 10), delta(volume, 3), 20)) * 350) + ts_argmin(returns, 5)))
```
Best formula of GP, best seed (rank correlation 0.37):
```
covariance(stddev((correlation(ts_max(amount, 3), rank(correlation(ts_max(amount, 60),
           rank(stddev((amount - close), 2)), 60)), 60) - close), 2), volume, 20)
```

## Reproduce

```bash
pip install -r requirements.txt
python data/fetch_panel.py            # S&P 500 daily panel 2016-2025 -> data/panel.pkl
python data/fetch_panel.py --recent   # 2023 -> today, for the fresh 2026 window
ollama pull qwen3:14b                 # any Ollama server; pass --url to point elsewhere

# one run
python src/run.py --arm llm --seed 1 --budget 1000                 # real data
python src/run.py --arm llm --seed 1 --budget 1000 --snr 0.10      # planted signal

# sweeps, analysis, figures
python src/launch.py && python src/analyze.py && python src/fig.py
python src/launch_snr.py && python src/analyze_snr.py && python src/fig_snr.py
```

All completed runs (every evaluated formula with its scores) are in `runs/` and `runs_snr/`, so the analysis
and figures can be rebuilt without calling a model. `slurm/` has the cluster scripts used for part of the
planted-signal sweep. yfinance re-bases adjusted prices over time, so a fresh download will not match the
reported numbers to the last digit.

## Layout

```
src/        core.py (panel, IC judge, grammar, GP operators, planted signal), run.py (all arms),
            dsl.py / ops.py (formula parser and evaluator), analyze*.py, fig*.py, launch*.py
data/       tickers, formula corpus (Alpha101, GTJA191, Alpha158), download script, calibration cache
design/     pre-registered designs and predictions
results/    real-data tables and figure
results_snr/ planted-signal tables and figure
runs*/      raw logs of every run
```

## Limits

One planted formula; 2 to 8 seeds per cell; 1000 evaluations per run; local open-weight models of 14B and
32B parameters (a frontier model may use the scores); a current-constituent universe with survivorship bias;
no transaction costs, since no formula here is proposed for trading.

## License

Code: MIT. Market data is not redistributed; download it with `data/fetch_panel.py`.
