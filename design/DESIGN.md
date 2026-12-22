# Where does the gain come from when an LLM is the variation operator in alpha mining?

Dr. Nam H. Le. drnamlabs.com, bunnyquant.com

Pre-registered 2026-12-20, before any run. Nothing here is a result.

## Question

LLM-guided evolution (FunSearch, AlphaEvolve, LMX, LLaMEA, and the LLM alpha miners
QuantaAlpha, AlphaAgent, R&D-Agent) credits the LLM operator. Three sources are confounded:

1. **Selection**: the evolutionary loop (population + fitness selection), not the operator.
2. **Fitness feedback in the operator**: the LLM reads parents' scores and moves uphill.
3. **Name prior / recall**: the LLM knows what `correlation(rank(volume), rank(vwap))` means
   and has read Alpha101; it may be recalling published alphas, not searching.

This is rung 6 of the ladder in "Selection in Disguise" (GPEM): target information
re-entering variation through pretraining.

## Arms (same search space, same evaluation budget, same seeds, same initial population)

| arm | operator | selection loop | isolates |
| --- | --- | --- | --- |
| `random` | grammar random formulas | none (best of N) | floor |
| `gp` | blind subtree crossover + mutation | steady-state tournament | selection with blind variation |
| `llm_noevo` | LLM writes formulas, no parents, no scores | none (best of N) | LLM prior alone |
| `llm` | LLM sees 4 tournament-chosen parents with their train IC | steady-state tournament | full system |
| `llm_shuf` | as `llm`, scores permuted across parents, order shuffled | same | placebo: is fitness feedback in the prompt used? |
| `llm_mask` | as `llm`, every operator and field renamed to opaque tokens (f1.., x1..) with arity only | same | name prior + recall |

Contrasts:
- selection: `llm` vs `llm_noevo`, `gp` vs `random`
- feedback in operator: `llm` vs `llm_shuf`
- names/recall: `llm` vs `llm_mask`, plus direct recall measures below
- operator at all: `llm` vs `gp`

## Setup

- Search space: Alpha101 vocabulary in the the DSL DSL (public operators only).
  Fields open, high, low, close, volume, vwap, returns, amount, adv{d}. vwap is not in the
  panel and is the typical price (h+l+c)/3. Size cap 30 nodes.
- Data: S&P 500 daily (498 current names, survivorship bias acknowledged; equal across arms).
- Target (as gp_alpha_sp500): signal at close t, R = close[t+1]/open[t+1] - 1.
- Reward used by every selection loop: mean daily cross-sectional rank IC on train
  2017-2021 (field standard). Invalid if fewer than 50% of train days have a valid IC.
- Steady-state loop: population 50, tournament size 3, 4 parents per step, up to 4 children
  per step, children replace the worst. Budget = 1000 unique formula evaluations per run
  (initial 50 included). LLM calls and wall-clock are logged and reported as cost.
- LLM: qwen3:14b local (Ollama), thinking off, temperature 0.8. Its training data ends before
  2025, so 2026 is outside it.
- Seeds: 5 per arm (common random numbers: same seed = same initial population).

## Outcomes (computed once, after all runs are frozen)

Per run, the top-1 and top-10 formulas by train IC:
- raw rank IC on test 2024-2025 and on fresh 2026 (2026-01-02 .. 2026-12-03, from panel_recent);
- **residual IC**: per-day OLS of the signal's cross-sectional rank on the ranks of the
  Alpha101 signals (evaluable ones), IC of the residual. This is the "new information" part;
- **recall**: exact match of the abstract form (windows to W, constants to C) to any formula in
  the formula corpus (Alpha101 + GTJA191 + Alpha158), and max |cross-sectional corr| with any
  Alpha101 signal;
- selection-adjusted: train IC minus test IC (winner's curse proxy).

Statistics: per-arm means over seeds with bootstrap CI; Welch t + Mann-Whitney + Cohen's d for
the four contrasts. 5 seeds is low power; effect sizes are the honest report.

## Predictions (written before runs)

- P1: `llm` ≈ `llm_shuf` on test IC (the operator does not use the score; the loop does).
- P2: `llm` > `llm_mask` on train and test 2024-25, with the gap shrinking on 2026, and `llm`
  with the higher recall rate.
- P3: `llm_noevo` < `llm` (selection matters), but `llm_noevo` > `random` (prior matters).
- P4: `gp` ≈ `llm` on test residual IC at equal evaluations; `llm` far more costly in wall-clock.
