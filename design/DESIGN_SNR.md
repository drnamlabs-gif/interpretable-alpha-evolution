# Positive control: does the LLM loop work when there is something to find?

Dr. Nam H. Le. drnamlabs.com, bunnyquant.com

Pre-registered 2026-12-20, after the real-data ablation (RESULTS.md) and before any planted run.

## Why

On real data every arm is null out of sample, so a null for the LLM loop cannot separate
"the operator does not work" from "there is nothing to find". A planted signal with a known
formula and a controlled strength gives ground truth and a dose axis.

## Semi-synthetic target

- Plant (chosen before runs, not in the formula corpus, max |corr| with Alpha101 = 0.11, natural
  train IC = -0.003): `P = rank(correlation(ts_rank((high - low), 10), delta(volume, 3), 20))`.
- Z[t, i] = cross-sectional z-score of rank(P)[t, i] (information up to close t).
- R_syn[t, i] = R[t, i] + kappa * sigma_t * Z[t, i], sigma_t = cross-sectional sd of R on day t.
- kappa is set so the plant's mean train IC on R_syn equals the SNR level.
- Levels: IC_plant in {0.02, 0.05, 0.10}. 0.02 is the size of the best formulas found on real
  data (noise ceiling); 0.10 is a strong, easy signal. Real data (RESULTS.md) is level 0.
- The plant persists in 2024-25, so test IC on R_syn is a genuine out-of-sample target.

## Arms and budget

Unchanged from DESIGN.md: random, gp, llm_noevo, llm, llm_shuf (llm_mask dropped: recall is now
measured directly as recovery of a formula no model has seen). Population 50, tournament 3,
1000 unique evaluations, prompt text unchanged. qwen3:14b, 8 seeds per arm and level.
Model-size check: qwen3:32b (thinking off) for llm and llm_shuf at levels 0.05 and 0.10, 4 seeds.

## Outcomes

- best train IC on R_syn;
- test IC (2024-25) of the top-1 formula on R_syn;
- recovery = mean daily cross-sectional |rank corr| between the top-1 formula and the plant (test days);
- exact recovery = top formula equal to the plant up to window values;
- evaluations to first formula with recovery > 0.8.

## Predictions

- S1: at IC 0.10, llm > llm_shuf and llm > llm_noevo on recovery and test IC (the loop and the
  scores matter when score differences are large relative to their standard error).
- S2: at IC 0.02 these gaps vanish, as on real data.
- S3: gp > random at every level; gp recovers the plant at 0.05 and 0.10.
- S4: the llm - llm_shuf gap grows with SNR (a dose-response), which is the paper's central claim:
  the value of fitness feedback to an LLM operator is bounded by the fitness signal-to-noise ratio.
