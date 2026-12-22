# Results

Nam H. Le. drnamlabs.com

## Part 1. Real data (2026-12-20)

Design as pre-registered in DESIGN.md, run unchanged: 6 arms x 5 seeds x 1000 unique evaluations,
S&P 500 daily, T+0 target, reward = mean rank IC on train 2017-21, qwen3:14b local.
Files: results/table_runs.csv, table_formulas.csv, contrasts.csv, summary_by_arm.csv, fig_arms.png.

## Per-arm means (5 seeds, top-10 formulas by train IC)

| | random | gp | llm_noevo | llm | llm_shuf | llm_mask |
|---|---|---|---|---|---|---|
| best train IC | .0168 | **.0254** | .0152 | .0153 | .0191 | .0172 |
| test 2024-25 IC | -.0034 | **.0043** | .0011 | -.0027 | -.0012 | -.0040 |
| test residual IC (after 5 nearest Alpha101) | -.0029 | **.0041** | .0024 | -.0019 | -.0013 | -.0031 |
| fresh 2026 IC | .0009 | -.0008 | .0008 | .0007 | .0030 | -.0001 |
| max corr with Alpha101 | .49 | **.83** | .63 | .65 | .68 | .49 |
| exact recall of a corpus formula (proposed) | .3% | .1% | .1% | 0 | 0 | 0 |
| train-minus-test shrink | .014 | .019 | **.011** | .018 | .020 | .021 |
| wall-clock per run (s) | 360 | 392 | 5367 | 4159 | 4078 | 9224 |
| LLM calls per run | 0 | 0 | 598 | 351 | 315 | 1082 |

Formulas with |t| > 2 out of sample: test 0 of 300 except 1 (llm_mask); fresh 2026: 3 of 50 in llm_noevo, 0 elsewhere.

## Answers to the three questions

1. **Selection.** With blind variation, selection is everything (gp vs random: train +.0086, test +.0077, d = 4.1).
   With the LLM operator the evolutionary loop added **nothing** on train (llm .0153 vs llm_noevo .0152, d = 0.06)
   and **hurt** test (-.0038, d = -2.0, MW p = .008) by overfitting more (shrink .018 vs .011, d = 5.8).
2. **Score feedback inside the operator.** None used. llm vs llm_shuf: no difference on any outcome; shuffled
   scores are nominally better on train (.0191 vs .0153). P1 confirmed: the operator does not read the scores.
3. **Names / recall.** Hiding every operator and field name changed no IC outcome (all |d| < 0.6, p > .3).
   Exact recall of published formulas is ~0 in every arm. The name prior shows only as style: named LLM arms
   write Alpha101-like formulas (corr .63-.68 vs .49 masked/random). P2 not supported.

What the LLM prior does buy: `llm_noevo` beats `random` on test (+.0045, d = 6.0; residual +.0052, d = 8.4)
mainly by overfitting less. It acts as a regulariser, not a source of signal, and the edge is gone in 2026.

GP's test lead is reversal: its winners sit at corr .83 with A101_033 (intraday reversal) and A101_025, and
the lead vanishes in 2026 (-.0008). In 2026 no arm is distinguishable from zero or from any other arm.

## Predictions

- P1 llm ≈ llm_shuf: **confirmed**.
- P2 llm > llm_mask, gap shrinking in 2026, more recall: **not supported** (no gap at all; no recall).
- P3 llm_noevo < llm, llm_noevo > random: **half**. The prior beats random; the loop does not beat no loop.
- P4 gp ≈ llm at equal evals, llm costlier: **gp better on train and test 2024-25, equal in 2026**; llm 10-25x wall-clock.

## Limits

5 seeds; 1000 evals; one small model (14B, no thinking), so a frontier model may use feedback; signal is very
weak on this target (best IC ~.02), so the winner's curse dominates every arm (see the companion note on the winner's curse);
vwap = typical price; current-constituent universe. The llm_mask s1 run needed 3309 calls (masked windows
and duplicates), so masking also costs proposals.

## Part 2. Planted signal (DESIGN_SNR.md)

The sweep stopped early by choice; seeds per cell (qwen3:14b): 8 at IC 0.10; 2 to 4 for the LLM arms at 0.02 and
0.05; 8 for gp and random everywhere. qwen3:32b: 4 seeds, llm and llm_shuf, at 0.05 and 0.10.
Files: results_snr/table_runs.csv, contrasts.csv, dose_response.csv, summary.csv, fig_snr.png.
Recovery = mean daily |rank corr| between the best formula and the plant on test days (1 = the plant itself).

| plant IC | outcome | llm | llm_shuf | llm_noevo | gp | random |
|---|---|---|---|---|---|---|
| 0.02 | test IC of best | .0056 | .0023 | .0024 | .0021 | -.0006 |
| 0.02 | recovery | .20 | .06 | .06 | .07 | .07 |
| 0.05 | test IC of best | .0139 | .0196 | .0132 | .0027 | -.0005 |
| 0.05 | recovery | .32 | .37 | .29 | .07 | .07 |
| 0.10 | test IC of best | **.0712** | .0654 | .0435 | .0292 | .0199 |
| 0.10 | recovery | **.68** | .63 | .42 | .26 | .21 |
| 0.10 | runs with recovery > .8 | 2/8 | 2/8 | 0/8 | 0/8 | 0/8 |

Plant test IC: .0228 / .0536 / .1049.

Contrasts at plant IC 0.10 (8 vs 8 seeds, test IC of best formula):
- selection loop, LLM (llm vs llm_noevo): +.028, 95% CI [.017, .040], d = 2.1, MW p = .001;
- LLM vs blind operator (llm vs gp): +.042, CI [.031, .055], d = 3.2, p < .001;
- LLM prior without loop (llm_noevo vs random): +.024, CI [.012, .035], d = 1.9, p = .005;
- score feedback (llm vs llm_shuf): +.006, CI [-.010, .024], d = 0.3, p = .65;
- blind selection (gp vs random): +.009, CI [-.002, .021], d = 0.7, p = .38.

Dose-response of the score-feedback gap (llm minus llm_shuf, highest minus lowest level), bootstrap 95% CI:
recovery [-.39, .17], test IC [-.015, .020], train IC [-.010, .024]: no growth with signal strength.

32B check: at 0.05, llm_32B vs llm_shuf_32B test IC .0235 vs .0056 (d = 1.7, MW p = .06, 4 vs 4) and recovery
.43 vs .13; at 0.10, .0498 vs .0342 (d = 0.5, p = .49), and 32B was below 14B (.0498 vs .0712, MW p = .57).
A hint that the larger model reads the scores at moderate signal, not a finding.

### Predictions

- S1 (llm > llm_shuf and llm > llm_noevo at 0.10): **half**. The loop beats best-of-N; scores do not matter.
- S2 (gaps vanish at 0.02): **confirmed**.
- S3 (gp > random everywhere, gp recovers the plant at 0.05 and 0.10): **not supported**. At 1000 evaluations
  GP is indistinguishable from random sampling and never recovers the plant.
- S4 (the llm - llm_shuf gap grows with signal strength): **not supported** for qwen3:14b.

### Reading

The value of the LLM operator is a proposal distribution: its prior puts mass on formulas built from the
right ingredients (ranges, volume changes, rolling correlations), and selection does the rest. The loop's
benefit appears only when the fitness signal is strong (plant IC 0.10); on the real target, where the best
formulas sit at IC about .02, the loop adds nothing over best-of-N and overfits more. At no strength does the
14B model's use of the shown scores make a measurable difference.

Runs: part of the sweep ran on a local GPU, the rest on a cluster (UVM VACC, H200), same model tag and
prompts; seeds are replicates, not paired across machines.
