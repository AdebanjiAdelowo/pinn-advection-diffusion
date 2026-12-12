# Extra seeds for the DeepXDE comparison: protocol

Written and committed before any of these runs was started (12 December 2026).

## Question

With five seeds per implementation, DeepXDE trains formulation B to a lower error than this repository's implementation. Adding DeepXDE's Glorot initialisation and its PDE evaluation at the initial and boundary points ("B + both") closes about half of the gap on a log scale ([CLASSICAL_AND_DEEPXDE_COMPARISON.md](CLASSICAL_AND_DEEPXDE_COMPARISON.md), section 4). Is the remaining gap sampling variation over five seeds, or a difference between the implementations that has not been identified?

## Runs

- Fifteen new seeds, 4 to 18, for each of four configurations: base B, B + Glorot, B + both, DeepXDE B. 60 runs.
- 15 000 iterations, CPU, same code, network, optimiser, schedule, point counts and unit loss weights as the existing runs. No tuning, no seed replaced or dropped.
- "B + PDE at IC/BC points" alone is not repeated: it had a small effect and does not bear on the question.
- Estimated cost: 60 runs of about 3 minutes, run one at a time.

## Analysis

Script: `analyze_seeds.py`. Outcome: the log of the relative L2 error of u.

1. **Primary:** B + both against DeepXDE, new seeds only (4 to 18), because the first five seeds suggested the question. Ratio of geometric means with a 95 % Welch confidence interval. Seeds are not paired across implementations.
2. Secondary: the same for B + Glorot and for base B against DeepXDE, all 20 seeds pooled, and B + Glorot and B + both against base B, which are paired by seed. A Mann-Whitney test is reported beside each unpaired comparison. Secondary intervals are not corrected for multiple comparisons.

## How the primary result will be read

- The interval excludes 1: the gap is not sampling variation over five seeds; an unidentified implementation difference remains.
- The interval includes 1: no remaining difference is detected. This is not proof that there is none; the interval gives the size of difference still compatible with the data.

The spread of the first five seeds gives an expected standard error of about 0.18 on the log ratio, against an observed leftover gap of about 0.59 (a factor of 1.8), so a gap of that size should be detected.
