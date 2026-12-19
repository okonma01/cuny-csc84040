# DDPG results

**19 of 37 runs reached the reliability target** of >= 8/10 clean laps at two consecutive checks. `parallel-19` reached it first at 70,466 steps. Of the two road baselines extended to one million steps, only `parallel-24` qualified.

[Evaluation CSV for the eight reported runs](evaluations.csv). [Evaluation code](../src/evaluate.py)

## Master table

Checks exclude step zero and incomplete evaluations. Target step marks the second qualifying check. Streaks list consecutive ≥8/10 checks, consecutive perfect checks and consecutive clean attempts within one check. A ≥ step count is a lower bound.

| Run | DDPG | Track | Warmup / repeat | Budget | Actual steps | OU decay | Replay / batch | Hidden widths | Policy delay | Grad clip | Layer norm | Brake rule | LR / τ | Checks | ≥8/10 | 10/10 | Best / last | Streaks | Target step | Fastest lap (s) / last median reward |
|---|---|---|---|---:|---:|---:|---|---|---:|---:|---|---:|---|---:|---:|---:|---|---|---:|---|
| `manual-01` | Paper | Forza | 100k / 4 | 1M | 1,000,001 | 1M | 1M / 64 | 400×300 | 1 | — | — | — | Std | 100 | 0 | 0 | 0 / 0 | 0 / 0 / 0 | — | — / −9.09 |
| `manual-02` | Repo | A Speedway | 20k / 2 | 100k | 100,000 | 100k | 1M / 256 | 64×64 | 2 | — | — | — | Std | 10 | 0 | 0 | 0 / 0 | 0 / 0 / 0 | — | — / 273.61 |
| `manual-03` | Repo | A Speedway | 20k / 2 | 100k | 100,000 | 100k | 1M / 256 | 64×64 | 1 | — | — | — | Std | 10 | 0 | 0 | 6 / 0 | 0 / 0 / 3 | — | 38.98 / 573.79 |
| `manual-04` | Repo | A Speedway | 20k / 2 | 100k | Unknown | 100k | 1M / 256 | 64×64 | 1 | — | — | — | Std | 0 | 0 | 0 | — | — | — | — |
| `manual-05` | Repo | A Speedway | 20k / 2 | 100k | 100,001 | 100k | 40k / 256 | 64×64 | 1 | — | — | — | Std | 10 | 0 | 0 | 3 / 0 | 0 / 0 / 1 | — | 37.65 / 477.62 |
| `manual-paper-01` | Paper | A Speedway | 20k / 2 | 300k | 300,001 | 100k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 0 | 0 | 0 / 0 | 0 / 0 / 0 | — | — / −9.99 |
| `manual-repo-01` | Repo | G Track 1 | 20k / 2 | 300k | 300,000 | 200k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 0 | 0 | 3 / 0 | 0 / 0 / 2 | — | 57.19 / 681.06 |
| `manual-repo-02` | Repo | G Track 1 | 20k / 2 | 300k | 300,000 | 100k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 0 | 0 | 1 / 0 | 0 / 0 / 1 | — | 56.64 / 399.04 |
| `parallel-01` | Repo | A Speedway | 20k / 2 | 300k → 400k | 400,000 | 300k | 100k / 256 | 256×256 | 1 | — | — | — | Std | 40 | 4 | 2 | 10 / 0 | 1 / 1 / 10 | — | 36.40 / 226.13 |
| `parallel-02` | Repo | A Speedway | 20k / 2 | 300k | ≥50,437 | 300k | 100k / 256 | 256×256 | 1 | — | — | — | Std | 5 | 0 | 0 | 0 / 0 | 0 / 0 / 0 | — | — / 29.56 |
| `parallel-03` | Repo | A Speedway | 20k / 2 | 300k | 300,000 | 300k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 10 | 5 | 10 / 10 | 4 / 2 / 10 | 71,815 | 35.69 / 1,275.25 |
| `parallel-04` | Repo | A Speedway | 20k / 2 | 500k | 500,000 | 500k | 50k / 256 | 256×256 | 1 | — | — | — | Std | 50 | 4 | 3 | 10 / 0 | 1 / 1 / 10 | — | 36.12 / −4.30 |
| `parallel-05` | Repo | A Speedway | 20k / 2 | 500k | ≥100,008 | 500k | 50k / 256 | 256×256 | 1 | — | — | 10% | Std | 10 | 0 | 0 | 0 / 0 | 0 / 0 / 0 | — | — / −2.26 |
| `parallel-06` | Repo | A Speedway | 20k / 2 | 500k | ≥280,716 | 500k | 25k / 256 | 256×256 | 1 | — | — | — | Std | 28 | 3 | 1 | 10 / 2 | 1 / 1 / 10 | — | 37.21 / 8.62 |
| `parallel-07` | Repo | A Speedway | 20k / 2 | 500k | 500,000 | 500k | 25k / 256 | 256×256 | 1 | — | — | 10% | Std | 50 | 3 | 0 | 8 / 8 | 1 / 0 / 8 | — | 36.76 / 1,237.56 |
| `parallel-08` | Repo | A Speedway† | 20k / 2 | 300k | 300,001 | 300k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 3 | 2 | 10 / 0 | 1 / 1 / 10 | — | 37.57 / 293.04 |
| `parallel-09` | Repo | A Speedway† | 20k / 2 | 300k | 300,000 | 300k | 40k / 256 | 256×256 | 1 | — | — | 10% | Std | 30 | 4 | 2 | 10 / 1 | 1 / 1 / 10 | — | 38.86 / 246.88 |
| `parallel-10` | Repo | A Speedway | 20k / 2 | 300k | 300,000 | 100k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 10 | 8 | 10 / 6 | 5 / 4 / 10 | 180,397 | 35.66 / 1,251.76 |
| `parallel-11` | Repo | A Speedway | 20k / 2 | 300k | 300,000 | 50k | 40k / 256 | 256×256 | 1 | — | — | — | Std | 30 | 6 | 4 | 10 / 0 | 3 / 2 / 10 | 240,287 | 36.94 / 871.90 |
| `parallel-12` | Repo | A Speedway | 20k / 2 | 300k | 300,000 | 100k | 40k / 256 | 256×256 | 1 | — | — | — | Tuned | 30 | 7 | 5 | 10 / 6 | 3 / 3 / 10 | 171,542 | 35.69 / 1,290.69 |
| `parallel-13` | Repo | A Speedway | 20k / 2 | 300k | 300,000 | 50k | 40k / 256 | 256×256 | 1 | — | — | — | Tuned | 30 | 13 | 6 | 10 / 8 | 4 / 1 / 10 | 101,082 | 35.76 / 1,254.82 |
| `parallel-14` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | — | — | — | Std | 40 | 9 | 6 | 10 / 10 | 3 / 2 / 10 | 221,811 | 36.09 / 1,298.61 |
| `parallel-15` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | 1 | — | — | Std | 40 | 13 | 8 | 10 / 10 | 4 / 3 / 10 | 180,843 | 35.75 / 1,244.63 |
| `parallel-16` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | 2 | — | — | Std | 40 | 17 | 13 | 10 / 10 | 6 / 4 / 10 | 131,424 | 35.74 / 1,283.05 |
| `parallel-17` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | 3 | — | — | Std | 40 | 16 | 9 | 10 / 9 | 5 / 3 / 10 | 181,087 | 35.66 / 1,287.02 |
| `parallel-18` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | 4 | — | — | Std | 40 | 14 | 7 | 10 / 1 | 5 / 3 / 10 | 210,626 | 35.43 / 897.98 |
| `parallel-19` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 1 | 5 | — | — | Std | 40 | 11 | 5 | 10 / 3 | 3 / 3 / 10 | 70,466 | 35.42 / 948.62 |
| `parallel-20` | Repo | A Speedway | 20k / 2 | 400k | 400,001 | 150k | 1M / 256 | 256×256 | 2 | 2 | — | — | Std | 40 | 13 | 8 | 10 / 0 | 4 / 4 / 10 | 130,772 | 35.83 / 23.74 |
| `parallel-21` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 2 | 3 | — | — | Std | 40 | 17 | 16 | 10 / 10 | 6 / 6 / 10 | 260,284 | 35.80 / 1,280.41 |
| `parallel-22` | Repo | A Speedway | 20k / 2 | 400k | 400,001 | 150k | 1M / 256 | 256×256 | 2 | 3 | On | — | Std | 40 | 9 | 4 | 10 / 9 | 3 / 3 / 10 | 140,612 | 36.32 / 1,261.86 |
| `parallel-23` | Repo | A Speedway | 20k / 2 | 400k | 400,000 | 150k | 1M / 256 | 256×256 | 2 | 2 | On | — | Std | 40 | 13 | 8 | 10 / 5 | 4 / 2 / 10 | 151,314 | 36.01 / 781.76 |
| `parallel-24` | Repo | G Track 1 | 20k / 2 | 500k → 1M | 1,000,001 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 0% | Std | 100 | 4 | 1 | 10 / 1 | 3 / 1 / 11 | 881,427 | 48.47 / 844.75 |
| `parallel-25` | Repo | G Track 2 | 20k / 2 | 500k → 1M | 1,000,001 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 0% | Std | 100 | 4 | 2 | 10 / 0 | 1 / 1 / 13 | — | 66.17 / 540.25 |
| `parallel-26` | Repo | G Track 1 | 20k / 2 | 500k → 1M | 1,000,001 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 10% | Std | 100 | 3 | 1 | 10 / 0 | 2 / 1 / 10 | 793,252 | 56.95 / 384.18 |
| `parallel-27` | Repo | G Track 2 | 20k / 2 | 500k → 1M | 1,000,000 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 10% | Std | 100 | 21 | 11 | 10 / 1 | 8 / 5 / 10 | 690,213 | 63.41 / 560.47 |
| `parallel-28` | Repo | G Track 1 | 20k / 2 | 500k → 1M | 1,000,000 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 25% | Std | 100 | 7 | 5 | 10 / 7 | 2 / 2 / 10 | 802,944 | 51.41 / 1,324.76 |
| `parallel-29` | Repo | G Track 2 | 20k / 2 | 500k → 1M | 1,000,000 | 250k | 1M / 256 | 256×256 | 2 | 3 | — | 25% | Std | 100 | 0 | 0 | 2 / 0 | 0 / 0 / 2 | — | 65.69 / 4.60 |

## Shared settings and exceptions

| Setting | Value |
|---|---|
| Training | CPU, seed 0, Adam, γ = 0.99 |
| Units | Online simulator steps for budgets and decay, transitions for warmup and replay |
| Std | Actor LR 0.0001, critic LR 0.001, τ = 0.001 |
| Tuned | Both LRs 0.0003, τ = 0.005 |
| Critic weight decay | Paper 0.01 on linear weights, Repo 0 |
| OU noise | θ = 0.15, σ = 0.2 |
| Observation noise | σ = 0.025 during training and evaluation, off during expert collection |
| Evaluation | Seeds 1000–1009 |
| Expert replay | Reserved except in `manual-01` through `manual-05` |
| † | Alternate A Speedway archive, online reward unverified |
