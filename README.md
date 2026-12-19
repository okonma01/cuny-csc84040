# Does Brake Exploration Help DDPG Learn to Race?

On G Track 1, both brake exploration settings reached the clean-lap target before the baseline. On G Track 2, only the 10% setting reached it. None of the six road policies scored eight clean laps at the final check. Each setting used one training seed.

## Implementation

The [DDPG policy](src/ddpg.py) controls steering, throttle and braking from 45 telemetry features. [Training](src/train.py) mixes expert demonstrations with online experience. The [six road runs](configs/brake_exp_ddpg.yaml) tested brake-event probabilities of 0%, 10% and 25% on each track.

## Experimental environment

Training ran on PyTorch in macOS, with TORCS running in a headless Linux container through a custom simulator bridge. The environment depends on a modified Gym wrapper and platform-specific infrastructure maintained separately from this repository.

## Results

The [evaluation](src/evaluate.py) target was at least eight clean laps in ten attempts at two consecutive post-start checks. The [CSV](results/evaluations.csv) contains 678 checks across eight runs. The [results summary](results/summary.md) covers all 37 experiments.

Regenerate the four evaluation plots without TORCS from the repository root using Python 3.11 or later.

```sh
python -m pip install "matplotlib>=3.7,<4"
python scripts/plot_results.py
python scripts/plot_checks.py
```

The scripts save PNGs in `results/generated/`.

## Expert demonstrations

Each track has 20,000 transitions from the Tita controller. [Download and inspect the archives](datasets/README.md) through CUNY OneDrive.

## Authorship and AI use

The DDPG implementation was adapted from [Raphael Senn’s torcsRL](https://github.com/raphaelsenn/torcsrl). The author designed and conducted the experiments, tuned the hyperparameters, and evaluated the resulting policies.

AI tools assisted with approximately 20% of the overall project, including work outside this repository. This included simulator integration, literature discovery, results verification, and preparation of the accompanying materials including this README, `datasets/README.md`, all files in `configs/`, and `results/summary.md`.

## References

- Lillicrap et al. [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971)
- Remonda et al. [Formula RL: Deep Reinforcement Learning for Autonomous Racing using Telemetry Data](https://arxiv.org/abs/2104.11106)
