# Tita expert transitions

Download from [CUNY OneDrive](https://cuny907-my.sharepoint.com/:f:/g/personal/daniel_okonma15_login_cuny_edu/IgAAAPLOct22TpLcGjzca__HAa6HtwGHIvJGaLsSkjbp1Kg?e=G0rDmt) to `datasets/expert/`. Each archive contains 20,000 transitions. Plotting requires only the [CSV](../results/evaluations.csv).

| Archive | Runs |
|---|---|
| `a-speedway-unclipped-repeat2-seed0.npz` | manual-paper-01, parallel-21 |
| `g-track-1-repeat2-seed0.npz` | parallel-24, 26, 28 |
| `g-track-2-repeat2-seed0.npz` | parallel-25, 27, 29 |

```python
import numpy as np

with np.load("datasets/expert/g-track-1-repeat2-seed0.npz") as data:
    print(data["obs"][0], data["actions"][0])
```
