import csv
from pathlib import Path

import matplotlib.pyplot as plt

results = Path(__file__).resolve().parents[1] / "results"
root = results / "generated"
root.mkdir(exist_ok=True)

baseline = "#284864"
low_brake = "#007869"
high_brake = "#b94c1e"
runs = [
    ("manual-paper-01", "A-Speedway*\nPaper", baseline),
    ("parallel-21", "A-Speedway*\nRun 21", baseline),
    ("parallel-24", "G1, baseline", baseline),
    ("parallel-26", "G1, 10%", low_brake),
    ("parallel-28", "G1, 25%", high_brake),
    ("parallel-25", "G2, baseline", baseline),
    ("parallel-27", "G2, 10%", low_brake),
    ("parallel-29", "G2, 25%", high_brake),
]

with (results / "evaluations.csv").open() as source:
    rows = list(csv.DictReader(source))

fig, axes = plt.subplots(len(runs), 2, figsize=(7, 8.6), layout="constrained")

for (run, label, color), (laps, returns) in zip(runs, axes):
    data = [row for row in rows if row["run"] == run]
    steps = [float(row["steps"]) / 1000 for row in data]
    lower = [float(row["q25"]) for row in data]
    upper = [float(row["q75"]) for row in data]

    laps.set_ylabel(label, fontsize=8)
    laps.axhline(8, color="0.4", ls="--", lw=0.65)
    laps.set(yticks=[0, 4, 8, 10], ylim=(-0.6, 10.6))
    returns.fill_between(steps, lower, upper, color=color, alpha=0.2)

    for ax, key in ((laps, "clean_laps"), (returns, "median_reward")):
        values = [float(row[key]) for row in data]
        ax.plot(steps, values, ".-", ms=2.7, lw=0.7, color=color)
        ax.set_xlim(0, 1000)

        # Road runs were extended after 500,000 steps.
        if steps[-1] > 500:
            ax.axvline(500, color="0.55", ls=":", lw=0.8)

        ax.tick_params(labelsize=7, length=2)
        ax.spines[["top", "right"]].set_visible(False)

axes[0, 0].set_title("Clean laps out of ten", fontsize=9)
axes[0, 1].set_title("Median return and interquartile range", fontsize=9)
fig.supxlabel("Online simulator steps (thousands)", fontsize=9)
fig.savefig(root / "checks.png")
plt.close(fig)
