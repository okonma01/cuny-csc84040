"""Generate the main report figures from the checkpoint evaluation table."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MultipleLocator

results = Path(__file__).resolve().parents[1] / "results"
root = results / "generated"
root.mkdir(exist_ok=True)
with (results / "evaluations.csv").open() as source:
    rows = list(csv.DictReader(source))

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 200,
})

baseline_color = "#284864"
brake_color = "#007869"
high_brake_color = "#b94c1e"
threshold_color = "#777777"


def values(run, metric):
    return [float(row[metric]) for row in rows if row["run"] == run]


def plot_run(ax, run, metric, color, style, label=None, spread=False):
    steps = [step / 1000 for step in values(run, "steps")]

    if spread:
        ax.fill_between(
            steps, values(run, "q25"), values(run, "q75"),
            color=color, alpha=0.16, linewidth=0,
        )
    ax.plot(
        steps, values(run, metric), color=color, linestyle=style,
        linewidth=1.0, marker=".", markersize=2.8, label=label,
    )


def format_axis(ax, metric, lower=0, upper=1000, interval=200):
    ax.set_xlim(lower, upper)
    ax.xaxis.set_major_locator(MultipleLocator(interval))
    ax.grid(axis="y", color="#e2e2e2", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    if metric == "clean_laps":
        ax.set_ylim(-0.5, 10.6)
        ax.set_yticks([0, 4, 8, 10])
        ax.axhline(8, color=threshold_color, linestyle=":", linewidth=0.9)
        ax.set_ylabel("Clean laps / 10")
    else:
        ax.set_ylabel("Median return")


# A-Speedway uses a deliberately shorter training budget.
fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.7), sharex=True,
                         layout="constrained")

for ax, metric in zip(axes, ("clean_laps", "median_reward")):
    plot_run(ax, "manual-paper-01", metric, baseline_color, "--", "Paper settings")
    plot_run(ax, "parallel-21", metric, brake_color, "-", "Tuned baseline")
    format_axis(ax, metric, upper=400, interval=100)
axes[0].legend(loc="upper left", frameon=True, facecolor="white")
axes[1].set_xlabel("Online simulator steps (thousands)")
fig.savefig(root / "speedway_results.png")
plt.close(fig)

# One cell per evaluation. A two-tone scale separates scores below and above 8.
fig, axes = plt.subplots(2, 1, figsize=(6.65, 3.32), layout="constrained",
                         gridspec_kw={"hspace": 0.19})
palette = ListedColormap([
    "#eef1f4", "#e5e1d9", "#e7d3b5", "#edc796", "#edb777",
    "#e8a059", "#d78137", "#bd6024", "#4ba899", "#12776f", "#004540",
])
norm = BoundaryNorm([i - 0.5 for i in range(12)], palette.N)

for ax, track, ids in zip(axes, ("G-Track 1", "G-Track 2"), ((24, 26, 28), (25, 27, 29))):
    scores = [values(f"parallel-{i}", "clean_laps")[1:] for i in ids]
    grid = ax.imshow(scores, cmap=palette, norm=norm, aspect="auto",
                     interpolation="nearest", extent=(0.5, 100.5, 2.5, -0.5))
    ax.set_yticks([0, 1, 2], ["Baseline", "10%", "25%"])
    ax.set_xticks([1, *range(10, 101, 10)])
    ax.set_title(track, loc="left", weight="bold", pad=4)
    ax.axvline(50.5, color="#444444", linewidth=0.9)

    for boundary in (0.5, 1.5):
        ax.axhline(boundary, color="white", linewidth=2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
axes[-1].set_xlabel("Evaluation number")
legend = fig.colorbar(grid, ax=axes, orientation="horizontal", ticks=range(11),
                      shrink=0.68, aspect=42, pad=0.13)
legend.set_label("Clean laps out of ten attempts")
legend.outline.set_visible(False)
legend.ax.tick_params(length=0)
fig.savefig(root / "road_results.png", dpi=400)
plt.close(fig)

# Use the same time window and vertical scales on both tracks.
fig, axes = plt.subplots(2, 2, figsize=(6.65, 3.1), sharex=True, sharey="row",
                         layout="constrained")

for column, run in enumerate(("parallel-26", "parallel-27")):
    laps = values(run, "clean_laps")
    steps = [v / 1000 for v in values(run, "steps")]

    for i in range(1, len(laps)):
        if laps[i - 1] >= 8 and laps[i] >= 8:
            target = i
            break
    else:
        raise ValueError(f"{run} never reached the clean-lap target")

    for ax, metric in zip(axes[:, column], ("clean_laps", "median_reward")):
        plot_run(ax, run, metric, brake_color, "-", spread=metric == "median_reward")
        format_axis(ax, metric, lower=600, upper=1002, interval=100)
        ax.axvline(steps[target], color=high_brake_color, linewidth=1.1)

        if column:
            ax.set_ylabel("")
    axes[0, column].set_title(f"G-Track {column + 1}", loc="left", weight="bold")
axes[1, 0].set_ylim(-100, 2400)
fig.supxlabel("Online simulator steps (thousands)", fontsize=9)
fig.savefig(root / "track_comparison.png")
plt.close(fig)
