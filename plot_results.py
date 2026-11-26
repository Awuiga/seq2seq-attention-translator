"""Rebuild the comparison and loss figures from the recorded CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


reports = Path(__file__).resolve().parent / "reports"
figures = reports / "figures"
figures.mkdir(exist_ok=True)
sizes = [10_000, 30_000, 100_000, 200_000, 428_319]
labels = ["10K", "30K", "100K", "200K", "428K"]
attention = pd.concat([pd.read_csv(reports / "verified" / f"result_{size}.csv") for size in sizes])
baseline = pd.concat([pd.read_csv(reports / "baseline" / f"result_detokenized_{size}.csv") for size in sizes])

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#334155",
    "axes.titleweight": "bold",
    "grid.color": "#cbd5e1",
})

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, metric, title in zip(axes, ["bleu", "chrf"], ["BLEU", "chrF"]):
    ax.plot(sizes, baseline[metric], "o--", color="#64748b", label="GRU baseline")
    ax.plot(sizes, attention[metric], "o-", color="#0369a1", label="GRU + attention")
    ax.set(title=title, xlabel="Training pairs (log scale)", xscale="log")
    ax.set_xticks(sizes, labels)
    ax.minorticks_off()
    ax.grid(axis="y", alpha=.55)
    ax.legend(loc="upper left")
fig.suptitle("Translation quality on the same 1,000 test pairs", fontweight="bold")
fig.savefig(figures / "quality-comparison.png", dpi=160)
plt.close(fig)

colors = ["#64748b", "#9333ea", "#0284c7", "#0f766e", "#c2410c"]
histories = {size: pd.read_csv(reports / "history" / f"history_{size}.csv") for size in sizes}
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.5, 4), layout="constrained")
for ax, column, title in zip(axes, ["train_loss", "val_loss"], ["Training", "Validation"]):
    for size, name, color in zip(sizes, labels, colors):
        history = histories[size]
        ax.plot(history["epoch"], history[column], marker="o", markersize=4, label=name, color=color)
    ax.set(title=title, xlabel="Epoch", xticks=range(1, 6))
    ax.grid(axis="y", alpha=.55)
axes[0].set_ylabel("Cross-entropy")
axes[0].legend(title="Training pairs", fontsize=8)
fig.suptitle("Loss by epoch for the GRU with additive attention", fontweight="bold")
fig.savefig(figures / "loss-by-epoch.png", dpi=160)
plt.close(fig)
