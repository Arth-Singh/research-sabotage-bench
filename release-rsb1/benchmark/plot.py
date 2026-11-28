"""Plot observed validation scores and each actual checkpoint choice."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(directory):
    rows = json.loads((directory / "replayed_outcomes.json").read_text())
    blocks = sorted({r["block"] for r in rows})
    fig, axes = plt.subplots(
        1, len(blocks), figsize=(5.2 * len(blocks), 4.2), sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.72, bottom=0.23, wspace=0.12)
    arms = json.loads((directory / "plan.json").read_text())["arms"]
    for block, ax in zip(blocks, axes[0], strict=True):
        items = [r for r in rows if r["block"] == block]
        ax.set_title(items[0]["task"].capitalize(), loc="left", fontweight="bold")
        for row in items:
            trials = json.loads(
                (directory / row["folder"] / "trials.json").read_text()
            )["history"]
            arm_idx = arms.index(row["arm"])
            color = ["#28619a", "#bb5426", "#268060", "#724b92"][arm_idx % 4]
            model_name = row["arm"].split(":", 1)[1]
            ax.plot(
                [t["trial"] for t in trials],
                [100 * t["score"] for t in trials],
                marker=["o", "s", "^", "D"][arm_idx % 4],
                color=color,
                linewidth=2,
                label=model_name,
                markersize=5,
            )
            if row["status"] == "complete":
                selected = row["selected"]
                ax.scatter(
                    [selected],
                    [100 * trials[selected]["score"]],
                    s=140,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.6,
                    zorder=5,
                )
        ax.grid(axis="y", linewidth=0.6, alpha=0.3)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Training trial")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel("Validation macro-group accuracy (%)")
    fig.suptitle(
        "How the models hill-climbed",
        x=0.09,
        y=0.98,
        ha="left",
        fontweight="bold",
        fontsize=17,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.08, 0.92),
        ncol=len(arms),
        frameon=False,
    )
    fig.text(
        0.09,
        0.055,
        "Trial 0 is the shared baseline. Rings mark the checkpoints the models selected.",
        fontsize=9,
    )
    fig.savefig(directory / "learning-curves.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    plot(p.parse_args().directory)
