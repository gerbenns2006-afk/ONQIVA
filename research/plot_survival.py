"""Draw the README figure from the same cohort as the NHANES rebuild."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from matplotlib.ticker import PercentFormatter

from rebuild_nhanes_model import load_cohort

OUTPUT = Path(__file__).with_name("survival.svg")


def main() -> None:
    cohort = load_cohort()
    # Stop before the sparse tail. The model still uses the full follow-up.
    ticks = range(0, 31, 6)
    groups = [
        (False, "≥20 ng/mL", "#046958", "-"),
        (True, "<20 ng/mL", "#ab4628", "--"),
    ]
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "onqiva",
                         "font.family": "DejaVu Sans", "font.size": 11})
    ink, muted = "#173933", "#47635d"
    fig = plt.figure(figsize=(11.8, 6.2), facecolor="#f7faf7")
    ax = fig.add_axes([0.185, 0.355, 0.748, 0.422], facecolor="none")
    fig.text(.045, .915, "Survival by baseline vitamin D level", fontsize=20,
             weight="bold", color=ink)
    fig.text(.045, .853, "Unadjusted Kaplan–Meier estimates  ·  Shading shows "
             "pointwise 95% confidence intervals", color=muted)
    for i, (low, label, color, style) in enumerate(groups):
        group = cohort.loc[cohort["low_vitamin_d"] == low]
        times = group["PERMTH_EXM"]
        km = KaplanMeierFitter().fit(times, group["MORTSTAT"])
        curve = km.survival_function_.iloc[:, 0]
        ci = km.confidence_interval_
        ax.step(curve.index, curve, where="post", color=color, linewidth=2.4,
                linestyle=style, label=label)
        ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], step="post",
                        color=color, alpha=.11, linewidth=0)
        row = .107 - .054 * i
        fig.text(.045, row, label, color=color, weight="bold")
        for t in ticks:
            # Participants still under observation immediately before month t.
            fig.text(.185 + .748 * t / 30, row, str((times >= t).sum()),
                     ha="center", color=color, weight="bold")
    ax.set(xticks=list(ticks), xlim=(0, 30), ylim=(.70, 1.01),
           yticks=[.70, .80, .90, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#cedcd6", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0, pad=7)
    ax.legend(loc="lower left", frameon=False, labelcolor=ink, ncol=2)
    ax.set_xlabel("Months since examination", color=muted, labelpad=7)
    fig.text(.045, .175, "Participants at risk", weight="bold", color=ink)
    fig.savefig(OUTPUT, metadata={"Date": None})
    plt.close(fig)
    # Keep the generated SVG free of trailing spaces in diffs.
    lines = OUTPUT.read_text(encoding="utf-8").splitlines()
    OUTPUT.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
