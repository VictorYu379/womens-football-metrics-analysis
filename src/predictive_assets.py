import itertools
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "paper"
DATA = ROOT / "evidence"
FIGURES = VERSION / "figures"
TABLES = VERSION / "tables"
WORK = ROOT / "temp"
MODELS = {"A": "M-1.59M", "B": "M-3.09M", "C": "M-4.58M", "D": "W-1.59M",
          "C_adapter": "M-4.58M + Beta", "C_continued": "M-4.58M + continued training"}
COLORS = {"intercept": "#6F2DBD", "logistic": "#E69F00", "beta": "#008837",
          "context": "#C2185B", "continued_match": "#0072B2", "women": "#D55E00"}
MARKERS = {"intercept": "s", "logistic": "o", "beta": "^",
           "context": "D", "continued_match": "o"}
METHODS = {"intercept": "Intercept", "logistic": "Logistic", "beta": "Beta",
           "context": "Action-context", "continued_match": "Continued training"}
POSITIONS = {"Attacking Midfield": "Attacking midfield", "Center Back": "Centre-back",
             "Central Midfield": "Central midfield", "Defensive Midfield": "Defensive midfield",
             "Forward": "Forward", "Fullback / Wing Back": "Fullback / wing-back",
             "Wide Midfielder / Winger": "Wide midfielder / winger"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": .04})


def frame(name):
    return pd.read_csv(DATA / f"{name}.csv")


def save_figure(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf")
    figure.savefig(WORK / f"{name}.png", dpi=160)
    plt.close(figure)


def table(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n", encoding="utf-8")


def learning_curves(overview):
    curves = frame("learning_curves")
    women = frame("women_learning_curve")
    direct = frame("metrics_used").query('method == "direct"').set_index(["source", "target"])
    figure = plt.figure(figsize=(7.1, 8.2), layout="constrained")
    panels = figure.subfigures(3, 1)
    for row, source in enumerate(("A", "B", "C")):
        axes = panels[row].subplots(1, 2, sharex=True)
        for column, target in enumerate(("scores", "concedes")):
            axis = axes[column]
            for method in METHODS:
                selected = curves.loc[curves.source.eq(source) & curves.target.eq(target) & curves.method.eq(method)].sort_values("budget")
                axis.plot(selected.budget, selected.mean_loss * 1000, marker=MARKERS[method], markersize=3, linewidth=1.4, color=COLORS[method])
                axis.fill_between(selected.budget, (selected.mean_loss-selected.sd_loss)*1000,
                                  (selected.mean_loss+selected.sd_loss)*1000, color=COLORS[method], alpha=.10)
            axis.axhline(direct.loc[(source, target), "log_loss"] * 1000, linestyle="--", color="#333333", linewidth=1)
            if overview:
                selected = women.loc[women.target.eq(target)].sort_values("budget")
                axis.plot(selected.budget, selected.mean_loss * 1000, color=COLORS["women"], marker="o", markersize=3, linewidth=1.6)
                axis.fill_between(selected.budget, (selected.mean_loss-selected.sd_loss)*1000,
                                  (selected.mean_loss+selected.sd_loss)*1000, color=COLORS["women"], alpha=.14)
                axis.set_ylim((34.1, 43.8) if target == "scores" else (8.35, 10.25))
            else:
                axis.axhline(direct.loc[("D", target), "log_loss"] * 1000, linestyle=":", color=COLORS["women"], linewidth=1.1)
            if not overview:
                axis.yaxis.set_major_locator(MultipleLocator(.1 if target == "scores" else .02))
            axis.set_title(f'{MODELS[source]} | {"scoring" if target == "scores" else "conceding"}', loc="left")
            axis.set_ylabel(r"Test log loss $\times 10^3$")
            axis.set_xticks([50, 150, 250, 350, 450, 540])
            axis.grid(alpha=.18)
            axis.ticklabel_format(axis="y", useOffset=False)
            if not overview:
                axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if target == "scores" else "%.2f"))
            if row == 2:
                axis.set_xlabel("Women's training data (in matches)")
            else:
                axis.tick_params(axis="x", labelbottom=False)
        handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], markersize=3, linewidth=1.4,
                          label=f"{MODELS[source]} + {METHODS[method]}") for method in METHODS]
        handles += [Line2D([], [], color="#333333", linestyle="--", label=MODELS[source]),
                    Line2D([], [], color=COLORS["women"], linestyle="-" if overview else ":",
                           label="W-1.59M learning curve" if overview else "W-1.59M")]
        panels[row].legend(handles=handles, loc="outside lower center", ncol=3,
                           columnspacing=1.2, handletextpad=.5, frameon=False)
    save_figure(figure, "learning_overview" if overview else "learning_detail")


def women_budget():
    curves = frame("learning_curves_common")
    women = frame("women_learning_curve")
    direct = frame("metrics_used").query('method == "direct"').set_index(["source", "target"])
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), layout="constrained")
    for axis, target in zip(axes, ("scores", "concedes")):
        for method in ("beta", "continued_match"):
            selected = curves.loc[curves.source.eq("C") & curves.target.eq(target) & curves.method.eq(method)].sort_values("budget")
            axis.plot(selected.budget, selected.mean_loss * 1000, marker=MARKERS[method], markersize=3,
                      linewidth=1.4, color=COLORS[method])
            axis.fill_between(selected.budget, (selected.mean_loss - selected.sd_loss) * 1000,
                              (selected.mean_loss + selected.sd_loss) * 1000,
                              color=COLORS[method], alpha=.12)
        selected = women.loc[women.target.eq(target)].sort_values("budget")
        axis.plot(selected.budget, selected.mean_loss * 1000, marker="o", markersize=3,
                  linewidth=1.5, color=COLORS["women"])
        axis.fill_between(selected.budget, (selected.mean_loss - selected.sd_loss) * 1000,
                          (selected.mean_loss + selected.sd_loss) * 1000,
                          color=COLORS["women"], alpha=.14)
        axis.axhline(direct.loc[("C", target), "log_loss"] * 1000, linestyle="--",
                     color="#333333", linewidth=1)
        axis.set_title("Scoring" if target == "scores" else "Conceding", loc="left")
        axis.set(xlabel="Women's training data (in matches)", ylabel=r"Test log loss $\times 10^3$",
                 ylim=(34.1, 39.0) if target == "scores" else (8.35, 10.25))
        axis.set_xticks([50, 150, 250, 350, 450, 540])
        axis.grid(alpha=.18)
        axis.ticklabel_format(axis="y", useOffset=False)
    handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], markersize=3, linewidth=1.4,
                      label=f"M-4.58M + {METHODS[method]}") for method in ("beta", "continued_match")]
    handles.extend([Line2D([], [], color=COLORS["women"], marker="o", markersize=3,
                           label="W-1.59M learning curve"),
                    Line2D([], [], color="#333333", linestyle="--", label="M-4.58M")])
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save_figure(figure, "women_budget")
