"""Draws the figure mechanism from paper/data/runs.csv.

Usage:  python paper/figs/make_figure.py      -> paper/figs/mechanism.{pdf,png}
(a) share of runs in which every private fact is stated word for word, by generation;
(b) per-agent accuracy, over all runs and over the runs where every fact was stated, against one agent given every fact;
(c) redundancy dial: accuracy when each private fact is held by 1-4 of the 4 agents.
Points are means over questions (each question averaged over its seeds); bars are standard errors over questions.
Needs matplotlib and pandas.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE.parent / "data" / "runs.csv")
BASE = "qwen3.5-4b"
GRAY = "#6b7280"
C = ["#0072B2", "#E69F00", "#009E73"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42})
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.25, 6.25 * 0.34), constrained_layout=True)


def ms(df: pd.DataFrame, col: str) -> tuple:
    s = df.groupby("question")[col].mean()
    return s.mean(), s.std(ddof=1) / math.sqrt(len(s))


def chain(model: str) -> pd.DataFrame:
    return D[(D.source == "chain") & (D.model == model) & (D.benchmark == "hiddenbench")]


def line(ax, xs, pts, **kw):
    ax.errorbar(xs, [p[0] for p in pts], yerr=[p[1] for p in pts], capsize=1.5, elinewidth=0.8, ms=3.2, **kw)


for i in (0, 1):
    off = (i - 0.5) * 0.08
    dfs = [chain(BASE)] + [chain(f"{BASE}-g{g}-l{i}") for g in range(1, 5)]
    xs = [g + off for g in range(5)]
    line(ax1, xs, [ms(d, "all_stated") for d in dfs], color=C[i], lw=1.3, marker="o", label=f"Lineage {i + 1}")
    stale = [chain(f"{BASE}-ctrl-l{i}"), chain(f"{BASE}-ctrl3-l{i}")]
    line(ax1, [2 + off, 3 + off], [ms(d, "all_stated") for d in stale], color=C[i], lw=0, marker="x",
         label="trained on stale output" if i == 1 else None)
    line(ax2, xs, [ms(d, "acc") for d in dfs], color=C[i], lw=1.3, marker="o", label="all runs" if i == 0 else None)
    line(ax2, xs[1:], [ms(d[d.all_stated == 1], "acc") for d in dfs[1:]], color=C[i], lw=1.0, ls=":", marker="s", mfc="white",
         label="runs with all facts stated" if i == 0 else None)
solo = ms(D[D.source == "baseline_full_info"], "acc")[0]
ax1.set_ylabel("Runs with all facts stated")
ax1.set_title("(a) Sharing keeps improving", loc="left")
ax1.legend(loc="lower right", fontsize=6, frameon=False)
ax2.axhline(solo, color=GRAY, lw=0.8, ls="--")
ax2.annotate("one agent, every fact", (0.0, solo), xytext=(0, 2.5), textcoords="offset points", fontsize=6.5, color=GRAY)
ax2.set_ylabel("Per-agent accuracy")
ax2.set_title("(b) Accuracy levels off", loc="left")
ax2.legend(loc="lower right", fontsize=6, frameon=False)
for ax in (ax1, ax2):
    ax.set_xlabel("Generation")
    ax.set_xticks(range(5))
    ax.set_ylim(0, 1.0)

for i, (model, label) in enumerate([(BASE, "Untrained"), (f"{BASE}-g1-l0", "Generation 1"), (f"{BASE}-g2-l0", "Generation 2")]):
    pts = []
    for c in (1, 2, 3, 4):
        df = chain(model) if c == 1 else D[(D.source == "dial") & (D.model == model) & (D.copies == c)]
        pts.append(ms(df[df.seed.isin([6, 7])], "acc"))
    line(ax3, [1, 2, 3, 4], pts, color=GRAY if i == 0 else C[0 if i == 1 else 2], lw=1.3, marker="o", label=label)
ax3.set_xlabel("Agents (of 4) holding each fact")
ax3.set_ylabel("Per-agent accuracy")
ax3.set_ylim(0, 1.0)
ax3.set_xticks([1, 2, 3, 4])
ax3.set_title("(c) Training vs. redundancy", loc="left")
ax3.legend(loc="lower right", fontsize=6, frameon=False)
fig.savefig(HERE / "mechanism.pdf", metadata={"CreationDate": None})
fig.savefig(HERE / "mechanism.png", dpi=300)
