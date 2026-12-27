"""Draws the figures dose, records, questions and loss from the CSV files in paper/data/.

Usage:  python paper/figs/make_figures_more.py
  dose.pdf       accuracy of an agent by the number of private facts available to it; share of agents with all of them;
                 observed accuracy against the accuracy predicted from one fixed curve
  records.pdf    the turn check on training tasks and the same behaviour on HiddenBench; accuracy by turn; tokens by turn
  questions.pdf  per-question accuracy of the group against one agent given every fact; the redundancy dial against
                 the model in which a fact read equals a fact held and against the two-step model (arrival, then integration)
  loss.pdf       smoothed training loss of the generations and the stale controls
Each figure is also written as a PNG. Needs matplotlib, numpy and pandas.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
R, A = pd.read_csv(DATA / "runs.csv"), pd.read_csv(DATA / "agents.csv")
TR, TL = pd.read_csv(DATA / "training.csv"), pd.read_csv(DATA / "train_loss.csv")
BASE, GRAY = "qwen3.5-4b", "#6b7280"
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42})


def new(ncols, aspect):
    return plt.subplots(1, ncols, figsize=(6.25, 6.25 * aspect), constrained_layout=True)


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / f"{stem}.png", dpi=300)


def name(kind, gen, lin):
    return BASE if gen == 0 else f"{BASE}-{kind}{'' if (kind, gen) == ('ctrl', 2) else gen}-l{lin}"


def chain(df, model, bench="hiddenbench"):
    return df[(df.source == "chain") & (df.model == model) & (df.benchmark == bench)]


def ms(df, col):
    s = df.groupby("question")[col].mean()
    return s.mean(), (s.std(ddof=1) / math.sqrt(len(s)) if len(s) > 1 else 0.0)


def eb(ax, xs, pts, **kw):
    ax.errorbar(xs, [p[0] for p in pts], yerr=[p[1] for p in pts], capsize=1.5, elinewidth=0.7, ms=3, **kw)


LEG = dict(fontsize=6, frameon=False)
A4 = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench")]
GEN = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]  # light to dark: generation 1 to 4

# ------------------------------------------------------------------ dose: accuracy by available facts, and the one-curve prediction
fig, (ax1, ax2, ax3) = new(3, 0.34)
given = A4[(A4.model == BASE) & (A4.source.isin(["chain", "dial"])) & (A4.seed.isin([6, 7]))]
eb(ax1, [1, 2, 3, 4], [ms(given[given.own == m], "correct") for m in (1, 2, 3, 4)], color=GRAY, lw=1.2, ls="--", marker="s", mfc="white", label="untrained, facts given")
for g in range(1, 5):
    df = pd.concat([chain(A4, name("g", g, lin)) for lin in (0, 1)])
    xs = [m for m in (2, 3, 4) if (df.avail == m).sum() >= 40]
    eb(ax1, [x + (g - 2.5) * 0.05 for x in xs], [ms(df[df.avail == m], "correct") for m in xs], color=GEN[g - 1], lw=1.1, marker="o", label=f"generation {g}, facts read")
ctrl = pd.concat([chain(A4, name("ctrl", g, lin)) for lin in (0, 1) for g in (2, 3)])
eb(ax1, [2.15, 3.15, 4.15], [ms(ctrl[ctrl.avail == m], "correct") for m in (2, 3, 4)], color=C[1], lw=1.0, ls=":", marker="x", label="stale controls")
ax1.set_xlabel("Private facts available to the agent")
ax1.set_ylabel("Accuracy of the agent")
ax1.set_xticks([1, 2, 3, 4])
ax1.set_ylim(0, 1)
ax1.set_title("(a) One curve for all generations", loc="left")
ax1.legend(loc="lower right", **LEG)

for lin in (0, 1):
    off = (lin - 0.5) * 0.08
    pts = [ms(chain(A4, name("g", g, lin)).assign(full=lambda d: (d.avail == 4).astype(float)), "full") for g in range(1, 5)]
    eb(ax2, [g + off for g in range(1, 5)], pts, color=C[lin], lw=1.2, marker="o", label=f"Lineage {lin + 1}")
    pts = [ms(chain(A4, name("ctrl", g, lin)).assign(full=lambda d: (d.avail == 4).astype(float)), "full") for g in (2, 3)]
    eb(ax2, [2 + off, 3 + off], pts, color=C[lin], lw=0, marker="x", label="stale control" if lin == 1 else None)
ax2.set_xlabel("Generation")
ax2.set_ylabel("Agents with every fact available")
ax2.set_xticks([1, 2, 3, 4])
ax2.set_ylim(0.5, 1)
ax2.set_title("(b) Training moves agents along it", loc="left")
ax2.legend(loc="lower right", **LEG)

for lin in (0, 1):
    pool = pd.concat([chain(A4, name("g", g, lin)) for g in range(1, 5)])
    f = {m: pool[pool.avail == m].correct.mean() for m in (1, 2, 3, 4)}
    pred = lambda df: sum((df.avail == m).mean() * f[m] for m in (1, 2, 3, 4))
    gens = [chain(A4, name("g", g, lin)) for g in range(1, 5)]
    ctrls = [chain(A4, name("ctrl", g, lin)) for g in (2, 3)]
    ax3.plot([pred(d) for d in gens], [d.correct.mean() for d in gens], "o", ms=3.5, color=C[lin], label=f"generations, lineage {lin + 1}")
    ax3.plot([pred(d) for d in ctrls], [d.correct.mean() for d in ctrls], "x", ms=4.5, color=C[lin], label="stale controls" if lin == 1 else None)
ax3.plot([0.66, 0.9], [0.66, 0.9], color=GRAY, lw=0.7, ls="--")
ax3.set_xlim(0.66, 0.9)
ax3.set_ylim(0.66, 0.9)
ax3.set_xlabel("Accuracy predicted from the curve")
ax3.set_ylabel("Observed accuracy")
ax3.set_title("(c) Stale controls fall below it", loc="left")
ax3.legend(loc="upper left", **LEG)
save(fig, "dose")

# ------------------------------------------------------------------ records: first turns, accuracy and tokens by turn
fig, (ax1, ax2, ax3) = new(3, 0.34)
for lin in (0, 1):
    off = (lin - 0.5) * 0.08
    t = TR[(TR.lineage == lin + 1) & (TR.generation != "control")].sort_values("generation")
    ax1.plot([g + off for g in range(4)], list(t.pass_rate), color=C[lin], lw=1.2, marker="o", ms=3, label=f"training tasks, lineage {lin + 1}")
    own = [ms(chain(A, name("g", g, lin)).dropna(subset=["own_stated_turn1"]), "own_stated_turn1") for g in range(5)]
    eb(ax1, [g + off for g in range(5)], own, color=C[lin], lw=1.0, ls=":", marker="s", mfc="white", label=f"HiddenBench, lineage {lin + 1}")
ax1.set_xlabel("Generation that writes the turn")
ax1.set_ylabel("First turns stating every own fact")
ax1.set_xticks(range(5))
ax1.set_ylim(0, 1.02)
ax1.set_title("(a) The trained behaviour", loc="left")
ax1.legend(loc="lower right", **LEG)

for lin in (0, 1):
    off = (lin - 0.5) * 0.08
    dfs = [chain(A, name("g", g, lin)) for g in range(5)]
    for col, lab, ls, mk in (("correct_turn2", "second turn", ":", "s"), ("correct", "final answer", "-", "o")):
        eb(ax2, [g + off for g in range(5)], [ms(d, col) for d in dfs], color=C[lin], lw=1.1, ls=ls, marker=mk, mfc="white" if mk == "s" else None,
           label=lab if lin == 0 else None)
ax2.set_xlabel("Generation")
ax2.set_ylabel("Accuracy of the agent")
ax2.set_xticks(range(5))
ax2.set_ylim(0, 1)
ax2.set_title("(b) Accuracy by turn", loc="left")
ax2.legend(loc="lower right", **LEG)

for i, turn in enumerate((1, 2, 3)):
    pts = [pd.concat([chain(A, name("g", g, lin)) for lin in (0, 1)])[f"completion_tokens_turn{turn}"].mean() for g in range(5)]
    ax3.plot(range(5), pts, color=[C[2], C[3], C[4]][i], lw=1.2, marker="o", ms=3, label=f"turn {turn}")
ax3.set_xlabel("Generation")
ax3.set_ylabel("Tokens written per agent turn")
ax3.set_xticks(range(5))
ax3.set_ylim(0, 1500)
ax3.set_title("(c) First turns get shorter", loc="left")
ax3.legend(loc="upper right", **LEG)
save(fig, "records")

# ------------------------------------------------------------------ questions: accuracy per question, and the dial against the two models
fig, (ax1, ax2) = new(2, 0.42)
solo = R[R.source == "baseline_full_info"].groupby("question").acc.mean()
g4 = pd.concat([chain(R, name("g", 4, lin)) for lin in (0, 1)]).groupby("question").acc.mean()
jit = np.random.default_rng(0).uniform(-0.012, 0.012, (2, len(g4)))
ax1.plot(solo.reindex(g4.index) + jit[0], g4 + jit[1], "o", ms=3, color=C[0], alpha=0.55, mew=0)
ax1.plot([0, 1], [0, 1], color=GRAY, lw=0.7, ls="--")
ax1.set_xlabel("One agent given every fact")
ax1.set_ylabel("Group, generation 4")
ax1.set_xlim(0, 1.03)
ax1.set_ylim(0, 1.03)
ax1.set_title("(a) Accuracy per question", loc="left")


def cell(model, c):
    return A4[(A4.source == "chain") & (A4.model == model) & (A4.seed.isin([6, 7]))] if c == 1 else A4[(A4.source == "dial") & (A4.model == model) & (A4.copies == c)]


f = {c: cell(BASE, c).correct.mean() for c in (1, 2, 3, 4)}


def predict(q, c):
    r, k = 1 - (1 - q) ** c, 4 - c
    return sum(math.comb(k, j) * r ** j * (1 - r) ** (k - j) * f[c + j] for j in range(k + 1))


def two_step(d, c, eta):
    """Accuracy when each of the m - c facts an agent reads is usable with probability eta (the distribution of m is the measured one)."""
    out = 0.0
    for m in range(c, 5):
        r = m - c
        out += (d.avail == m).mean() * sum(math.comb(r, i) * eta ** i * (1 - eta) ** (r - i) * f[c + i] for i in range(r + 1))
    return out


eb(ax2, [1, 2, 3, 4], [ms(cell(BASE, c), "correct") for c in (1, 2, 3, 4)], color=GRAY, lw=1.2, marker="s", mfc="white", label="untrained")
for i, (model, lab) in enumerate(((f"{BASE}-g1-l0", "generation 1"), (f"{BASE}-g2-l0", "generation 2"))):
    pooled = [cell(model, c).correct.mean() for c in (1, 2, 3, 4)]  # the models are fitted to the pooled accuracy at one holder
    grid = np.linspace(0, 1, 4001)
    q = float(grid[np.argmin([abs(predict(x, 1) - pooled[0]) for x in grid])])
    eta = float(grid[np.argmin([abs(two_step(cell(model, 1), 1, x) - pooled[0]) for x in grid])])
    eb(ax2, [c + (i - 0.5) * 0.06 for c in (1, 2, 3, 4)], [ms(cell(model, c), "correct") for c in (1, 2, 3, 4)], color=C[i * 2], lw=1.2, marker="o", label=lab)
    ax2.plot([1, 2, 3, 4], [predict(q, c) for c in (1, 2, 3, 4)], color=C[i * 2], lw=0.9, ls=":", label=f"reading = holding, $q={q:.2f}$")
    ax2.plot([1, 2, 3, 4], [two_step(cell(model, c), c, eta) for c in (1, 2, 3, 4)], color=C[i * 2], lw=0.9, ls="--", marker="D", ms=2.4, mfc="white", mew=0.7,
             label=f"two-step model, $\\eta={eta:.2f}$")
ax2.set_xlabel("Agents (of 4) holding each fact")
ax2.set_ylabel("Accuracy of the agent")
ax2.set_xticks([1, 2, 3, 4])
ax2.set_ylim(0, 1.03)
ax2.set_title("(b) Dial and the two models", loc="left")
ax2.legend(loc="lower right", **LEG)
save(fig, "questions")

# ------------------------------------------------------------------ loss: training loss
fig, (ax1, ax2) = new(2, 0.38)
for ax, lin in ((ax1, 0), (ax2, 1)):
    for g in range(1, 5):
        d = TL[TL.model == name("g", g, lin)]
        ax.plot(d.step, d.nll.rolling(3, min_periods=1, center=True).mean(), color=GEN[g - 1], lw=1.1, label=f"generation {g}")
    for g, ls in ((2, "--"), (3, ":")):
        d = TL[TL.model == name("ctrl", g, lin)]
        ax.plot(d.step, d.nll.rolling(3, min_periods=1, center=True).mean(), color=C[1 if g == 2 else 4], lw=1.0, ls=ls, label=f"stale control of generation {g}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss on trained tokens")
    ax.set_ylim(0, 1.6)
    ax.set_title(f"({'ab'[lin]}) Lineage {lin + 1}", loc="left")
ax2.legend(loc="upper right", **LEG)
save(fig, "loss")
print("figures written")
