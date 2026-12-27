"""Agent-level decomposition, one-curve predictions, integration parameter and the two-step model of the redundancy dial.

Usage:  python analysis/paper_math.py
Reads paper/data/agents.csv and paper/data/runs.csv; writes paper/tables/z_*.tex and paper/data/numbers_math.txt.
Items 1-4 use the 58 HiddenBench questions with four private facts. Their intervals are 95% percentile intervals of a
bootstrap over questions with a fixed seed; every resample re-estimates everything, the curve f included.

  1. agent-level exact decomposition of a change in accuracy into a sharing and a reasoning term
  2. pooled against question-averaged accuracy of agents with every fact available; the accuracy of every generation
     predicted from the curve of the other three generations; the distance from the single informed agent
  3. the two-step model of the redundancy dial (transmission, then integration) against the one-parameter model
  4. the integration parameter eta of every model of the chain
  5. held-out SplitBench (31 questions): accuracy of agents with every private fact available, by generation
  6. wrong final answers on HiddenBench: the share given by agents that have every private fact available
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB = ROOT / "paper/data", ROOT / "paper/tables"
A = pd.read_csv(DATA / "agents.csv")
A4 = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench")]
BASE = "qwen3.5-4b"
QS = sorted(A4.question.unique())
NQ = len(QS)
BOOT = 2000
RNG = np.random.default_rng(0)
W = RNG.multinomial(NQ, np.ones(NQ) / NQ, size=BOOT).astype(float)  # bootstrap weights over questions, shared by all statistics
ONE = np.ones(NQ)
LOG = []


def say(*a):
    def c(x):
        if isinstance(x, dict):
            return {k: c(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return type(x)(c(v) for v in x)
        if isinstance(x, np.integer):
            return int(x)
        return round(float(x), 4) if isinstance(x, (float, np.floating)) else x
    LOG.append(" ".join(str(c(x)) for x in a))


def name(kind: str, gen: int, lin: int) -> str:
    return BASE if gen == 0 else f"{BASE}-{kind}{'' if (kind, gen) == ('ctrl', 2) else gen}-l{lin}"


def chain(model: str) -> pd.DataFrame:
    return A4[(A4.source == "chain") & (A4.model == model)]


def dial(model: str, c: int) -> pd.DataFrame:
    """Cell of the redundancy dial: c holders per fact, seeds 6 and 7."""
    if c == 1:
        return A4[(A4.source == "chain") & (A4.model == model) & (A4.seed.isin([6, 7]))]
    return A4[(A4.source == "dial") & (A4.model == model) & (A4.copies == c)]


def counts(df: pd.DataFrame, col: str = "avail") -> tuple:
    """Per question: number of agents and number of correct agents in each cell m = 1..4 of `col`."""
    n = np.zeros((NQ, 5))
    k = np.zeros((NQ, 5))
    g = df.groupby(["question", col]).correct.agg(["size", "sum"])
    for (q, m), r in g.iterrows():
        n[QS.index(q), int(m)] = r["size"]
        k[QS.index(q), int(m)] = r["sum"]
    return n, k


def pooled(n, k, w=ONE):
    """Distribution p(m), curve a(m) (nan for an empty cell) and accuracy, with question weights w."""
    nn, kk = w @ n, w @ k
    with np.errstate(invalid="ignore", divide="ignore"):
        return nn / nn.sum(), np.where(nn > 0, kk / nn, np.nan), kk.sum() / nn.sum()


def iv(stat, *args) -> tuple:
    """95% bootstrap interval of stat(*args, w) over questions."""
    bs = np.array([stat(*args, w) for w in W], dtype=float)
    return tuple(np.nanpercentile(bs, [2.5, 97.5], axis=0))


f3 = lambda x: "--" if x != x else (f"{x:.3f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.3f}")
f2 = lambda x: "--" if x != x else (f"{x:.2f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.2f}")
sg = lambda x: "$" + ("+" if x >= 0 else "-") + f3(abs(x)) + "$"
mse = lambda m, s: f"{f3(m)}$_{{\\pm {f3(s)}}}$"


def write(fn: str, lines: list) -> None:
    (TAB / fn).write_text("\n".join(lines) + "\n", encoding="utf8")


# ------------------------------------------------------------------ 1. agent-level exact decomposition
def split(c0, c1, w=ONE) -> tuple:
    """Change in accuracy = sum_m dp(m) abar(m) [sharing] + sum_m pbar(m) da(m) [reasoning]; midpoint weights.
    A cell that is empty in one generation takes the other generation's accuracy, so that it enters the sharing term only."""
    (p0, a0, A0), (p1, a1, A1) = pooled(*c0, w), pooled(*c1, w)
    a0f, a1f = np.where(np.isnan(a0), a1, a0), np.where(np.isnan(a1), a0, a1)
    ok = ~np.isnan(a0f)
    share = float(((p1 - p0) * (a0f + a1f) / 2)[ok].sum())
    reason = float(((p0 + p1) / 2 * (a1f - a0f))[ok].sum())
    return share, reason, A1 - A0


def decomposition() -> None:
    say("== agent-level decomposition of a change in accuracy (4-fact questions): sharing term sum_m dp(m) abar(m), reasoning term sum_m pbar(m) da(m)")
    lines = []
    for lin in (0, 1):
        C = {g: counts(chain(name("g", g, lin))) for g in range(1, 5)}
        for a, b in ((1, 4), (1, 2), (2, 3), (3, 4)):
            sh, re, dA = split(C[a], C[b])
            assert abs(sh + re - dA) < 1e-9
            lo, hi = iv(lambda x, y, w: split(x, y, w)[:2], C[a], C[b])
            say(f"lineage {lin + 1} G{a}->G{b}: dA", dA, "sharing", sh, (lo[0], hi[0]), "reasoning", re, (lo[1], hi[1]))
            lines.append(f"Lineage {lin + 1}, $G_{a} \\to G_{b}$ & {sg(dA)} & {sg(sh)} & [{sg(lo[0])}, {sg(hi[0])}] & {sg(re)} & [{sg(lo[1])}, {sg(hi[1])}] \\\\")
        if lin == 0:
            lines.append("\\midrule")
    write("z_agentshift.tex", lines)


# ------------------------------------------------------------------ 2. pooled against question-averaged accuracy at full information
def qavg(n, k, w=ONE) -> float:
    """Mean over questions of the accuracy of agents with all four facts available (questions with such agents)."""
    ok = (n[:, 4] > 0) & (w > 0)
    return float(np.average(k[ok, 4] / n[ok, 4], weights=w[ok]))


def held_out(C, g, w=ONE) -> float:
    """Observed accuracy of generation g minus sum_m p_g(m) a(m), with the curve a pooled over the other three generations.
    A cell that only generation g reaches keeps g's own accuracy and so adds nothing to the error."""
    others = [C[h] for h in C if h != g]
    n, k = sum(x[0] for x in others), sum(x[1] for x in others)
    _, a, _ = pooled(n, k, w)
    p, own, acc = pooled(*C[g], w)
    a = np.where(np.isnan(a), own, a)
    return float(acc - sum(p[m] * a[m] for m in range(1, 5) if p[m] > 0))


def question_level() -> None:
    say("\n== accuracy of agents with all four facts available: pooled over agents against the mean over questions;")
    say("   and observed minus predicted accuracy when the curve is estimated on the other three generations of the lineage")
    solo = pd.read_csv(DATA / "runs.csv")
    solo = solo[(solo.source == "baseline_full_info") & (solo.n_facts == 4)].groupby("question").acc.mean().reindex(QS).to_numpy()
    lines = []
    for lin in (0, 1):
        C = {g: counts(chain(name("g", g, lin))) for g in range(1, 5)}
        for kind, g in [("g", 1), ("g", 2), ("g", 3), ("g", 4), ("ctrl", 2), ("ctrl", 3)]:
            n, k = C[g] if kind == "g" else counts(chain(name(kind, g, lin)))
            p, a, _ = pooled(n, k)
            qa = qavg(n, k)
            lab = f"$G_{g}$, lineage {lin + 1}" if kind == "g" else f"Stale control of $G_{g}$, lineage {lin + 1}"
            cell = "-- & --"
            if kind == "g":
                e = held_out(C, g)
                lo, hi = iv(held_out, C, g)
                cell = f"{sg(e)} & [{sg(lo)}, {sg(hi)}]"
                say(lab, "observed minus prediction from the other three generations", e, (lo, hi))
            say(lab, "share with all four", p[4], "pooled", a[4], "question average", qa, "questions with such agents", int((n[:, 4] > 0).sum()), "pooled - question average", a[4] - qa)
            lines.append(f"{lab} & {f2(p[4])} & {f3(a[4])} & {f3(qa)} & {sg(a[4] - qa)} & {int((n[:, 4] > 0).sum())} & {cell} \\\\")
            if (kind, g) == ("g", 4):
                lines.append("\\cmidrule{1-8}")
        if lin == 0:
            lines.append("\\midrule")
        # distance of the common curve's top from one untrained agent that is given every fact, on the same questions
        n, k = sum(C[g][0] for g in C), sum(C[g][1] for g in C)

        def delta(n_, k_, w=ONE):
            return float(np.average(solo, weights=w) - pooled(n_, k_, w)[1][4])
        lo, hi = iv(delta, n, k)
        say(f"lineage {lin + 1}: solo accuracy with every fact", float(solo.mean()), "pooled a(4) over G1-G4", pooled(n, k)[1][4], "delta = solo - a(4)", delta(n, k), (lo, hi))
    write("z_qlevel.tex", lines)


# ------------------------------------------------------------------ 3. two-step model of the dial
def reader(f, c: int, m: int, eta: float) -> float:
    """Accuracy of an agent that holds c facts and has m available when each of the m - c read facts is integrated with probability eta."""
    r = m - c
    return sum(math.comb(r, i) * eta ** i * (1 - eta) ** (r - i) * f[c + i] for i in range(r + 1))


def two_step(f, p, c: int, eta: float) -> float:
    """Accuracy of agents that hold c facts, given the distribution p(m) of their available facts."""
    return sum(p[m] * reader(f, c, m, eta) for m in range(c, 5) if p[m] > 0)


def solve(fn, target: float) -> float:
    """Root of the non-decreasing fn on [0, 1] (bisection); clipped to the ends when the target is out of range."""
    if fn(0.0) >= target:
        return 0.0
    if fn(1.0) <= target:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
    return (lo + hi) / 2


def one_param(f, q: float, c: int) -> float:
    """Model in which a fact read equals a fact held: a missing fact is usable with probability 1 - (1 - q)^c."""
    r, k = 1 - (1 - q) ** c, 4 - c
    return sum(math.comb(k, j) * r ** j * (1 - r) ** (k - j) * f[c + j] for j in range(k + 1))


def c_equiv(f, y: float) -> float:
    """Number of holders at which the untrained curve f, interpolated linearly, reaches y.
    Defined for an increasing f and f(1) <= y <= f(4); a value outside that range is clipped to 1 or 4."""
    for i in (1, 2, 3):
        if f[i] <= y <= f[i + 1]:
            return float(i) if f[i + 1] == f[i] else i + (y - f[i]) / (f[i + 1] - f[i])
    return 1.0 if y < f[1] else 4.0


def fit_dial(F, M, w=ONE) -> np.ndarray:
    """F, M: {c: (n, k)} of the untrained model and of a trained model. Returns
    [eta, q, arrival at c=1, obs c=1..4, one-parameter prediction c=2..4, two-step prediction c=2..4,
     accuracy at c=1 if reading equalled holding, model accuracy at perfect transmission, f(4) minus that, its redundancy equivalent]."""
    f = {c: pooled(*F[c], w)[2] for c in (1, 2, 3, 4)}
    P = {c: pooled(*M[c], w) for c in (1, 2, 3, 4)}
    obs = [P[c][2] for c in (1, 2, 3, 4)]
    eta = solve(lambda e: two_step(f, P[1][0], 1, e), obs[0])
    q = solve(lambda x: one_param(f, x, 1), obs[0])
    p1 = P[1][0]
    t = float(sum(p1[m] * (m - 1) for m in range(1, 5)) / 3)  # share of the three missing facts that arrive
    top = reader(f, 1, 4, eta)
    return np.array([eta, q, t] + obs + [one_param(f, q, c) for c in (2, 3, 4)] + [two_step(f, P[c][0], c, eta) for c in (2, 3, 4)]
                    + [two_step(f, p1, 1, 1.0), top, f[4] - top, c_equiv(f, top)])


def model() -> None:
    say("\n== two-step model of the redundancy dial (lineage 1, seeds 6 and 7, 4-fact questions)")
    say("   an agent holds c facts; each of the m - c facts it reads is integrated with probability eta; with u usable facts it answers like an")
    say("   untrained agent given u facts, f(u). eta is fitted at c = 1 from the measured distribution of available facts; c = 2, 3 are predictions.")
    F = {c: counts(dial(BASE, c)) for c in (1, 2, 3, 4)}
    f = {c: pooled(*F[c])[2] for c in (1, 2, 3, 4)}
    say("f(u)", f)
    lines = []
    for mdl, lab in ((f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        M = {c: counts(dial(mdl, c)) for c in (1, 2, 3, 4)}
        est = fit_dial(F, M)
        lo, hi = iv(fit_dial, F, M)
        se = {c: dial(mdl, c).groupby("question").correct.mean().std(ddof=1) / math.sqrt(NQ) for c in (1, 2, 3, 4)}
        eta, q, t = est[:3]
        obs, one, two = est[3:7], est[7:10], est[10:13]
        err = iv(lambda F_, M_, w: (lambda e: np.concatenate([e[7:10] - e[4:7], e[10:13] - e[4:7]]))(fit_dial(F_, M_, w)), F, M)
        say(mdl, "eta", eta, (lo[0], hi[0]), "q", q, (lo[1], hi[1]), "measured arrival at c=1", t, "arrival x eta", t * eta, "q / arrival", q / t)
        say("   observed c=1..4", list(obs), "se", [se[c] for c in (1, 2, 3, 4)])
        say("   one-parameter model c=2,3,4", list(one), "minus observed", list(one - obs[1:]), "95%", [(err[0][i], err[1][i]) for i in range(3)])
        say("   two-step model c=2,3,4", list(two), "minus observed", list(two - obs[1:]), "95%", [(err[0][i], err[1][i]) for i in range(3, 6)])
        say("   accuracy at c=1 if a fact read equalled a fact held (eta = 1, measured distribution)", est[13], "observed", obs[0])
        say("   model accuracy at perfect transmission, c=1: E f(1 + Bin(3, eta))", est[14], (lo[14], hi[14]), "f(4) minus it", est[15], (lo[15], hi[15]),
            "redundancy equivalent at perfect transmission", est[16], (lo[16], hi[16]))
        say("   redundancy equivalent of the model itself on these questions", c_equiv(f, obs[0]))
        say("   arrival of a missing fact by c", {c: float(sum(pooled(*M[c])[0][m] * (m - c) for m in range(c, 5)) / (4 - c)) for c in (1, 2, 3)})
        # the same fit when a fact counts as arrived under the paraphrase-tolerant criterion
        Ms = {c: counts(dial(mdl, c), "avail_soft") for c in (1, 2, 3, 4)}
        soft = fit_dial(F, Ms)
        say("   tolerant criterion: eta", soft[0], "measured arrival at c=1", soft[2], "arrival x eta", soft[0] * soft[2], "two-step model c=2,3", list(soft[10:12]),
            "minus observed", list(soft[10:12] - soft[4:6]))
        lines.append(f"{lab}, data & " + " & ".join(mse(obs[i], se[i + 1]) for i in range(4)) + " \\\\")
        lines.append(f"{lab}, reading equals holding ($q = {f2(q)}$) & \\textit{{{f3(obs[0])}}} & " + " & ".join(f3(x) for x in one) + " \\\\")
        lines.append(f"{lab}, transmission and integration ($\\eta = {f2(eta)}$) & \\textit{{{f3(obs[0])}}} & " + " & ".join(f3(x) for x in two) + " \\\\")
        if lab == "$G_1$":
            lines.append("\\midrule")
    write("z_model.tex", lines)


# ------------------------------------------------------------------ 4. integration parameter of every model of the chain
def fit_chain(F, M, w=ONE) -> np.ndarray:
    """[eta, accuracy if eta were 1, observed accuracy, model accuracy with all four facts available, observed a(4)]."""
    f = {c: pooled(*F[c], w)[2] for c in (1, 2, 3, 4)}
    p, a, acc = pooled(*M, w)
    eta = solve(lambda e: two_step(f, p, 1, e), acc)
    return np.array([eta, two_step(f, p, 1, 1.0), acc, reader(f, 1, 4, eta), a[4]])


def integration() -> None:
    say("\n== integration parameter eta of every model of the chain (4 seeds; f from the untrained dial): the eta at which")
    say("   sum_m p(m) E f(1 + Bin(m - 1, eta)) equals the model's accuracy; and the accuracy the model would have if eta were 1")
    F = {c: counts(dial(BASE, c)) for c in (1, 2, 3, 4)}
    lines, etas = [], {}
    for lin in (0, 1):
        for kind, g in [("g", 1), ("g", 2), ("g", 3), ("g", 4), ("ctrl", 2), ("ctrl", 3)]:
            M = counts(chain(name(kind, g, lin)))
            est = fit_chain(F, M)
            lo, hi = iv(fit_chain, F, M)
            lab = f"$G_{g}$, lineage {lin + 1}" if kind == "g" else f"Stale control of $G_{g}$, lineage {lin + 1}"
            etas[kind, g, lin] = est[0]
            say(lab, "eta", est[0], (lo[0], hi[0]), "accuracy if eta = 1", est[1], "observed", est[2], "gap", est[1] - est[2], "model a(4)", est[3], "observed a(4)", est[4])
            lines.append(f"{lab} & {f3(est[2])} & {f3(est[1])} & {sg(est[2] - est[1])} & {f2(est[0])} & [{f2(lo[0])}, {f2(hi[0])}] & {f3(est[3])} & {f3(est[4])} \\\\")
            if (kind, g) == ("g", 4):
                lines.append("\\cmidrule{1-8}")
        if lin == 0:
            lines.append("\\midrule")
    write("z_eta.tex", lines)
    gens = [v for (kind, g, lin), v in etas.items() if kind == "g"]
    ctrl = [v for (kind, g, lin), v in etas.items() if kind == "ctrl"]
    say("eta over the eight trained generations: min, max", min(gens), max(gens), "over the four stale controls", sorted(ctrl))
    # paired by lineage: generation minus its stale control, bootstrap over questions
    for lin in (0, 1):
        for g in (2, 3):
            Ms, Mc = counts(chain(name("g", g, lin))), counts(chain(name("ctrl", g, lin)))
            d = etas["g", g, lin] - etas["ctrl", g, lin]
            lo, hi = iv(lambda F_, a, b, w: fit_chain(F_, a, w)[0] - fit_chain(F_, b, w)[0], F, Ms, Mc)
            say(f"lineage {lin + 1}: eta of G{g} minus eta of its stale control", d, (lo, hi))


# ------------------------------------------------------------------ 5. held-out SplitBench: accuracy at full availability
def splitbench() -> None:
    say("\n== held-out SplitBench and HiddenBench: accuracy, and accuracy of agents with every private fact available (avail == n_facts);")
    say("   G4 minus G1 paired by question (mean, se, questions), each lineage and the two lineages pooled per question")

    def perq(df: pd.DataFrame, full: bool) -> pd.Series:
        return (df[df.avail == df.n_facts] if full else df).groupby("question").correct.mean()

    def paired(a: pd.Series, b: pd.Series) -> tuple:
        d = (b - a).dropna()
        return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), len(d)
    for bench in ("splitbench_heldout", "hiddenbench"):
        B = A[(A.benchmark == bench) & (A.source == "chain")]
        for full in (False, True):
            what = "agents with every fact available" if full else "all agents"
            for lin in (0, 1):
                gens = {g: B[B.model == name("g", g, lin)] for g in range(1, 5)}
                lv = [float((d[d.avail == d.n_facts] if full else d).correct.mean()) for d in gens.values()]
                sh = [float((d.avail == d.n_facts).mean()) for d in gens.values()]
                say(bench, what, f"lineage {lin + 1}: G1..G4", lv, "share of agents with every fact available", sh, "G4 - G1 paired", paired(perq(gens[1], full), perq(gens[4], full)))
            both = {g: pd.concat([B[B.model == name("g", g, lin)] for lin in (0, 1)]) for g in (1, 4)}
            say(bench, what, "lineages pooled: G4 - G1 paired", paired(perq(both[1], full), perq(both[4], full)))


# ------------------------------------------------------------------ 6. who gives the wrong answers
def wrong_answers() -> None:
    say("\n== wrong final answers on HiddenBench (all 65 questions): share given by agents with every private fact available (avail == n_facts)")
    B = A[(A.benchmark == "hiddenbench") & (A.source == "chain")]
    for lin in (0, 1):
        for kind, g in [("g", 1), ("g", 2), ("g", 3), ("g", 4), ("ctrl", 2), ("ctrl", 3)]:
            d = B[B.model == name(kind, g, lin)]
            w = d[d.correct == 0]
            say(name(kind, g, lin), "wrong answers", len(w), "of", len(d), "given by agents with every fact available", float((w.avail == w.n_facts).mean()),
                "share of all agents with every fact available", float((d.avail == d.n_facts).mean()))


decomposition()
question_level()
model()
integration()
splitbench()
wrong_answers()
(DATA / "numbers_math.txt").write_text("\n".join(LOG) + "\n", encoding="utf8")
print("\n".join(LOG))
