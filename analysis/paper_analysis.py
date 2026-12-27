"""Decomposition of accuracy changes, accuracy by available facts, the one-curve test, the one-parameter transmission
model of the redundancy dial, and full results by model, seed, round and question.

Usage:  python analysis/paper_analysis.py
Reads paper/data/{runs,agents,rounds,training,train_loss}.csv; writes paper/tables/x_*.tex and
paper/data/numbers_analysis.txt. Unit of analysis is the question unless a line says that it is pooled over runs or
agents.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB = ROOT / "paper/data", ROOT / "paper/tables"
R = pd.read_csv(DATA / "runs.csv")
A = pd.read_csv(DATA / "agents.csv")
RD = pd.read_csv(DATA / "rounds.csv")
TR = pd.read_csv(DATA / "training.csv")
TL = pd.read_csv(DATA / "train_loss.csv")
BASE = "qwen3.5-4b"
LOG = []
RNG = np.random.default_rng(0)
BOOT = 2000
BOOT_CURVE = 500  # resamples for the one-curve test (x_reweight.tex)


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


def chain(df: pd.DataFrame, model: str, bench: str = "hiddenbench") -> pd.DataFrame:
    return df[(df.source == "chain") & (df.model == model) & (df.benchmark == bench)]


def perq(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("question")[col].mean()


def ms(s: pd.Series) -> tuple:
    s = s.dropna()
    return (s.mean(), s.std(ddof=1) / math.sqrt(len(s))) if len(s) > 1 else (s.mean() if len(s) else float("nan"), float("nan"))


def diff(a: pd.Series, b: pd.Series) -> tuple:
    d = (b - a).dropna()
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d)), len(d)


f3 = lambda x: "--" if x != x else (f"{x:.3f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.3f}")
f2 = lambda x: "--" if x != x else (f"{x:.2f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.2f}")
sg = lambda x: "$" + ("+" if x >= 0 else "-") + f3(abs(x)) + "$"
mse = lambda m, s: f"{f3(m)}$_{{\\pm {f3(s)}}}$"
MODELS = [("Untrained ($G_0$)", BASE)] + [(f"$G_{g}$, lineage {lin + 1}", name("g", g, lin)) for lin in (0, 1) for g in range(1, 5)] + \
    [(f"Stale control of $G_{g}$, lineage {lin + 1}", name("ctrl", g, lin)) for lin in (0, 1) for g in (2, 3)] + \
    [("$G_2$ on 669 rows, lineage 1", f"{BASE}-g2m-l0")]


def write(fn: str, lines: list) -> None:
    (TAB / fn).write_text("\n".join(lines) + "\n", encoding="utf8")


# ------------------------------------------------------------------ 1. shift-share decomposition (pooled over runs)
def decomposition() -> None:
    say("\n== decomposition A = s*alpha + (1-s)*beta, pooled over runs (HiddenBench); change split with midpoint weights")
    lines, shift = [], []

    def parts(df):
        s = df.all_stated.mean()
        return s, df[df.all_stated == 1].acc.mean(), df[df.all_stated == 0].acc.mean(), df.acc.mean()
    for lin in (0, 1):
        for a, b in ((1, 4), (1, 2), (2, 3), (3, 4)):
            da, db = chain(R, name("g", a, lin)), chain(R, name("g", b, lin))
            (s0, a0, b0, A0), (s1, a1, b1, A1) = parts(da), parts(db)
            share = (s1 - s0) * ((a0 + a1) / 2 - (b0 + b1) / 2)
            al = (s0 + s1) / 2 * (a1 - a0)
            be = (1 - (s0 + s1) / 2) * (b1 - b0)
            assert abs(share + al + be - (A1 - A0)) < 1e-9
            # bootstrap over questions
            qs = sorted(set(da.question))
            ga, gb = {q: g for q, g in da.groupby("question")}, {q: g for q, g in db.groupby("question")}
            bs = []
            for _ in range(BOOT):
                pick = RNG.choice(qs, len(qs))
                xa, xb = pd.concat([ga[q] for q in pick]), pd.concat([gb[q] for q in pick])
                (t0, c0, e0, _), (t1, c1, e1, _) = parts(xa), parts(xb)
                bs.append(((t1 - t0) * ((c0 + c1) / 2 - (e0 + e1) / 2), (t0 + t1) / 2 * (c1 - c0), (1 - (t0 + t1) / 2) * (e1 - e0)))
            lo, hi = np.nanpercentile(np.array(bs), [2.5, 97.5], axis=0)
            say(f"lineage {lin + 1} G{a}->G{b}: dA", A1 - A0, "sharing term", share, (lo[0], hi[0]), "alpha term", al, (lo[1], hi[1]), "beta term", be, (lo[2], hi[2]),
                "| s", (s0, s1), "alpha", (a0, a1), "beta", (b0, b1))
            if (a, b) == (1, 4):
                iv = lambda i: "{\\scriptsize[" + sg(lo[i]) + ", " + sg(hi[i]) + "]}"
                shift.append([(sg(A1 - A0), ""), (sg(share), iv(0)), (sg(al), iv(1)), (sg(be), iv(2))])
            lines.append(f"Lineage {lin + 1}, $G_{a} \\to G_{b}$ & {sg(A1 - A0)} & {sg(share)} & [{sg(lo[0])}, {sg(hi[0])}] & {sg(al)} & {sg(be)} \\\\")
        if lin == 0:
            lines.append("\\midrule")
    write("x_decomposition.tex", lines)
    names = ["$\\Delta A$", "Sharing", "Use", "Incomplete"]
    write("x_shift.tex", [f"{names[k]} & {shift[0][k][0]} & {shift[0][k][1]} & {shift[1][k][0]} & {shift[1][k][1]} \\\\" + ("\n\\midrule" if k == 0 else "") for k in range(4)])
    say("\n== headroom of perfect sharing (1-s)*(alpha-beta), and ceiling terms, pooled over runs")
    solo = R[R.source == "baseline_full_info"].acc.mean()
    for lab, model in MODELS[1:9]:
        s, al, be, acc = parts(chain(R, model))
        say(model, "A", acc, "s", s, "alpha", al, "beta", be, "headroom", (1 - s) * (al - be), "A if s=1", al, "solo pi", solo, "delta=pi-alpha", solo - al)


# ------------------------------------------------------------------ 2. accuracy by missing facts (run) and by available facts (agent)
def dose() -> None:
    say("\n== accuracy by number of private facts never stated in the run (HiddenBench, pooled over runs; n runs)")
    lines = []
    X = RD.merge(R[["source", "model", "benchmark", "copies", "seed", "question", "acc"]].rename(columns={"acc": "acc_run"}), on=["source", "model", "benchmark", "copies", "seed", "question"])
    for lab, model in MODELS[:13]:
        df = chain(X, model)
        cells = []
        for m in (0, 1, 2):
            sub = df[df.facts_missing == m] if m < 2 else df[df.facts_missing >= 2]
            cells.append((len(sub) / len(df), sub.acc_run.mean() if len(sub) else float("nan"), len(sub)))
        say(model, "missing 0 / 1 / 2+: (share, acc, n)", cells)
        lines.append(f"{lab} & " + " & ".join(f"{f2(c[0])} & {f2(c[1])}" for c in cells) + " \\\\")
    write("x_missing.tex", lines)

    say("\n== per-agent accuracy by number of private facts available to the agent before its last turn (4-fact questions)")
    say("   available = given to the agent, or written word for word by another agent in rounds 1-2; (acc, se over questions, n agents)")
    lines = []
    A4 = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench")]
    rows = [("Untrained, facts given (dial)", A4[(A4.model == BASE) & (A4.source.isin(["chain", "dial"])) & (A4.seed.isin([6, 7]))], "own")]
    rows += [(f"$G_{g}$, lineage {lin + 1}", chain(A4, name("g", g, lin)), "avail") for lin in (0, 1) for g in range(1, 5)]
    rows += [(f"Stale control of $G_{g}$, lineage {lin + 1}", chain(A4, name("ctrl", g, lin)), "avail") for lin in (0, 1) for g in (2, 3)]
    for lab, df, col in rows:
        cells = []
        for m in (1, 2, 3, 4):
            sub = df[df[col] == m]
            se = ms(perq(sub, "correct"))[1] if len(sub) else float("nan")
            cells.append((sub.correct.mean() if len(sub) else float("nan"), se, len(sub)))
        say(lab, [(c[0], c[1], c[2]) for c in cells], "share of agents with all 4:", (df[col] == 4).mean())
        # the share of agents with all four is not defined for the dial row, where the number of facts is assigned
        lines.append(f"{lab} & " + " & ".join(f"{f2(c[0])} {{\\scriptsize({c[2]})}}" if c[2] >= 20 else "--" for c in cells) + f" & {f2((df[col] == 4).mean()) if col == 'avail' else '--'} \\\\")
        if lab.startswith("Untrained") or lab == "$G_4$, lineage 1" or lab == "$G_4$, lineage 2":
            lines.append("\\midrule")
    write("x_dose.tex", lines[:-1] if lines[-1] == "\\midrule" else lines)
    # accuracy by available facts under the tolerant criterion
    say("   tolerant criterion (avail_soft):")
    for lab, df, col in rows[1:]:
        say(lab, [(df[df.avail_soft == m].correct.mean(), int((df.avail_soft == m).sum())) for m in (1, 2, 3, 4)], "share with all 4:", (df.avail_soft == 4).mean())
    # G4 minus G1 accuracy at 4 and at 3 available facts, paired by question
    for lin in (0, 1):
        g1, g4 = chain(A4, name("g", 1, lin)), chain(A4, name("g", 4, lin))
        for m in (4, 3):
            say(f"lineage {lin + 1}: accuracy | avail={m}, G4 - G1 paired by question", diff(perq(g1[g1.avail == m], "correct"), perq(g4[g4.avail == m], "correct")))
        say(f"lineage {lin + 1}: share of agents with all 4 available G1, G4", (g1.avail == 4).mean(), (g4.avail == 4).mean(),
            "mean available", g1.avail.mean(), g4.avail.mean())
    # reweighting test: predict each generation's accuracy from G1's curve and its own distribution of available facts
    say("\n== reweighting: accuracy predicted from a fixed curve f(m) and each model's own distribution of available facts (4-fact questions)")
    for lin in (0, 1):
        ref = chain(A4, name("g", 1, lin))
        f = {m: ref[ref.avail == m].correct.mean() for m in (1, 2, 3, 4)}
        pooled = pd.concat([chain(A4, name("g", g, lin)) for g in range(1, 5)])
        fp = {m: pooled[pooled.avail == m].correct.mean() for m in (1, 2, 3, 4)}
        for kind, g in [("g", 2), ("g", 3), ("g", 4), ("ctrl", 2), ("ctrl", 3)]:
            df = chain(A4, name(kind, g, lin))
            p = {m: (df.avail == m).mean() for m in (1, 2, 3, 4)}
            say(f"lineage {lin + 1} {kind}{g}: observed", df.correct.mean(), "predicted from G1 curve", sum(p[m] * f[m] for m in p if p[m] > 0),
                "predicted from pooled curve", sum(p[m] * fp[m] for m in p if p[m] > 0), "distribution", p)


# ------------------------------------------------------------------ 3. redundancy: equivalent copies and the transmission model
def dial_cells(model, c, df):
    """Cell of the redundancy dial in the run or agent table df: c holders per fact, seeds 6 and 7."""
    if c == 1:
        return df[(df.source == "chain") & (df.model == model) & (df.benchmark == "hiddenbench") & (df.seed.isin([6, 7]))]
    return df[(df.source == "dial") & (df.model == model) & (df.copies == c)]


def redundancy() -> None:
    say("\n== redundancy-equivalent: copies c at which the untrained group matches a trained group with one holder (linear interpolation, bootstrap over questions)")
    cell = {(m, c): perq(dial_cells(m, c, R), "acc") for m in (BASE, f"{BASE}-g1-l0", f"{BASE}-g2-l0") for c in (1, 2, 3, 4)}
    qs = list(cell[BASE, 1].index)

    def c_eq(pick, model):
        f = [cell[BASE, c].reindex(pick).mean() for c in (1, 2, 3, 4)]
        y = cell[model, 1].reindex(pick).mean()
        for i in range(3):
            if f[i] <= y <= f[i + 1]:
                return i + 1 + (y - f[i]) / (f[i + 1] - f[i])
        return 1.0 if y < f[0] else 4.0
    for model in (f"{BASE}-g1-l0", f"{BASE}-g2-l0"):
        bs = [c_eq(RNG.choice(qs, len(qs)), model) for _ in range(BOOT)]
        say(model, "equivalent copies", c_eq(qs, model), "95% bootstrap", tuple(np.percentile(bs, [2.5, 97.5])))

    say("\n== transmission model on the 4-fact questions: f(m) = untrained accuracy with m facts given; a fact not held reaches an agent")
    say("   from each of its c holders independently with probability q; q fitted at c=1, predictions at c=2,3,4 are out of sample")
    A4 = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench")]
    f = {c: dial_cells(BASE, c, A4).correct.mean() for c in (1, 2, 3, 4)}
    say("f(m)", f)

    def predict(q, c):
        r = 1 - (1 - q) ** c  # a missing fact arrives
        k = 4 - c
        return sum(math.comb(k, j) * r ** j * (1 - r) ** (k - j) * f[c + j] for j in range(k + 1))
    lines = []
    for model, lab in ((f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        obs = {c: dial_cells(model, c, A4).correct.mean() for c in (1, 2, 3, 4)}
        se = {c: ms(perq(dial_cells(model, c, A4), "correct"))[1] for c in (1, 2, 3, 4)}
        grid = np.linspace(0, 1, 2001)
        q = float(grid[np.argmin([abs(predict(x, 1) - obs[1]) for x in grid])])
        pred = {c: predict(q, c) for c in (1, 2, 3, 4)}
        # measured arrival rate of a fact the agent does not hold (word for word, tolerant)
        emp = {}
        for c in (1, 2, 3):
            d = dial_cells(model, c, A4)
            emp[c] = (((d.avail - d.own).sum()) / ((4 - d.own).sum()), ((d.avail_soft - d.own).sum()) / ((4 - d.own).sum()))
        say(model, "q", q, "observed", obs, "se", se, "predicted", pred, "measured arrival of a missing fact (hard, soft) by c", emp,
            "model arrival by c", {c: 1 - (1 - q) ** c for c in (1, 2, 3)})
        lines.append(f"{lab}, data & " + " & ".join(mse(obs[c], se[c]) for c in (1, 2, 3, 4)) + " \\\\")
        lines.append(f"{lab}, model & " + " & ".join(("\\textit{" + f3(pred[c]) + "}" if c == 1 else f3(pred[c])) for c in (1, 2, 3, 4)) + " \\\\")
    write("x_model.tex", lines)
    say("\n== dial: sharing and tokens by copies")
    lines = []
    for model, lab in ((BASE, "$G_0$"), (f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        row = []
        for col in ("majority", "all_stated", "all_stated_soft", "total_tokens"):
            v = [ms(perq(dial_cells(model, c, R), col))[0] for c in (1, 2, 3, 4)]
            say(model, col, v)
            row.append(" & ".join((f"{x / 1000:.1f}" if col == "total_tokens" else f2(x)) for x in v))
        lines.append(f"{lab} & " + " & ".join(row) + " \\\\")
    write("x_dial_more.tex", lines)


# ------------------------------------------------------------------ 4. records
def records() -> None:
    say("\n== full results with standard errors over questions")
    for bench, fn in (("hiddenbench", "x_full_hb.tex"), ("splitbench_heldout", "x_full_sb.tex")):
        lines = []
        for lab, model in MODELS:
            df = chain(R, model, bench)
            v = {c: ms(perq(df, c)) for c in ("acc", "majority", "any", "all_stated", "all_stated_soft", "herd_wrong", "total_tokens")}
            say(bench, model, len(df), v)
            lines.append(f"{lab} & {len(df)} & " + " & ".join(mse(*v[c]) for c in ("acc", "majority", "any", "all_stated", "all_stated_soft", "herd_wrong")) + f" & {v['total_tokens'][0] / 1000:.1f} \\\\")
            if model in (BASE, name("g", 4, 0), name("g", 4, 1), name("ctrl", 3, 1)):
                lines.append("\\midrule")
        write(fn, lines)

    say("\n== per-seed accuracy (HiddenBench), and the spread over seeds")
    lines = []
    for lab, model in MODELS:
        df = chain(R, model)
        by = df.groupby("seed").acc.mean()
        sh = df.groupby("seed").all_stated.mean()
        say(model, "acc by seed", dict(by.round(4)), "sd", by.std(ddof=1), "shared by seed", dict(sh.round(4)))
        lines.append(f"{lab} & " + " & ".join(f3(by[s]) for s in (6, 7, 8, 9)) + f" & {f3(by.std(ddof=1))} & " + " & ".join(f2(sh[s]) for s in (6, 7, 8, 9)) + " \\\\")
        if model in (BASE, name("g", 4, 0), name("g", 4, 1), name("ctrl", 3, 1)):
            lines.append("\\midrule")
    write("x_seeds.tex", lines)

    say("\n== rounds: share of private facts on the table after each round (word for word), first-turn behaviour, turn accuracy")
    lines = []
    for lab, model in MODELS[:13]:
        rd, ag = chain(RD, model), chain(A, model)
        cov = [rd[f"facts_after_round{i}"].mean() for i in (1, 2, 3)]
        own1 = ag.own_stated_turn1.dropna().mean()
        ans1 = ag.answer_turn1.mean()
        t = [ag[f"correct_turn{i}"].mean() for i in (1, 2, 3)]
        tok = [ag[f"completion_tokens_turn{i}"].mean() for i in (1, 2, 3)]
        say(model, "facts after round 1,2,3", cov, "own facts all stated in first turn", own1, "answer in first turn", ans1, "correct at turn 1,2,3", t, "completion tokens per agent turn", tok,
            "final correct", ag.correct.mean())
        lines.append(f"{lab} & {f2(own1)} & {f2(ans1)} & " + " & ".join(f2(x) for x in cov) + " & " + " & ".join(f2(x) for x in t) + " & " + " & ".join(f"{x:.0f}" for x in tok) + " \\\\")
        if model in (BASE, name("g", 4, 0), name("g", 4, 1)):
            lines.append("\\midrule")
    write("x_rounds.tex", lines)

    say("\n== confidence: mean stated confidence of correct and wrong final answers; share of answers with confidence >= 0.8")
    lines = []
    for lab, model in MODELS[:13]:
        ag = chain(A, model)
        ag = ag[pd.to_numeric(ag.confidence, errors="coerce").between(0, 1)].assign(confidence=lambda d: pd.to_numeric(d.confidence))
        c1, c0 = ag[ag.correct == 1].confidence.mean(), ag[ag.correct == 0].confidence.mean()
        hi = ag[ag.confidence >= 0.8]
        say(model, "n", len(ag), "conf correct", c1, "conf wrong", c0, "acc when conf>=.8", hi.correct.mean(), "share conf>=.8", len(hi) / len(ag), "acc when conf<.8", ag[ag.confidence < 0.8].correct.mean())
        lines.append(f"{lab} & {f2(c1)} & {f2(c0)} & {f2(len(hi) / len(ag))} & {f2(hi.correct.mean())} & {f2(ag[ag.confidence < 0.8].correct.mean())} \\\\")
        if model in (BASE, name("g", 4, 0), name("g", 4, 1)):
            lines.append("\\midrule")
    write("x_confidence.tex", lines)

    say("\n== questions with three and with four private facts; the seat without a private fact")
    lines = []
    for lab, model in MODELS[:9]:
        df, ag = chain(R, model), chain(A, model)
        v = [df[df.n_facts == k].acc.mean() for k in (4, 3)] + [df[df.n_facts == k].all_stated.mean() for k in (4, 3)]
        three = ag[ag.n_facts == 3]
        seat = [three[three.own == 1].correct.mean(), three[three.own == 0].correct.mean()]
        seats = [ag[(ag.n_facts == 4) & (ag.seat == s)].correct.mean() for s in range(4)]
        say(model, "acc 4-fact, 3-fact; shared 4-fact, 3-fact", v, "3-fact questions: holders, the seat without a private fact", seat, "4-fact by seat", seats)
        lines.append(f"{lab} & " + " & ".join(f2(x) for x in v + seat + seats) + " \\\\")
    write("x_nfacts.tex", lines)

    say("\n== questions: how many are (almost) always or never solved; agreement of the two lineages; relation to the solo reference")
    solo = perq(R[R.source == "baseline_full_info"], "acc")
    lines = []
    for g in range(0, 5):
        row = [f"$G_{g}$"]
        qa = [perq(chain(R, name("g", g, lin)), "acc") for lin in (0, 1)]
        for lin in (0, 1):
            q = qa[lin]
            row += [str(int((q >= 0.9).sum())), str(int((q <= 0.25).sum())), f2(np.corrcoef(q, solo.reindex(q.index))[0, 1])]
            say(f"G{g} l{lin}: questions with acc>=.9", int((q >= 0.9).sum()), "acc<=.25", int((q <= 0.25).sum()), "corr with solo", np.corrcoef(q, solo.reindex(q.index))[0, 1],
                "hard questions", list(q[q <= 0.25].index))
            if g == 0:
                row += ["--"]
                break
        if g:
            r = np.corrcoef(qa[0], qa[1])[0, 1]
            say(f"G{g}: correlation of per-question accuracy between lineages", r)
            row.append(f2(r))
            lines.append(" & ".join(row) + " \\\\")
        else:
            lines.append(" & ".join(row[:4] + ["--", "--", "--", "--"]) + " \\\\")
    write("x_questions.tex", lines)
    say("solo full-info: questions below .75:", dict(solo[solo < 0.75].round(2)))
    hard = {lin: set(perq(chain(R, name("g", 4, lin)), "acc").pipe(lambda q: q[q <= 0.25]).index) for lin in (0, 1)}
    say("G4 questions with acc<=.25 in both lineages", sorted(hard[0] & hard[1]), "solo on them", dict(solo.reindex(sorted(hard[0] & hard[1])).round(2)))
    # share of the G4 error mass carried by the worst questions
    for lin in (0, 1):
        q = (1 - perq(chain(R, name("g", 4, lin)), "acc")).sort_values(ascending=False)
        say(f"G4 lineage {lin + 1}: share of all errors on the 10 worst questions", q.head(10).sum() / q.sum(), "on the 5 worst", q.head(5).sum() / q.sum())

    say("\n== inference-time baseline: untrained agents with the fact-forwarding tool (2 rounds)")
    ff = R[R.source == "baseline_ff"]
    say({c: ms(perq(ff, c)) for c in ("acc", "majority", "any", "all_stated", "all_stated_soft", "total_tokens")}, "runs", len(ff), "seeds", sorted(ff.seed.unique()))
    for lin in (0, 1):
        say(f"G1 lineage {lin + 1} minus forwarding tool", diff(perq(ff, "acc"), perq(chain(R, name("g", 1, lin)), "acc")))

    say("\n== training records")
    lines = []
    order = [("G1", "$G_1$"), ("G2", "$G_2$"), ("G3", "$G_3$"), ("G4", "$G_4$"), ("control", "Stale control")]
    final = TL[TL.step > 200].groupby("model").nll.mean()
    first = TL[TL.step <= 20].groupby("model").nll.mean()
    secs = TL.groupby("model").elapsed_s.max()
    say("mean logged loss, steps <=20 and >200; minutes", {m: (first[m], final[m], secs[m] / 60) for m in final.index})
    for key, lab in order:
        for lin in (1, 2):
            t = TR[(TR.generation == key) & (TR.lineage == lin)].iloc[0]
            served = f"{BASE}-{'ctrl' if key == 'control' else key.lower()}-l{lin - 1}"
            src = "$G_0$" if t.sampled_from == BASE else f"$G_{t.sampled_from.split('-g')[1][0]}$"
            say(dict(t))
            lines.append(f"{lab}, lineage {lin} & {src} & {t.first_turns_pass:,} / {t.first_turns_sampled:,} & {f3(t.pass_rate)} & {t.first_turn_rows:,} & {t.answer_rows} & "
                         f"{t.trained_tokens_first_turn / 1000:.0f} & {f2(first[served])} & {f2(final[served])} \\\\")
    write("x_training.tex", lines)

    solo4 = R[R.source == "baseline_full_info"]
    say("\n== solo full-information reference by number of private facts", {k: ms(perq(solo4[solo4.n_facts == k], "acc")) for k in (3, 4)},
        "own-facts-only", {k: ms(perq(R[(R.source == "baseline_pool") & (R.n_facts == k)], "acc")) for k in (3, 4)})
    say("\n== minimal detectable difference (two-sided 5%, power 80%): 2.8 x se of the paired difference")
    for lin in (0, 1):
        d = diff(perq(chain(R, name("g", 3, lin)), "acc"), perq(chain(R, name("g", 4, lin)), "acc"))
        say(f"lineage {lin + 1} G4-G3 accuracy se", d[1], "MDD", 2.8 * d[1])


# ------------------------------------------------------------------ 5. invariance of the curve a(m): generations against stale controls
def invariance() -> None:
    say("\n== invariance test (4-fact questions): one curve a(m) per lineage, pooled over G1-G4; observed minus predicted accuracy")
    say("   predicted = sum_m p_model(m) * a(m); 95% interval by bootstrap over questions (the curve is re-estimated in each resample)")
    A4 = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench") & (A.source == "chain")]
    lines = []
    for lin in (0, 1):
        gens = {g: chain(A4, name("g", g, lin)) for g in range(1, 5)}
        models = [(f"$G_{g}$", gens[g]) for g in range(1, 5)] + [(f"Stale control of $G_{g}$", chain(A4, name("ctrl", g, lin))) for g in (2, 3)]
        if lin == 0:
            models.append(("$G_2$ on 669 rows", chain(A4, f"{BASE}-g2m-l0")))
        qs = sorted(set(gens[1].question))

        def stat(pick):
            cnt = pd.Series(pick).value_counts()
            w = lambda df: df.question.map(cnt).fillna(0)
            pool = pd.concat(gens.values())
            pw = w(pool)
            f = {m: np.average(pool.correct[pool.avail == m], weights=pw[pool.avail == m]) if pw[pool.avail == m].sum() > 0 else np.nan for m in (1, 2, 3, 4)}
            out = []
            for _, df in models:
                ww = w(df)
                obs = np.average(df.correct, weights=ww)
                p = {m: ww[df.avail == m].sum() / ww.sum() for m in (1, 2, 3, 4)}
                pred = sum(p[m] * f[m] for m in p if p[m] > 0)
                a4 = np.average(df.correct[df.avail == 4], weights=ww[df.avail == 4])
                out.append((p[4], a4, obs, pred, obs - pred))
            return np.array(out), f
        est, f = stat(qs)
        bs = np.array([stat(list(RNG.choice(qs, len(qs))))[0] for _ in range(BOOT_CURVE)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        say(f"lineage {lin + 1} pooled curve a(m)", f)
        for i, (lab, df) in enumerate(models):
            say(f"lineage {lin + 1} {lab}: share with all 4", est[i, 0], "acc | all 4", est[i, 1], (lo[i, 1], hi[i, 1]), "observed", est[i, 2], "predicted", est[i, 3],
                "obs-pred", est[i, 4], (lo[i, 4], hi[i, 4]))
            lines.append(f"{lab}, lineage {lin + 1} & {f2(est[i, 0])} & {f3(est[i, 1])} & {f3(est[i, 2])} & {f3(est[i, 3])} & {sg(est[i, 4])} & [{sg(lo[i, 4])}, {sg(hi[i, 4])}] \\\\")
            if lab == "$G_4$":
                lines.append("\\cmidrule{1-7}")
        if lin == 0:
            lines.append("\\midrule")
        # paired contrasts at avail = 4, and the split of the gap between a generation and its control
        for g in (2, 3):
            s, c = gens[g], chain(A4, name("ctrl", g, lin))
            d = diff(perq(c[c.avail == 4], "correct"), perq(s[s.avail == 4], "correct"))
            ps, pc = [{m: (x.avail == m).mean() for m in (1, 2, 3, 4)} for x in (s, c)]
            expl = sum((ps[m] - pc[m]) * f[m] for m in (1, 2, 3, 4) if f[m] == f[m])
            say(f"lineage {lin + 1} G{g} minus its stale control: accuracy | all 4 available, paired", d, "| total gap", s.correct.mean() - c.correct.mean(),
                "explained by the distribution of available facts", expl, "remainder", s.correct.mean() - c.correct.mean() - expl)
    write("x_reweight.tex", lines)

    say("\n== facts given against facts read (4-fact questions, lineage 1): accuracy with every fact given (c=4) minus accuracy of agents")
    say("   that hold one fact and could read the other three (c=1, avail=4), paired by question")
    A4d = A[(A.n_facts == 4) & (A.benchmark == "hiddenbench")]
    for model in (f"{BASE}-g1-l0", f"{BASE}-g2-l0"):
        given = A4d[(A4d.source == "dial") & (A4d.model == model) & (A4d.copies == 4)]
        read = chain(A4d, model)
        read = read[read.avail == 4]
        say(model, "given", given.correct.mean(), "read", read.correct.mean(), "read - given paired", diff(perq(given, "correct"), perq(read, "correct")))
        for c in (2, 3):
            d = A4d[(A4d.source == "dial") & (A4d.model == model) & (A4d.copies == c)]
            say(model, f"c={c}: accuracy | all 4 available", d[d.avail == 4].correct.mean(), "share", (d.avail == 4).mean())
    unt = A4d[(A4d.model == BASE) & (A4d.source == "dial") & (A4d.copies == 4)]
    say("untrained, every fact given (c=4)", unt.correct.mean())

    say("\n== third round: facts stated after rounds 1 and 3, and accuracy at turn 2 and at the final answer")
    for lab, model in MODELS[1:9]:
        ag, rd = chain(A, model), chain(RD, model)
        say(model, "facts after round 1 / 3", rd.facts_after_round1.mean(), rd.facts_after_round3.mean(), "correct at turn 2 / final", ag.correct_turn2.mean(), ag.correct.mean(),
            "agents that change answer between turn 2 and final: to right", ((ag.correct_turn2 == 0) & (ag.correct == 1)).mean(), "to wrong", ((ag.correct_turn2 == 1) & (ag.correct == 0)).mean())


decomposition()
dose()
invariance()
redundancy()
records()
(DATA / "numbers_analysis.txt").write_text("\n".join(LOG) + "\n", encoding="utf8")
print("\n".join(LOG))
