"""Detailed tables: every question, every generation step, dial seeds, distribution of available facts, wrong
answers, held-out SplitBench and harvest runs.

Usage:  python analysis/paper_records.py
Reads paper/data/{runs,agents,rounds,harvest}.csv. Writes paper/tables/y_*.tex and paper/data/numbers_records.txt.
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB = ROOT / "paper/data", ROOT / "paper/tables"
R, A, RD = pd.read_csv(DATA / "runs.csv"), pd.read_csv(DATA / "agents.csv"), pd.read_csv(DATA / "rounds.csv")
BASE = "qwen3.5-4b"
LOG = []
HB, SB = "hiddenbench", "splitbench_heldout"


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


def name(kind, gen, lin):
    return BASE if gen == 0 else f"{BASE}-{kind}{'' if (kind, gen) == ('ctrl', 2) else gen}-l{lin}"


def chain(df, model, bench=HB):
    return df[(df.source == "chain") & (df.model == model) & (df.benchmark == bench)]


def perq(df, col):
    return df.groupby("question")[col].mean()


def diff(a, b):
    d = (b - a).dropna()
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d)), len(d)


f3 = lambda x: "--" if x != x else (f"{x:.3f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.3f}")
f2 = lambda x: "--" if x != x else (f"{x:.2f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.2f}")
pm = lambda m, s: f"${'+' if m >= 0 else '-'}{f3(abs(m))}_{{\\pm {f3(s)}}}$"
MODELS = [("Untrained ($G_0$)", BASE)] + [(f"$G_{g}$, lineage {lin + 1}", name("g", g, lin)) for lin in (0, 1) for g in range(1, 5)] + \
    [(f"Stale control of $G_{g}$, lineage {lin + 1}", name("ctrl", g, lin)) for lin in (0, 1) for g in (2, 3)]
BREAK = (BASE, name("g", 4, 0), name("g", 4, 1))


def write(fn, lines):
    (TAB / fn).write_text("\n".join(lines) + "\n", encoding="utf8")


# ------------------------------------------------------------------ every question
def per_question():
    say("\n== per-question accuracy (HiddenBench)")
    solo = perq(R[R.source == "baseline_full_info"], "acc")
    own = perq(R[R.source == "baseline_pool"], "acc")
    k = R[R.benchmark == HB].groupby("question").n_facts.first()
    cols = {(g, lin): perq(chain(R, name("g", g, lin)), "acc") for g in range(5) for lin in (0, 1)}
    ctrl = {lin: perq(chain(R, name("ctrl", 3, lin)), "acc") for lin in (0, 1)}
    sh = {lin: perq(chain(R, name("g", 4, lin)), "all_stated") for lin in (0, 1)}
    qs = sorted(k.index)
    rows = []
    for q in qs:
        two = lambda d: f"{f2(d[0][q])}/{f2(d[1][q])}"
        rows.append(f"{int(q[3:])} & {k[q]} & {f2(solo[q])} & {f2(own[q])} & {f2(cols[0, 0][q])} & " + " & ".join(two({0: cols[g, 0], 1: cols[g, 1]}) for g in range(1, 5)) +
                    f" & {two(ctrl)} & {two(sh)} \\\\")
        say(q, "K", k[q], "solo", solo[q], "own", own[q], "G0", cols[0, 0][q], [(cols[g, 0][q], cols[g, 1][q]) for g in range(1, 5)], "ctrl3", (ctrl[0][q], ctrl[1][q]), "shared G4", (sh[0][q], sh[1][q]))
    write("y_perq_a.tex", rows[:33])
    write("y_perq_b.tex", rows[33:])


# ------------------------------------------------------------------ generation steps and stale contrasts in full
def steps():
    say("\n== every generation step, paired by question")
    lines = []
    for bench, lab in ((HB, "HB"), (SB, "SB")):
        for lin in (0, 1):
            for g in range(1, 5):
                a, b = chain(R, name("g", g - 1, lin), bench), chain(R, name("g", g, lin), bench)
                d = {c: diff(perq(a, c), perq(b, c)) for c in ("acc", "majority", "any", "all_stated", "all_stated_soft", "total_tokens")}
                say(bench, f"lineage {lin + 1} G{g}-G{g - 1}", d)
                lines.append(f"{lab}, lineage {lin + 1}, $G_{g} - G_{g - 1}$ & " + " & ".join(pm(*d[c][:2]) for c in ("acc", "majority", "any", "all_stated", "all_stated_soft")) +
                             f" & ${d['total_tokens'][0] / 1000:+.1f}_{{\\pm {d['total_tokens'][1] / 1000:.1f}}}$ \\\\")
            lines.append("\\midrule")
    write("y_steps.tex", lines[:-1])

    lines = []
    for bench, lab in ((HB, "HB"), (SB, "SB")):
        for col, cl in (("acc", "accuracy"), ("all_stated", "shared")):
            for gen in (2, 3):
                for lin in (0, 1):
                    s, c, p = [perq(chain(R, name(k, g, lin), bench), col) for k, g in (("g", gen), ("ctrl", gen), ("g", gen - 1))]
                    lines.append(f"{lab}, {cl}, $G_{gen}$, lineage {lin + 1} & {f3(p.mean())} & {f3(s.mean())} & {f3(c.mean())} & {pm(*diff(c, s)[:2])} & {pm(*diff(p, s)[:2])} & {pm(*diff(p, c)[:2])} \\\\")
            lines.append("\\midrule")
    write("y_stale_full.tex", lines[:-1])
    lines = []
    for bench, lab in ((HB, "HiddenBench"), (SB, "Held-out SplitBench")):
        m, c, s, p = [chain(R, x, bench) for x in (f"{BASE}-g2m-l0", f"{BASE}-ctrl-l0", f"{BASE}-g2-l0", f"{BASE}-g1-l0")]
        for col, cl in (("acc", "accuracy"), ("all_stated", "shared")):
            lines.append(f"{lab}, {cl} & {f3(perq(p, col).mean())} & {f3(perq(s, col).mean())} & {f3(perq(m, col).mean())} & {f3(perq(c, col).mean())} & "
                         f"{pm(*diff(perq(c, col), perq(m, col))[:2])} & {pm(*diff(perq(s, col), perq(m, col))[:2])} \\\\")
    write("y_matched.tex", lines)


# ------------------------------------------------------------------ dial: paired contrasts, seeds
def dial():
    say("\n== dial: paired contrasts and seeds")
    def cell(model, c, df=R):
        return df[(df.source == "chain") & (df.model == model) & (df.benchmark == HB) & (df.seed.isin([6, 7]))] if c == 1 else df[(df.source == "dial") & (df.model == model) & (df.copies == c)]
    lines = []
    for model, lab in ((f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        one = perq(cell(model, 1), "acc")
        d = [diff(perq(cell(BASE, c), "acc"), one) for c in (1, 2, 3, 4)] + [diff(perq(cell(model, 4), "acc"), one)]
        say(model, d)
        lines.append(f"{lab} with one holder, minus & " + " & ".join(pm(*x[:2]) for x in d) + " \\\\")
    write("y_dialpairs.tex", lines)
    lines = []
    for model, lab in ((BASE, "$G_0$"), (f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        for seed in (6, 7):
            v = [cell(model, c)[lambda d: d.seed == seed].acc.mean() for c in (1, 2, 3, 4)]
            w = [cell(model, c)[lambda d: d.seed == seed].all_stated.mean() for c in (1, 2, 3, 4)]
            lines.append(f"{lab}, seed {seed} & " + " & ".join(f3(x) for x in v) + " & " + " & ".join(f2(x) for x in w) + " \\\\")
    write("y_dialseeds.tex", lines)
    # arrival of facts by copies
    lines = []
    A4 = A[(A.n_facts == 4) & (A.benchmark == HB)]
    for model, lab in ((BASE, "$G_0$"), (f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        row = []
        for c in (1, 2, 3):
            d = cell(model, c, A4)
            row.append((((d.avail - d.own).sum()) / ((4 - d.own).sum()), ((d.avail_soft - d.own).sum()) / ((4 - d.own).sum()), (d.avail == 4).mean(), d[d.avail == 4].correct.mean() if (d.avail == 4).sum() >= 20 else float("nan")))
        say(model, "arrival hard/soft, share all 4, acc|all 4, by c=1,2,3", row)
        lines.append(f"{lab} & " + " & ".join(f2(r[0]) for r in row) + " & " + " & ".join(f2(r[1]) for r in row) + " & " + " & ".join(f2(r[2]) for r in row) + " & " + " & ".join(f2(r[3]) for r in row) + " \\\\")
    write("y_arrival.tex", lines)


# ------------------------------------------------------------------ distribution of available facts
def distribution():
    say("\n== distribution of available facts p_g(m), 4-fact questions, word for word and tolerant")
    A4 = A[(A.n_facts == 4) & (A.benchmark == HB)]
    lines = []
    for lab, model in MODELS:
        d = chain(A4, model)
        p = [(d.avail == m).mean() for m in (1, 2, 3, 4)]
        ps = [(d.avail_soft == m).mean() for m in (1, 2, 3, 4)]
        say(model, p, d.avail.mean(), ps, d.avail_soft.mean())
        lines.append(f"{lab} & " + " & ".join(f3(x) for x in p) + f" & {d.avail.mean():.2f} & " + " & ".join(f3(x) for x in ps) + f" & {d.avail_soft.mean():.2f} \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_pm.tex", lines)
    lines = []
    for lab, model in MODELS[1:]:
        d = chain(A4, model)
        cells = [(d[d.avail_soft == m].correct.mean(), int((d.avail_soft == m).sum())) for m in (2, 3, 4)]
        lines.append(f"{lab} & " + " & ".join(f"{f2(c[0])} {{\\scriptsize({c[1]})}}" if c[1] >= 20 else "--" for c in cells) + " \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_dose_soft.tex", lines)


# ------------------------------------------------------------------ wrong answers
def wrong():
    say("\n== wrong answers: the decoy is the most frequent answer of solo agents that see only their own facts, when it is wrong")
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
    pool = A[A.source == "baseline_pool"].assign(p=lambda d: d.pred.map(norm))
    decoy = {}
    for q, g in pool.groupby("question"):
        top = g.p.value_counts()
        if len(top) and g[g.p == top.index[0]].correct.mean() == 0 and top.index[0] not in ("", "nan"):
            decoy[q] = top.index[0]
    say("questions with a decoy", len(decoy), "of", pool.question.nunique())
    lines = []
    for lab, model in MODELS:
        d = chain(A, model).assign(p=lambda x: x.pred.map(norm))
        d = d[d.question.isin(decoy)]
        on = d.p == d.question.map(decoy)
        wrongs = d[d.correct == 0]
        none = wrongs.p.isin(["", "nan"]).mean()
        say(model, "answers on decoy", on.mean(), "wrong", (d.correct == 0).mean(), "share of wrong on decoy", on[d.correct == 0].mean(), "no answer among wrong", none)
        lines.append(f"{lab} & {f2((d.correct == 0).mean())} & {f2(on.mean())} & {f2(on[d.correct == 0].mean())} & {f2(1 - on[d.correct == 0].mean() - none)} & {f2(none)} \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_wrong.tex", lines)


# ------------------------------------------------------------------ SplitBench records
def splitbench():
    say("\n== held-out SplitBench by round")
    lines = []
    for lab, model in MODELS:
        rd, ag = chain(RD, model, SB), chain(A, model, SB)
        cov = [rd[f"facts_after_round{i}"].mean() for i in (1, 2, 3)]
        own1, ans1 = ag.own_stated_turn1.dropna().mean(), ag.answer_turn1.mean()
        t = [ag[f"correct_turn{i}"].mean() for i in (1, 2, 3)]
        tok = [ag[f"completion_tokens_turn{i}"].mean() for i in (1, 2, 3)]
        say(model, own1, ans1, cov, t, tok)
        lines.append(f"{lab} & {f2(own1)} & {f2(ans1)} & " + " & ".join(f2(x) for x in cov) + " & " + " & ".join(f2(x) for x in t) + " & " + " & ".join(f"{x:.0f}" for x in tok) + " \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_sb_rounds.tex", lines)
    say("\n== held-out SplitBench by number of private facts (19 / 6 / 6 questions with 4 / 6 / 8)")
    lines = []
    for lab, model in MODELS[:9]:
        d = chain(R, model, SB)
        v = [d[d.n_facts == k].acc.mean() for k in (4, 6, 8)] + [d[d.n_facts == k].all_stated.mean() for k in (4, 6, 8)] + [d[d.n_facts == k].facts_stated.mean() for k in (4, 6, 8)]
        say(model, v, dict(d.groupby("n_facts").question.nunique()))
        lines.append(f"{lab} & " + " & ".join(f2(x) for x in v) + " \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_sb_k.tex", lines[:-1] if lines[-1] == "\\midrule" else lines)
    say("\n== held-out SplitBench: terms of the run-level identity")
    lines = []
    for lab, model in MODELS[1:]:
        d = chain(R, model, SB)
        s, al, be = d.all_stated.mean(), d[d.all_stated == 1].acc.mean(), d[d.all_stated == 0].acc.mean()
        say(model, s, al, be, int((d.all_stated == 0).sum()))
        lines.append(f"{lab} & {f3(d.acc.mean())} & {f3(s)} & {f3(al)} & {f3(be) if (d.all_stated == 0).sum() >= 10 else '--'} & {int((d.all_stated == 0).sum())} \\\\")
        if model in BREAK:
            lines.append("\\midrule")
    write("y_sb_terms.tex", lines)


# ------------------------------------------------------------------ harvest on the training tasks
def harvest():
    say("\n== harvest runs on the training tasks: share of runs in which some agent is right (never used for training)")
    lines = []
    rows = [("$G_0$ (rows of $G_1$)", "harvest_g0_free3_splitbench"), ("$G_0$ (rows of the stale control)", "harvest_g0_free3b_splitbench"), ("$G_0$, fact-forwarding protocol", "harvest_g0_forwarding_splitbench"),
            ("$G_1$, lineage 1", "harvest_g1_free3_splitbench"), ("$G_1$, lineage 2", "harvest_g1_l1_free3_splitbench"), ("$G_2$, lineage 1", "harvest_g2_l0_free3_splitbench"),
            ("$G_2$, lineage 2", "harvest_g2_l1_free3_splitbench"), ("$G_3$, lineage 1", "harvest_g3_l0_free3_splitbench"), ("$G_3$, lineage 2", "harvest_g3_l1_free3_splitbench")]
    H = pd.read_csv(DATA / "harvest.csv", dtype=str).set_index("log")
    for lab, stem in rows:
        out = [(H.loc[stem + suffix, "runs"], H.loc[stem + suffix, "any_right"]) for suffix in ("", "_control")]
        say(stem, out)
        lines.append(f"{lab} & {out[0][0]} & {out[0][1].lstrip('0') or '0'} & {out[1][0]} & {out[1][1].lstrip('0') if out[1][1].startswith('0') else out[1][1]} \\\\")
    write("y_harvest.tex", lines)


per_question()
steps()
dial()
distribution()
wrong()
splitbench()
harvest()
(DATA / "numbers_records.txt").write_text("\n".join(LOG) + "\n", encoding="utf8")
print("\n".join(LOG))
