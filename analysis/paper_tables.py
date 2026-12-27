"""Run-level tables: accuracy and sharing by generation, integration, stale-output control and redundancy dial.

Usage:  python analysis/paper_tables.py
Reads paper/data/runs.csv. Writes paper/tables/{chain_hiddenbench,chain_splitbench,integration,stale,dial,outcomes,soft}.tex
and paper/data/numbers.txt (plain-text dump of the same numbers).
Unit of analysis is the question: each question is averaged over its seeds first; +- is the standard error over
questions; differences are paired by question.
"""
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = pd.read_csv(ROOT / "paper/data/runs.csv")
TAB = ROOT / "paper/tables"
TAB.mkdir(parents=True, exist_ok=True)
LOG = []
BASE = "qwen3.5-4b"


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(clean(v) for v in x)
    return round(float(x), 4) if isinstance(x, float) else x


def say(*a):
    LOG.append(" ".join(str(clean(x)) for x in a))


def perq(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("question")[col].mean()


def ms(s: pd.Series) -> tuple:
    s = s.dropna()
    return s.mean(), s.std(ddof=1) / math.sqrt(len(s))


def diff(a: pd.Series, b: pd.Series) -> tuple:
    """b minus a, paired by question."""
    d = (b - a).dropna()
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d)), len(d)


def chain(model: str, bench: str = "hiddenbench") -> pd.DataFrame:
    return D[(D.source == "chain") & (D.model == model) & (D.benchmark == bench)]


def name(kind: str, gen: int, lin: int) -> str:
    return BASE if gen == 0 else f"{BASE}-{kind}{'' if (kind, gen) == ('ctrl', 2) else gen}-l{lin}"


f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if 0 <= x < 1 else f"{x:.3f}"
pm = lambda m, s: f"${'+' if m >= 0 else '-'}{f3(abs(m))}_{{\\pm {f3(s)}}}$"


def write(fn: str, body: str) -> None:
    (TAB / fn).write_text(body, encoding="utf8")


# ---------------------------------------------------------------- the chain by generation
def table_chain(bench: str, fn: str) -> None:
    cols = ["acc", "majority", "any", "all_stated", "total_tokens"]
    lines = []
    say(f"\n== chain on {bench} (per-question mean, se)")
    if bench == "hiddenbench":
        for src, lab in [("baseline_full_info", "One agent, every fact"), ("baseline_pool", "One agent, own facts only")]:
            df = D[D.source == src]
            m = [ms(perq(df, c))[0] for c in cols]
            lines.append(f"{lab} & {f3(m[0])} & -- & -- & -- & {m[4] / 4000:.1f} \\\\")
            say(src, {c: tuple(round(v, 4) for v in ms(perq(df, c))) for c in cols})
        lines.append("\\midrule")
    for gen in range(5):
        cells = []
        for c in cols:
            vals = []
            for lin in (0, 1):
                df = chain(name("g", gen, lin), bench)
                vals.append(ms(perq(df, c)))
                say(name("g", gen, lin), c, tuple(round(v, 4) for v in vals[-1]))
            fmt = (lambda v: f"{v / 1000:.1f}") if c == "total_tokens" else f3
            cells.append(fmt(vals[0][0]) if gen == 0 else f"{fmt(vals[0][0])} / {fmt(vals[1][0])}")
        lines.append(f"{'Untrained ($G_0$)' if gen == 0 else f'$G_{gen}$'} & " + " & ".join(cells) + " \\\\")
    write(fn, "\n".join(lines) + "\n")


# ---------------------------------------------------------------- sharing vs integration
def table_integration() -> None:
    solo = perq(D[D.source == "baseline_full_info"], "acc")
    say("\n== integration: group accuracy on runs with every fact stated vs solo full-information on the same questions")
    say("solo full-info overall", ms(solo))
    lines = []
    for gen in range(1, 5):
        row = [f"$G_{gen}$"]
        for lin in (0, 1):
            if lin:
                row.append("")
            df = chain(name("g", gen, lin))
            share = ms(perq(df, "all_stated"))
            g = perq(df[df.all_stated == 1], "acc")
            miss = ms(perq(df[df.all_stated == 0], "acc"))
            d = diff(solo.reindex(g.index), g)
            say(name("g", gen, lin), "share", share, "acc|all", ms(g), "acc|miss", miss, "solo same q", solo.reindex(g.index).mean(), "gap", d)
            row += [f3(share[0]), f3(g.mean()), f3(miss[0]), f3(solo.reindex(g.index).mean()), pm(d[0], d[1])]
        lines.append(" & ".join(row) + " \\\\")
    write("integration.tex", "\n".join(lines) + "\n")
    for lin in (0, 1):  # change from G1 to G4, paired
        a, b = chain(name("g", 1, lin)), chain(name("g", 4, lin))
        say(f"lineage {lin + 1} G4-G1: all_stated", diff(perq(a, "all_stated"), perq(b, "all_stated")), "acc", diff(perq(a, "acc"), perq(b, "acc")),
            "soft", diff(perq(a, "all_stated_soft"), perq(b, "all_stated_soft")))
        for g in range(1, 5):
            a, b = chain(name("g", g - 1, lin)), chain(name("g", g, lin))
            say(f"lineage {lin + 1} G{g}-G{g - 1}:", {c: tuple(round(v, 4) for v in diff(perq(a, c), perq(b, c))) for c in ("acc", "majority", "all_stated", "total_tokens")})


# ---------------------------------------------------------------- own output vs stale output
def table_stale() -> None:
    say("\n== own output vs stale output (self minus stale, paired)")
    lines = []
    for bench, blab in [("hiddenbench", "HB"), ("splitbench_heldout", "SB")]:
        for gen in (2, 3):
            row = [f"{blab}, $G_{gen}$"]
            for lin in (0, 1):
                s, c, p = chain(name("g", gen, lin), bench), chain(name("ctrl", gen, lin), bench), chain(name("g", gen - 1, lin), bench)
                for col in ("acc", "all_stated"):
                    d = diff(perq(c, col), perq(s, col))
                    say(bench, f"G{gen} l{lin}", col, "self", ms(perq(s, col)), "stale", ms(perq(c, col)), "parent", ms(perq(p, col)), "self-stale", d,
                        "stale-parent", diff(perq(p, col), perq(c, col)), "self-parent", diff(perq(p, col), perq(s, col)))
                    row.append(pm(d[0], d[1]))
            lines.append(" & ".join(row) + " \\\\")
        if bench == "hiddenbench":
            lines.append("\\midrule")
    write("stale.tex", "\n".join(lines) + "\n")
    for bench in ("hiddenbench", "splitbench_heldout"):
        m, c, s = chain(f"{BASE}-g2m-l0", bench), chain(f"{BASE}-ctrl-l0", bench), chain(f"{BASE}-g2-l0", bench)
        for col in ("acc", "all_stated"):
            say(bench, "matched-data G2 (669 rows)", col, ms(perq(m, col)), "minus stale", diff(perq(c, col), perq(m, col)), "full G2 minus matched", diff(perq(m, col), perq(s, col)))


# ---------------------------------------------------------------- redundancy dial
def table_dial() -> None:
    say("\n== redundancy dial (HiddenBench, seeds 6 and 7)")
    cell = {}
    for model in (BASE, f"{BASE}-g1-l0", f"{BASE}-g2-l0"):
        for c in (1, 2, 3, 4):
            df = D[(D.source == "chain") & (D.model == model) & (D.benchmark == "hiddenbench") & (D.seed.isin([6, 7]))] if c == 1 else \
                D[(D.source == "dial") & (D.model == model) & (D.copies == c)]
            cell[model, c] = df
            say(model, f"c={c}", "runs", len(df), {col: tuple(round(v, 4) for v in ms(perq(df, col))) for col in ("acc", "majority", "all_stated", "all_stated_soft", "total_tokens")})
    lines = []
    for model, lab in ((BASE, "$G_0$"), (f"{BASE}-g1-l0", "$G_1$"), (f"{BASE}-g2-l0", "$G_2$")):
        lines.append(lab + " & " + " & ".join(f"{f3(ms(perq(cell[model, c], 'acc'))[0])}$_{{\\pm {f3(ms(perq(cell[model, c], 'acc'))[1])}}}$" for c in (1, 2, 3, 4)) + " \\\\")
    lines.append("\\midrule")
    for model, lab in ((f"{BASE}-g1-l0", "$G_1 - G_0$"), (f"{BASE}-g2-l0", "$G_2 - G_0$")):
        ds = [diff(perq(cell[BASE, c], "acc"), perq(cell[model, c], "acc")) for c in (1, 2, 3, 4)]
        lines.append(lab + " & " + " & ".join(pm(d[0], d[1]) for d in ds) + " \\\\")
        say(lab, [tuple(round(v, 4) for v in d) for d in ds])
    write("dial.tex", "\n".join(lines) + "\n")
    for model in (f"{BASE}-g1-l0", f"{BASE}-g2-l0"):
        for c in (2, 3, 4):
            say(model, "c=1 minus untrained c=", c, diff(perq(cell[BASE, c], "acc"), perq(cell[model, 1], "acc")))
        say(model, "c=1 minus own c=4", diff(perq(cell[model, 4], "acc"), perq(cell[model, 1], "acc")))


# ---------------------------------------------------------------- outcomes and tolerant sharing measure
def table_outcomes() -> None:
    say("\n== outcomes, steps, soft measure (HiddenBench)")
    lines, soft = [], []
    rows = [("Untrained ($G_0$)", BASE)] + [(f"$G_{g}$, lineage {lin + 1}", name("g", g, lin)) for lin in (0, 1) for g in range(1, 5)] + \
        [(f"Stale control of $G_{g}$, lineage {lin + 1}", name("ctrl", g, lin)) for lin in (0, 1) for g in (2, 3)]
    for lab, model in rows:
        df = chain(model)
        n = len(df)
        out = [(df.n_right == k).mean() for k in (4, 3, 2, 1, 0)]
        st = {c: ms(perq(df, c))[0] for c in ("herd_wrong", "acc_step1", "acc_step2", "facts_stated", "all_stated", "facts_stated_soft", "all_stated_soft", "prompt_tokens", "completion_tokens")}
        say(model, "runs", n, "outcome 4..0", [round(x, 3) for x in out], {k: round(v, 4) for k, v in st.items()})
        lines.append(f"{lab} & " + " & ".join(f3(x) for x in out) + f" & {f3(st['herd_wrong'])} & {f3(st['acc_step1'])} & {f3(st['acc_step2'])} \\\\")
        soft.append(f"{lab} & {f3(st['facts_stated'])} & {f3(st['all_stated'])} & {f3(st['facts_stated_soft'])} & {f3(st['all_stated_soft'])} & "
                    f"{st['prompt_tokens'] / 1000:.1f} & {st['completion_tokens'] / 1000:.1f} \\\\")
    write("outcomes.tex", "\n".join(lines) + "\n")
    write("soft.tex", "\n".join(soft) + "\n")
    ff = D[D.source == "baseline_ff"]
    say("fact-forwarding tool baseline (2 rounds, untrained)", {c: tuple(round(v, 4) for v in ms(perq(ff, c))) for c in ("acc", "majority", "any", "all_stated", "total_tokens")})


table_chain("hiddenbench", "chain_hiddenbench.tex")
table_chain("splitbench_heldout", "chain_splitbench.tex")
table_integration()
table_stale()
table_dial()
table_outcomes()
(ROOT / "paper/data/numbers.txt").write_text("\n".join(LOG) + "\n", encoding="utf8")
print("\n".join(LOG))
