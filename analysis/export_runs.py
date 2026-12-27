"""Flatten every saved evaluation run into one table: paper/data/runs.csv (one row per run).

Usage:  python analysis/export_runs.py
Input: the raw run records in results/ and data/hiddenbench/benchmark.json. Neither is in the repository; the CSV file
this script writes is. Columns are documented in docs/DATA.md.
"""
import collections
import csv
import glob
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/data/runs.csv"
BENCH = {"hiddenbench": ROOT / "data/hiddenbench/benchmark.json", "splitbench_heldout": ROOT / "data/splitbench/heldout/benchmark.json"}
SOFT = 0.8  # share of a fact's words (4+ letters) that one message must contain
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
COLS = ["source", "model", "system", "generation", "lineage", "benchmark", "protocol", "profile", "copies", "seed", "question",
        "n_facts", "acc", "n_right", "any", "majority", "herd_wrong", "facts_stated", "all_stated", "facts_stated_soft", "all_stated_soft", "acc_step1", "acc_step2",
        "prompt_tokens", "completion_tokens", "total_tokens", "per_agent", "preds"]


def label(model: str) -> tuple:
    """(system, generation, lineage): system is base / self / stale / self-matched."""
    m = re.fullmatch(r"qwen3\.5-4b(?:-(g|ctrl)(\d*)(m?)-l(\d))?", model)
    if not m.group(1):
        return "base", 0, ""
    kind, n, matched, lin = m.groups()
    gen = int(n) if n else 2
    return ("stale" if kind == "ctrl" else "self-matched" if matched else "self"), gen, int(lin) + 1


def step_answers(tr: list) -> dict:
    out = {}
    for i, t in enumerate(tr):
        for m in t.get("messages") or []:
            for c in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                if c["function"]["name"] == "submit_answer":
                    try:
                        out[int(t.get("step", i))] = norm(str(json.loads(c["function"]["arguments"]).get("answer")))
                    except (ValueError, TypeError):
                        pass
    return out


def rows(source: str, model: str, bench_name: str, folder: Path, copies):
    bench = {"hb_%02d" % x["id"]: x for x in json.load(open(BENCH[bench_name], encoding="utf8"))}
    system, gen, lin = label(model)
    for f in sorted(glob.glob(str(folder / "**/*.json.gz"), recursive=True)):
        d = json.load(gzip.open(f, "rt", encoding="utf8"))
        ex = bench[d["example_id"]]
        gold = norm(ex["correct_answer"])
        pa = [float(x or 0) for x in d["score"]["per_agent"]]
        preds = d["score"]["preds"]
        top = collections.Counter(p for p in preds if p).most_common()
        maj = float(pa[preds.index(top[0][0])]) if top and (len(top) == 1 or top[0][1] > top[1][1]) else 0.0
        said = " ".join(norm((m.get("content") or "") + " " + json.dumps(m.get("tool_calls") or ""))
                        for tr in d["transcripts"].values() for t in tr for m in t.get("messages") or [] if m.get("role") == "assistant")
        hs = [norm(h) in said for h in ex["hidden_information"]]
        msgs = [set(norm((m.get("content") or "") + " " + json.dumps(m.get("tool_calls") or "")).split())
                for tr in d["transcripts"].values() for t in tr for m in t.get("messages") or [] if m.get("role") == "assistant"]
        soft = []
        for h in ex["hidden_information"]:  # paraphrase-tolerant: one message holds >= 80% of the fact's content words
            w = {x for x in norm(h).split() if len(x) >= 4}
            soft.append(bool(w) and max((len(w & m) / len(w) for m in msgs), default=0) >= SOFT)
        steps = [step_answers(tr) for tr in d["transcripts"].values()]
        debate = d["method"].startswith("debate")
        yield {"source": source, "model": model, "system": system, "generation": gen, "lineage": lin, "benchmark": bench_name,
               "protocol": d["method"], "profile": d["task_kwargs"].get("profile", "hidden"), "copies": copies,
               "seed": re.search(r"[\\/]s(\d+)[\\/]", f).group(1), "question": d["example_id"], "n_facts": len(hs),
               "acc": sum(pa) / len(pa), "n_right": int(sum(pa)), "any": d["score"]["score"], "majority": maj,
               "herd_wrong": int(sum(pa) == 0 and len(set(preds)) == 1 and bool(preds[0])),
               "facts_stated": sum(hs) / len(hs), "all_stated": int(all(hs)),
               "facts_stated_soft": sum(soft) / len(soft), "all_stated_soft": int(all(soft)),
               "acc_step1": sum(a.get(1) == gold for a in steps) / len(steps) if debate else "",
               "acc_step2": sum(a.get(2) == gold for a in steps) / len(steps) if debate else "",
               "prompt_tokens": d["compute"]["prompt_tokens"], "completion_tokens": d["compute"]["completion_tokens"],
               "total_tokens": d["compute"]["total_tokens"], "per_agent": "|".join(str(int(x)) for x in pa),
               "preds": "|".join(p or "" for p in preds)}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        ev = ROOT / "results/recursion/standard4/eval"
        for mdir in sorted(ev.iterdir()):
            for b in BENCH:
                for r in rows("chain", mdir.name, b, mdir / b, 1):
                    w.writerow(r); n += 1
        for mdir in sorted((ROOT / "results/dial").iterdir()):
            for c in (2, 3, 4):
                for r in rows("dial", mdir.name, "hiddenbench", mdir / f"c{c}", c):
                    w.writerow(r); n += 1
        for name in ("full_info", "pool", "ff"):
            for r in rows("baseline_" + name, "qwen3.5-4b", "hiddenbench", ROOT / "results/ladder/qwen3.5-4b" / name,
                          4 if name == "full_info" else 1):
                w.writerow(r); n += 1
    print(f"{n} runs -> {OUT}")


if __name__ == "__main__":
    main()
