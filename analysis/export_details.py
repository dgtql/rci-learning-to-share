"""Agent-level and round-level detail for every saved evaluation run, and the training-side records.

Usage:  python analysis/export_details.py
Input: the raw run records in results/ and logs/, and data/hiddenbench/benchmark.json. None of these is in the
repository; the CSV files this script writes are. Writes
  paper/data/agents.csv    one row per agent per run (29,304 rows): how many private facts the agent was given, how
                           many it could read in the others' turns before its last turn, its answer at each turn
  paper/data/rounds.csv    one row per run: share of private facts on the table after each round
  paper/data/training.csv  one row per set of training rows: source of the turns, yield of the turn check, row counts
  paper/data/train_loss.csv  logged training loss, one row per logged step per model
  paper/data/harvest.csv   one row per harvest log: number of runs and share of runs in which some agent is right
Columns are documented in docs/DATA.md.
"""
import ast
import csv
import glob
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/data"
BENCH = {"hiddenbench": ROOT / "data/hiddenbench/benchmark.json", "splitbench_heldout": ROOT / "data/splitbench/heldout/benchmark.json"}
SOFT = 0.8  # share of a fact's words (4+ letters) that one message must contain
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def label(model: str) -> tuple:
    m = re.fullmatch(r"qwen3\.5-4b(?:-(g|ctrl)(\d*)(m?)-l(\d))?", model)
    if not m.group(1):
        return "base", 0, ""
    kind, n, matched, lin = m.groups()
    return ("stale" if kind == "ctrl" else "self-matched" if matched else "self"), int(n) if n else 2, int(lin) + 1


def holders(i: int, n: int, profile: str, copies: int) -> set:
    """Seats that are given private fact i, as assigned by the HiddenBench task of the official RCI code."""
    if profile == "full":
        return set(range(n))
    if profile == "redundant":
        return {s for s in range(n) if (s - i) % n < min(copies, n)}
    return {i % n}


def turn_texts(tr: list) -> dict:
    """step -> list of normalised assistant messages of that step (text and tool calls)."""
    out = {}
    for i, t in enumerate(tr):
        for m in t.get("messages") or []:
            if m.get("role") == "assistant":
                out.setdefault(int(t.get("step", i)), []).append(norm((m.get("content") or "") + " " + json.dumps(m.get("tool_calls") or "")))
    return out


def turn_answers(tr: list) -> dict:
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


def runs(source: str, model: str, bench_name: str, folder: Path, copies: int):
    bench = {"hb_%02d" % x["id"]: x for x in json.load(open(BENCH[bench_name], encoding="utf8"))}
    system, gen, lin = label(model)
    for f in sorted(glob.glob(str(folder / "**/*.json.gz"), recursive=True)):
        d = json.load(gzip.open(f, "rt", encoding="utf8"))
        ex = bench[d["example_id"]]
        hidden = ex["hidden_information"]
        hidden = ast.literal_eval(hidden) if isinstance(hidden, str) else hidden
        gold, n = norm(ex["correct_answer"]), len(d["transcripts"])
        profile = d["task_kwargs"].get("profile", "hidden")
        key = {"source": source, "model": model, "system": system, "generation": gen, "lineage": lin, "benchmark": bench_name,
               "copies": copies, "seed": re.search(r"[\\/]s(\d+)[\\/]", f).group(1), "question": d["example_id"], "n_facts": len(hidden)}
        texts = [turn_texts(d["transcripts"][str(a)]) for a in range(n)]
        answers = [turn_answers(d["transcripts"][str(a)]) for a in range(n)]
        last = max((s for t in texts for s in t), default=0)
        words = [{x for x in norm(h).split() if len(x) >= 4} for h in hidden]
        hard = lambda a, s, i: any(norm(hidden[i]) in m for m in texts[a].get(s, []))
        soft = lambda a, s, i: bool(words[i]) and any(len(words[i] & set(m.split())) / len(words[i]) >= SOFT for m in texts[a].get(s, []))
        own = [{i for i in range(len(hidden)) if a in holders(i, n, profile, copies)} for a in range(n)]
        pa = [float(x or 0) for x in d["score"]["per_agent"]]
        for a in range(n):
            # what agent a could read before its last turn: its own facts and what the others wrote in earlier rounds
            got = {kind: own[a] | {i for i in range(len(hidden)) for b in range(n) if b != a for s in range(last) if fn(b, s, i)}
                   for kind, fn in (("hard", hard), ("soft", soft))}
            fin = (d["finals"][a].get("final") or {}) if a < len(d["finals"]) else {}
            conf = fin.get("confidence") if isinstance(fin, dict) else None
            yield "agent", {**key, "seat": a, "correct": int(pa[a]), "pred": d["score"]["preds"][a] or "",
                            "confidence": conf if isinstance(conf, (int, float)) else "",
                            "own": len(own[a]), "avail": len(got["hard"]), "avail_soft": len(got["soft"]),
                            "own_stated_turn1": (int(all(hard(a, 0, i) for i in own[a])) if own[a] else ""),
                            "own_stated_any": (int(all(any(hard(a, s, i) for s in range(last + 1)) for i in own[a])) if own[a] else ""),
                            "answer_turn1": int(0 in answers[a]),
                            **{f"correct_turn{s + 1}": (int(answers[a].get(s) == gold) if s <= last else "") for s in range(3)},
                            **{f"completion_tokens_turn{s + 1}": (c["completion_tokens"] if s < len(c := d["agents"][a]["calls"]) and (c := c[s]) else "") for s in range(3)}}
        row = dict(key)
        for s in range(3):
            for kind, fn in (("", hard), ("_soft", soft)):
                row[f"facts_after_round{s + 1}{kind}"] = (sum(any(fn(a, t, i) for a in range(n) for t in range(s + 1)) for i in range(len(hidden))) / len(hidden)) if s <= last else ""
        row["facts_missing"] = sum(not any(hard(a, t, i) for a in range(n) for t in range(last + 1)) for i in range(len(hidden)))
        row["acc"] = sum(pa) / len(pa)
        yield "run", row


def every_run():
    ev = ROOT / "results/recursion/standard4/eval"
    for mdir in sorted(ev.iterdir()):
        for b in BENCH:
            yield from runs("chain", mdir.name, b, mdir / b, 1)
    for mdir in sorted((ROOT / "results/dial").iterdir()):
        for c in (2, 3, 4):
            yield from runs("dial", mdir.name, "hiddenbench", mdir / f"c{c}", c)
    for name in ("full_info", "pool", "ff"):
        yield from runs("baseline_" + name, "qwen3.5-4b", "hiddenbench", ROOT / "results/ladder/qwen3.5-4b" / name, 4 if name == "full_info" else 1)


def training() -> None:
    """Row counts and the yield of the turn check, the training loss and the harvest runs, from the reports and logs."""
    rows, loss = [], []
    R = ROOT / "results/recursion/standard4/rows"
    for rep in sorted(R.glob("*_first.report.json")):
        name = rep.name[:-len("_first.report.json")]
        first, full = json.load(open(rep, encoding="utf8")), json.load(open(R / f"{name}.report.json", encoding="utf8"))
        kind, lin = name.split("_l")
        s = first["samples"]
        rows.append({"rows_file": name, "generation": kind, "lineage": int(lin) + 1, "sampled_from": first["model"],
                     "contexts": first["contexts"], "first_turns_sampled": sum(s.values()), "first_turns_pass": s.get("ok", 0),
                     "pass_rate": round(s.get("ok", 0) / sum(s.values()), 4), "first_turn_rows": first["rows"],
                     "answer_rows": full["commit_rows"], "rows": first["rows"] + full["commit_rows"],
                     "trained_tokens_first_turn": first["loss_tokens"], "trained_tokens_answer": full["commit_loss_tokens"]})
    for log in sorted((ROOT / "logs/lora").glob("qwen3.5-4b-*.log")):
        for m in re.finditer(r"\{'step': (\d+), 'of': \d+, 'nll': ([0-9.e-]+), 'lr': ([0-9.e-]+)[^}]*'elapsed_s': (\d+)", log.read_text(encoding="utf8", errors="ignore")):
            loss.append({"model": log.stem, "step": int(m.group(1)), "nll": round(float(m.group(2)), 4), "lr": float(m.group(3)), "elapsed_s": int(m.group(4))})
    harvest = []
    for log in sorted((ROOT / "logs/recursion").glob("harvest_*.log")):
        done = re.findall(r"done (\d+)/(\d+) .*?mean score ([0-9.]+)", log.read_text(encoding="utf8", errors="ignore"))
        harvest.append({"log": log.stem, "runs": done[-1][1], "any_right": done[-1][2]})
    for fn, data in (("training.csv", rows), ("train_loss.csv", loss), ("harvest.csv", harvest)):
        with open(OUT / fn, "w", newline="", encoding="utf8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        print(len(data), "rows ->", fn)


def main() -> None:
    files, writers, n = {}, {}, {"agent": 0, "run": 0}
    for kind, row in every_run():
        if kind not in writers:
            files[kind] = open(OUT / f"{kind}s.csv" if kind == "agent" else OUT / "rounds.csv", "w", newline="", encoding="utf8")
            writers[kind] = csv.DictWriter(files[kind], fieldnames=list(row))
            writers[kind].writeheader()
        writers[kind].writerow(row)
        n[kind] += 1
    for fh in files.values():
        fh.close()
    print(n)
    training()


if __name__ == "__main__":
    main()
