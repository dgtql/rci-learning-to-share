"""LoRA version of rci.train.sft from the official RCI code, for one 16 GB GPU.

Same input (JSONL rows {ids, spans, w}), same loss (negative log-likelihood of the tokens inside the spans, weighted
by w and normalised as in rci.train.sft), same warm-up + cosine schedule. Differences from rci.train.sft: only
low-rank adapters on the text decoder's linear layers are trained, where rci.train.sft trains every parameter, and
the adapters are merged into the weights at the end so that vLLM serves <out>/hf like any other checkpoint.

Usage:  PYTHONPATH=RCI-official python training/train_lora.py --data ROWS --model PARENT --out CKPT
(setup/train_lora.sh runs this in the training environment.)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from rci.train.hf_export import WEIGHT_FILES, hf_class
from rci.train.sft import batches, lr_at

CHUNK = 256  # positions per output-head chunk


def load(model_path: str, four_bit: bool):
    kw = {"attn_implementation": "sdpa"}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = torch.bfloat16
        kw["device_map"] = {"": 0}
    hf = hf_class(Path(model_path)).from_pretrained(model_path, **kw)
    hf.config.use_cache = False
    return hf


def text_linear_names(hf) -> list[str]:
    """Full names of the linear layers inside the text decoder blocks (the vision tower and the heads stay frozen)."""
    m = hf.model
    lm = getattr(m, "language_model", m)
    prefix = next(n for n, mod in hf.named_modules() if mod is lm.layers)
    return [n for n, mod in hf.named_modules() if n.startswith(prefix + ".") and isinstance(mod, torch.nn.Linear)]


def span_nll(hf, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Sum of -log p(token at pos | tokens before it) over the trained positions."""
    hid = hf.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    h, t, w = hid[pos - 1], ids[0, pos], hf.lm_head.weight
    # The output head runs in chunks that are recomputed in the backward pass, so only one chunk of logits is in memory.
    def nll(hc, tc, w):
        return torch.nn.functional.cross_entropy(torch.nn.functional.linear(hc, w).float(), tc, reduction="sum")
    return sum(checkpoint(nll, h[s:s + CHUNK], t[s:s + CHUNK], w, use_reentrant=False) for s in range(0, len(t), CHUNK))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, help="parent weights (a Hugging Face directory)")
    ap.add_argument("--out", required=True, help="checkpoint directory; merged weights go to <out>/hf")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps, overriding --epochs")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8, help="rows per optimiser step (accumulated one row at a time)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=12000, help="rows longer than this many tokens are skipped")
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--four-bit", action="store_true", help="train against 4-bit weights (QLoRA)")
    ap.add_argument("--no-merge", action="store_true", help="keep only the adapter (<out>/adapter)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(a.seed)
    rows = [json.loads(line) for line in open(a.data)]
    rows = rows[:a.max_seqs] if a.max_seqs else rows
    n_all = len(rows)
    rows = [r for r in rows if len(r["ids"]) <= a.max_len]
    pos_of = lambda r: [p for s, n in r["spans"] for p in range(s, s + n)]
    n_of = lambda r: sum(n for _, n in r["spans"])
    w_of = lambda r: float(r.get("w", 1.0))
    print(f"rows {len(rows)} of {n_all} (skipped {n_all - len(rows)} longer than {a.max_len} tokens), "
          f"mean length {sum(len(r['ids']) for r in rows) / len(rows):.0f}, mean trained tokens "
          f"{sum(n_of(r) for r in rows) / len(rows):.0f}", flush=True)
    plan = batches(len(rows), a.batch, math.ceil(a.steps * a.batch / len(rows)) if a.steps else a.epochs, a.seed)
    plan = plan[:a.steps] if a.steps else plan
    scale = a.batch * sum(n_of(r) * w_of(r) for r in rows) / len(rows)

    hf = load(a.model, a.four_bit)
    names = text_linear_names(hf)
    if a.four_bit:
        hf = prepare_model_for_kbit_training(hf, use_gradient_checkpointing=True,
                                             gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = get_peft_model(hf, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=names))
    params = [p for p in peft.parameters() if p.requires_grad]
    print(f"LoRA on {len(names)} linear layers, trainable parameters {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"run_id": out.name, "model_path": a.model, "lora": vars(a),
                                                 "n_seqs": len(rows)}, indent=1))
    log = open(out / "metrics.jsonl", "a")
    base = peft.base_model.model
    peft.train()
    t0 = time.time()
    for step, idx in enumerate(plan):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, len(plan), a.lr, a.warmup)
        total, n_tok = 0.0, 0
        for i in idx:
            r = rows[i]
            ids = torch.tensor([r["ids"]], dtype=torch.long, device="cuda")
            pos = torch.tensor(pos_of(r), dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = span_nll(base, ids, pos) * w_of(r) / scale
            loss.backward()
            total += float(loss.detach())
            n_tok += n_of(r)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "of": len(plan), "nll": total, "lr": opt.param_groups[0]["lr"], "gnorm": gnorm,
               "n_tok": n_tok, "elapsed_s": round(time.time() - t0),
               "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step < 5 or (step + 1) % 10 == 0 or step + 1 == len(plan):
            print(rec, flush=True)

    peft.save_pretrained(out / "adapter")
    print("adapter saved", flush=True)
    if a.no_merge:
        return 0
    # Merge the adapter into freshly loaded bfloat16 weights.
    del peft, hf, base, opt, params
    gc.collect()
    torch.cuda.empty_cache()
    from peft import PeftModel
    clean = hf_class(Path(a.model)).from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(clean, out / "adapter").merge_and_unload()
    tmp = out / "hf.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    merged.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB")
    for f in Path(a.model).iterdir():
        if f.is_file() and f.suffix in (".json", ".jinja", ".txt", ".model") and f.name not in WEIGHT_FILES \
                and not (tmp / f.name).exists():
            shutil.copy2(f, tmp / f.name)
    (tmp / "EXPORT.json").write_text(json.dumps({"step": len(plan), "run_id": out.name, "source": "lora",
                                                 "base": Path(a.model).name}, indent=1))
    shutil.rmtree(out / "hf", ignore_errors=True)
    tmp.rename(out / "hf")
    print("exported", out / "hf", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
