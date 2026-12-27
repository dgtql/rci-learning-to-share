"""Stage the LoRA adapters of the chain for the Hugging Face Hub, and optionally upload them.

The adapters written during training point at local folders. This script copies them into huggingface/staging/,
one subfolder per model, sets `base_model_name_or_path` to the base model or to `(merge first) <parent>`, and adds
the model card. Nothing is uploaded unless --push is given.

    python huggingface/stage_adapters.py --checkpoints /path/to/checkpoints
    python huggingface/stage_adapters.py --checkpoints /path/to/checkpoints --push YOUR_NAME/rci-qwen3.5-4b-lora

Uploading needs `pip install huggingface_hub` and a logged-in Hugging Face account.

Each adapter was trained on its parent model with the parent's adapter already merged, not on the base model.
Generation 1 applies to Qwen/Qwen3.5-4B directly. Generation N > 1 applies to generation N-1 of the
same lineage after merging; a stale control applies to the generation before the one it is a control of. MODELS
below records this, and each staged folder gets a `parent.txt`.
"""
import argparse
import json
import shutil
from pathlib import Path

BASE = "Qwen/Qwen3.5-4B"
HERE = Path(__file__).resolve().parent
MODELS = {}  # served name -> (parent served name or None for the base model, description)
for lin in (0, 1):
    for g in range(1, 5):
        MODELS[f"qwen3.5-4b-g{g}-l{lin}"] = (None if g == 1 else f"qwen3.5-4b-g{g - 1}-l{lin}", f"generation {g}, lineage {lin + 1}")
    MODELS[f"qwen3.5-4b-ctrl-l{lin}"] = (f"qwen3.5-4b-g1-l{lin}", f"stale-output control of generation 2, lineage {lin + 1}")
    MODELS[f"qwen3.5-4b-ctrl3-l{lin}"] = (f"qwen3.5-4b-g2-l{lin}", f"stale-output control of generation 3, lineage {lin + 1}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, help="folder that holds <served name>/adapter/")
    ap.add_argument("--push", default="", help="Hub repository id to upload the staged folder to")
    a = ap.parse_args()
    out = HERE / "staging" / "adapters"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, (parent, what) in MODELS.items():
        src = Path(a.checkpoints) / name / "adapter"
        if not src.exists():
            print("missing, skipped:", src)
            continue
        dst = out / name
        dst.mkdir()
        shutil.copy(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
        cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf8"))
        cfg["base_model_name_or_path"] = BASE if parent is None else f"(merge first) {parent}"
        (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf8")
        (dst / "parent.txt").write_text(f"{name}: {what}\napply on top of: {BASE if parent is None else parent + ' (merged)'}\n", encoding="utf8")
        print("staged", name, "<-", parent or BASE)
    shutil.copy(HERE / "MODEL_CARD.md", out / "README.md")
    print("staged in", out)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="model", exist_ok=True, private=True)  # the repository is created private
        api.upload_folder(folder_path=str(out), repo_id=a.push, repo_type="model")
        print("uploaded to", a.push, "(private)")


if __name__ == "__main__":
    main()
