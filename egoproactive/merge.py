"""Merge a LoRA adapter into its base model and save full weights that vLLM serves without --enable-lora.

    python egoproactive/merge.py --adapter <adapter folder> --out <folder> [--base_model google/gemma-4-26B-A4B-it]

It fails if no LoRA weight was loaded (every lora_B still zero), so a key mismatch cannot pass as a merge.
"""
import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(a.base_model, dtype=torch.bfloat16, device_map=a.device)
    model = PeftModel.from_pretrained(model, a.adapter)
    lora_b = [(n, p) for n, p in model.named_parameters() if "lora_B" in n]
    trained = sum(int(p.abs().sum() > 0) for _, p in lora_b)
    print(f"LoRA modules: {len(lora_b)}, with trained (non-zero) B: {trained}", flush=True)
    if not lora_b or trained == 0:
        raise SystemExit("no trained LoRA weight was loaded: the adapter's keys do not match the base model")

    probe = next(n for n, _ in lora_b).split(".lora_B")[0] + ".base_layer.weight"
    before = dict(model.named_parameters())[probe].detach().float().clone()
    model = model.merge_and_unload()
    after = dict(model.named_parameters())[probe.replace("base_model.model.", "").replace(".base_layer", "")]
    print(f"{probe}: merged change, relative norm {((after.float() - before).norm() / before.norm()).item():.2e}")

    model.save_pretrained(a.out, max_shard_size="5GB")
    AutoProcessor.from_pretrained(a.base_model).save_pretrained(a.out)
    template = Path(a.adapter, "chat_template.jinja")
    if template.exists():  # the template the adapter was trained and served with
        shutil.copy(template, Path(a.out, "chat_template.jinja"))
    print("saved", sorted(p.name for p in Path(a.out).iterdir()))


if __name__ == "__main__":
    main()
