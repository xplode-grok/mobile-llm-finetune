"""LoRA SFT on the synthetic accountant data.

  python train/train_sft.py --config train/config.qwen3_5-2b.yaml            # train
  python train/train_sft.py --config train/config.qwen3_5-2b.yaml --merge    # merge adapter -> runs/<x>/merged (bf16 HF)
  python train/train_sft.py --config ... --dry-run                           # tokenize + report masking, no GPU

Loss is computed on assistant turns only (all of them, so multi-step tool trajectories train every call).
The chat template is the tokenizer's own, with enable_thinking=False, identical to inference.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import yaml

ASSIST_OPEN = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"   # emitted by the generation prompt at inference -> not a target
END = "<|im_end|>"


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Char spans to train on: assistant content (after the empty think block) through <|im_end|>."""
    spans = []
    for m in re.finditer(re.escape(ASSIST_OPEN), text):
        start = m.end()
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        end = text.find(END, start)
        if end == -1:
            continue
        spans.append((start, end + len(END)))
    return spans


def encode(ex: dict, tok, max_len: int) -> dict | None:
    text = tok.apply_chat_template(ex["messages"], tools=ex.get("tools"), tokenize=False, enable_thinking=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = assistant_spans(text)
    labels = []
    for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(s <= a < e for s, e in spans)
        labels.append(tid if inside else -100)
    if len(enc["input_ids"]) > max_len:
        return None  # drop rather than truncate a target mid-JSON
    return {"input_ids": enc["input_ids"], "labels": labels}


def load_rows(path: str, repeat: dict[str, int]) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        ex = json.loads(line)
        rows += [ex] * int(repeat.get(ex["skill"], 1))
    return rows


def build_dataset(path: str, tok, cfg: dict, repeat: dict | None = None):
    from datasets import Dataset
    rows = load_rows(path, repeat or {})
    random.Random(cfg["train"]["seed"]).shuffle(rows)
    enc = [e for e in (encode(r, tok, cfg["max_seq_len"]) for r in rows) if e]
    print(f"{path}: {len(enc)}/{len(rows)} examples kept (<= {cfg['max_seq_len']} tokens)")
    return Dataset.from_list(enc)


def collate(pad_id: int):
    import torch

    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return fn


def _pinned(cfg: dict) -> dict:
    import sys
    repo = Path(__file__).resolve().parents[3]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from pipeline.hub import prepare_from_kit_config
    return prepare_from_kit_config(cfg, Path(cfg["_config_path"]))


def load_model(cfg: dict):
    import torch
    from transformers import AutoTokenizer
    pinned = _pinned(cfg)
    name = pinned["load_path"]
    if cfg.get("backend") == "unsloth":
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(
            model_name=name, max_seq_length=cfg["max_seq_len"],
            load_in_4bit=cfg.get("load_in_4bit", False), load_in_16bit=not cfg.get("load_in_4bit", False),
            trust_remote_code=False, use_safetensors=True)
        tok = getattr(tok, "tokenizer", tok)  # Qwen3.5 loads a processor
        lc = cfg["lora"]
        model = FastLanguageModel.get_peft_model(
            model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
            target_modules=lc["target_modules"],
            use_gradient_checkpointing="unsloth", random_state=cfg["train"]["seed"])
        return model, tok

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name, **pinned["tokenizer_kwargs"])
    kw = {"dtype": torch.bfloat16, **pinned["pretrained_kwargs"]}
    if cfg.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if cfg["train"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
                                             target_modules=lc["target_modules"], exclude_modules=lc.get("exclude_modules"),
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    return model, tok


def train(cfg: dict) -> None:
    from transformers import Trainer, TrainingArguments
    model, tok = load_model(cfg)
    t = cfg["train"]
    train_ds = build_dataset(cfg["data"]["train"], tok, cfg, cfg["data"].get("skill_repeat"))
    valid_ds = build_dataset(cfg["data"]["valid"], tok, cfg)
    args = TrainingArguments(
        output_dir=cfg["output_dir"], num_train_epochs=t["epochs"], learning_rate=t["lr"], lr_scheduler_type=t["lr_scheduler"],
        warmup_steps=float(t.get("warmup_steps", t["warmup_ratio"])), weight_decay=t["weight_decay"],
        per_device_train_batch_size=t["per_device_batch"],
        per_device_eval_batch_size=t["per_device_batch"], gradient_accumulation_steps=t["grad_accum"], bf16=t["bf16"],
        eval_strategy="steps", eval_steps=t["eval_steps"], save_steps=t["save_steps"], logging_steps=t["logging_steps"],
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="eval_loss", seed=t["seed"],
        train_sampling_strategy="group_by_length", report_to="none", remove_unused_columns=False, optim="adamw_torch_fused")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=collate(pad)).train()
    model.save_pretrained(Path(cfg["output_dir"]) / "adapter")
    tok.save_pretrained(Path(cfg["output_dir"]) / "adapter")


def merge(cfg: dict) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(cfg["output_dir"])
    pinned = _pinned(cfg)
    name = pinned["load_path"]
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **pinned["pretrained_kwargs"])
    model = PeftModel.from_pretrained(base, out / "adapter").merge_and_unload()
    model.save_pretrained(out / "merged", safe_serialization=True)
    AutoTokenizer.from_pretrained(name, **pinned["tokenizer_kwargs"]).save_pretrained(out / "merged")
    print(f"merged -> {out / 'merged'}")


def dry_run(cfg: dict) -> None:
    """Tokenize a few examples and print the supervised text, to eyeball masking."""
    from transformers import AutoTokenizer
    pinned = _pinned(cfg)
    tok = AutoTokenizer.from_pretrained(pinned["load_path"], **pinned["tokenizer_kwargs"])
    rows = load_rows(cfg["data"]["train"], {})[:3]
    for r in rows:
        e = encode(r, tok, 10**9)
        sup = [i for i, l in zip(e["input_ids"], e["labels"]) if l != -100]
        print(f"--- {r['id']} tokens={len(e['input_ids'])} supervised={len(sup)}\n{tok.decode(sup)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["_config_path"] = str(Path(args.config).resolve())
    if cfg.get("trust_remote_code") is True:
        raise SystemExit("trust_remote_code: must be false")
    if args.dry_run:
        dry_run(cfg)
    elif args.merge:
        merge(cfg)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
