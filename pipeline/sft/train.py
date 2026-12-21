"""`mlf train`: LoRA / QLoRA SFT through TRL's SFTTrainer (optional Unsloth backend).

Resumable: checkpoints are written every `sft.checkpoint.save_steps` optimizer steps. Each checkpoint
also stores `mlf_state.json` (global step, epoch, config hash, data fingerprint). `--resume` continues
from the latest checkpoint (or a given one) with TRL/Trainer `resume_from_checkpoint`, which restores
optimizer, scheduler, RNG and dataloader position; the data order is reproduced because the dataset is
built deterministically from the seed and the recorded row order.
Gaming guard: see pipeline/sft/guard.py. Exit code 75 (configurable) means "paused, host busy".
Heavy imports happen inside functions so the CLI and tests work without torch.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

from ..config import Recipe
from ..io import read_jsonl, write_json
from .guard import GamingGuard, GuardResult
from .masking import LabelCollator, encode

STATE_FILE = "mlf_state.json"
ORDER_FILE = "mlf_data_order.json"


def run_dir_of(ck: Path) -> Path:
    return ck.parent


def write_data_order(run_dir: Path, rows: list[dict], seed: int) -> Path:
    """Record the training row order (after skill repeats and seeded shuffle) so a resume can verify it."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = [r.get("id") for r in rows]
    path = run_dir / ORDER_FILE
    write_json(path, {"seed": seed, "n": len(ids), "sha256": _sha(ids), "ids": ids})
    return path
REPO_ROOT = Path(__file__).resolve().parents[2]


class GuardBusy(Exception):
    def __init__(self, exit_code: int, detail: str):
        super().__init__(detail)
        self.exit_code = exit_code
        self.detail = detail


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def resolve_data(recipe: Recipe, key: str) -> Path:
    sft = recipe.section("sft")
    if sft.get(key):
        return recipe.resolve(sft[key])  # type: ignore[return-value]
    split = "train" if key == "train_file" else "valid"
    return recipe.resolve(recipe.section("datagen")["output_dir"]) / f"{split}.jsonl"  # type: ignore[operator]


def load_rows(path: Path, repeat: dict | None, seed: int, shuffle: bool) -> list[dict]:
    rows: list[dict] = []
    for ex in read_jsonl(path):
        rows += [ex] * int((repeat or {}).get(ex.get("skill"), 1))
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    cks = [p for p in run_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return max(cks, key=lambda p: int(p.name.split("-")[-1])) if cks else None


def plan(recipe: Recipe) -> dict:
    """Resolved training plan; safe to compute without torch (used by --dry-run)."""
    sft = recipe.section("sft")
    out = recipe.output_dir() / "sft"
    train_file, valid_file = resolve_data(recipe, "train_file"), resolve_data(recipe, "valid_file")
    t = sft["train"]
    return {
        "recipe": recipe.name,
        "base_model": recipe.data["base_model"]["id"],
        "revision": recipe.data["base_model"].get("revision"),
        "backend": sft["backend"],
        "method": sft["method"],
        "train_file": str(train_file),
        "train_file_exists": train_file.exists(),
        "valid_file": str(valid_file),
        "valid_file_exists": valid_file.exists(),
        "max_seq_len": sft["max_seq_len"],
        "lora": sft["lora"],
        "effective_batch": t["per_device_batch"] * t["grad_accum"],
        "train": t,
        "checkpoint": sft["checkpoint"],
        "gaming_guard": sft["gaming_guard"],
        "run_dir": str(out),
        "latest_checkpoint": str(find_latest_checkpoint(out)) if out.exists() and find_latest_checkpoint(out) else None,
    }


def _load_model(recipe: Recipe):
    import torch
    from ..hub import prepare_base_model
    sft = recipe.section("sft")
    pinned = prepare_base_model(recipe)
    name = pinned["load_path"]
    lc = sft["lora"]
    qlora = sft["method"] == "qlora"
    if sft["backend"] == "unsloth":
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(
            model_name=name, max_seq_length=sft["max_seq_len"],
            load_in_4bit=qlora, load_in_16bit=not qlora,
            trust_remote_code=False, use_safetensors=True)
        tok = getattr(tok, "tokenizer", tok)
        model = FastLanguageModel.get_peft_model(
            model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
            target_modules=lc["target_modules"], use_gradient_checkpointing="unsloth", random_state=sft["train"]["seed"])
        return model, tok, None
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, **pinned["tokenizer_kwargs"])
    kw: dict = {"dtype": torch.bfloat16, **pinned["pretrained_kwargs"]}
    if qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if sft["train"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
                          target_modules=lc["target_modules"], exclude_modules=lc.get("exclude_modules"),
                          task_type="CAUSAL_LM")
    return model, tok, peft_cfg


def _build(rows: list[dict], tok, sft: dict):
    from datasets import Dataset
    enc, dropped = [], 0
    for r in rows:
        e = encode(r, tok, sft["max_seq_len"], sft.get("chat_template_kwargs"))
        if e is None:
            dropped += 1
            continue
        enc.append(e)
    return Dataset.from_list(enc), dropped


def warmup_steps_from_train(train_cfg: dict) -> float:
    """Map recipe warmup_ratio onto transformers 5.27.1 / trl 0.29.1 warmup_steps.

    TrainingArguments.warmup_ratio was removed. warmup_steps accepts an int step count
    or a float in [0, 1) meaning the same fraction of total training steps.
    """
    if train_cfg.get("warmup_steps") is not None:
        return float(train_cfg["warmup_steps"])
    return float(train_cfg.get("warmup_ratio", 0.0))


def _sft_config_fields() -> set[str] | None:
    try:
        import dataclasses
        from trl import SFTConfig
        return {f.name for f in dataclasses.fields(SFTConfig)}
    except Exception:
        return None


def build_sft_config_kwargs(sft: dict, run_dir: Path) -> dict:
    """Keyword arguments for trl.SFTConfig, verified against trl==0.29.1 and transformers==5.27.1."""
    t = sft["train"]
    ck = sft["checkpoint"]
    kw = {
        "output_dir": str(run_dir),
        "num_train_epochs": t["epochs"],
        "max_steps": t.get("max_steps", -1),
        "learning_rate": float(t["lr"]),
        "lr_scheduler_type": t["lr_scheduler"],
        "warmup_steps": warmup_steps_from_train(t),
        "weight_decay": t["weight_decay"],
        "per_device_train_batch_size": t["per_device_batch"],
        "per_device_eval_batch_size": t["per_device_batch"],
        "gradient_accumulation_steps": t["grad_accum"],
        "bf16": t["bf16"],
        "gradient_checkpointing": t.get("gradient_checkpointing", True),
        "eval_strategy": "steps",
        "eval_steps": t["eval_steps"],
        "save_strategy": "steps",
        "save_steps": ck["save_steps"],
        "save_total_limit": ck["save_total_limit"],
        "logging_steps": t["logging_steps"],
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "seed": t["seed"],
        "data_seed": t["seed"],
        "report_to": "none",
        "remove_unused_columns": False,
        "optim": t["optim"],
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "max_length": sft["max_seq_len"],
        # Keep eval from gathering full 248k-vocab logits for the validation split.
        "prediction_loss_only": True,
        "eval_accumulation_steps": 1,
        "train_sampling_strategy": "group_by_length",
    }
    fields = _sft_config_fields()
    if fields is None:
        return kw
    if "train_sampling_strategy" not in fields and "group_by_length" in fields:
        kw.pop("train_sampling_strategy", None)
        kw["group_by_length"] = True
    return {k: v for k, v in kw.items() if k in fields}


def build_sft_config(sft: dict, run_dir: Path):
    from trl import SFTConfig
    return SFTConfig(**build_sft_config_kwargs(sft, run_dir))


def _callbacks(guard: GamingGuard, state_meta: dict, busy_exit: int):
    from transformers import TrainerCallback

    class GuardCallback(TrainerCallback):
        def __init__(self):
            self.busy: GuardResult | None = None

        def on_train_begin(self, args, state, control, **kw):
            res = guard.check()
            if res.busy:
                self.busy = res
                control.should_training_stop = True
            return control

        def on_step_end(self, args, state, control, **kw):
            if guard.due(state.global_step):
                res = guard.check()
                if res.busy:
                    self.busy = res
                    control.should_save = True
                    control.should_training_stop = True
            return control

    class StateCallback(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            ck = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ck.is_dir():
                write_json(ck / STATE_FILE, {**state_meta, "global_step": state.global_step, "epoch": state.epoch})
                order = run_dir_of(ck) / ORDER_FILE
                if order.exists():
                    shutil.copyfile(order, ck / ORDER_FILE)
            return control

    return GuardCallback(), StateCallback()


def run_train(recipe: Recipe, resume: str | None = None, dry_run: bool = False) -> int:
    from ..hub import HubError, require_train_export_pins
    sft = recipe.section("sft")
    try:
        require_train_export_pins(recipe)
    except HubError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    p = plan(recipe)
    if dry_run:
        print(json.dumps(p, indent=1, default=str))
        return 0

    guard = GamingGuard.from_config(sft["gaming_guard"], [recipe.dir, REPO_ROOT])
    busy_exit = int(sft["gaming_guard"].get("busy_exit_code", 75))
    pre = guard.check()
    if pre.busy:
        print(f"gaming guard: host busy before start ({pre.detail}); nothing started", file=sys.stderr)
        return busy_exit

    run_dir = Path(p["run_dir"])
    resume_ck: str | bool | None = None
    if resume is not None:
        ck = Path(resume) if resume not in ("", "latest", "auto") else find_latest_checkpoint(run_dir)
        if ck is None or not Path(ck).is_dir():
            print(f"--resume: no checkpoint found in {run_dir}", file=sys.stderr)
            return 2
        resume_ck = str(ck)

    train_file, valid_file = Path(p["train_file"]), Path(p["valid_file"])
    for f in (train_file, valid_file):
        if not f.exists():
            print(f"missing data file {f}; run `mlf datagen` first", file=sys.stderr)
            return 2
    meta = {"config_hash": _sha(recipe.raw), "train_fingerprint": file_fingerprint(train_file),
            "seed": sft["train"]["seed"], "recipe": recipe.name}
    if resume_ck:
        sf = Path(resume_ck) / STATE_FILE
        if sf.exists():
            prev = json.loads(sf.read_text())
            for k in ("config_hash", "train_fingerprint"):
                if prev.get(k) != meta[k]:
                    print(f"--resume: {k} changed since the checkpoint ({prev.get(k)} -> {meta[k]}); refusing",
                          file=sys.stderr)
                    return 2

    from trl import SFTTrainer
    t = sft["train"]
    model, tok, peft_cfg = _load_model(recipe)
    train_rows = load_rows(train_file, sft.get("skill_repeat"), t["seed"], shuffle=True)
    valid_rows = load_rows(valid_file, None, t["seed"], shuffle=False)
    order_path = write_data_order(run_dir, train_rows, t["seed"])
    if resume_ck and (Path(resume_ck) / ORDER_FILE).exists():
        prev = json.loads((Path(resume_ck) / ORDER_FILE).read_text())
        if prev.get("sha256") != json.loads(order_path.read_text())["sha256"]:
            print("--resume: training data order differs from the checkpoint; refusing", file=sys.stderr)
            return 2
    train_ds, d1 = _build(train_rows, tok, sft)
    valid_ds, d2 = _build(valid_rows, tok, sft)
    print(f"train {len(train_ds)} kept ({d1} over length dropped); valid {len(valid_ds)} kept ({d2} dropped)")

    args = build_sft_config(sft, run_dir)
    guard_cb, state_cb = _callbacks(guard, meta, busy_exit)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds,
                         data_collator=LabelCollator(pad), processing_class=tok, peft_config=peft_cfg,
                         callbacks=[guard_cb, state_cb])
    trainer.train(resume_from_checkpoint=resume_ck)
    if guard_cb.busy is not None:
        step = trainer.state.global_step
        ck = run_dir / f"checkpoint-{step}"
        if step > 0 and not ck.is_dir():
            # The step-end save normally writes it; fall back to an explicit save.
            trainer._save_checkpoint(trainer.model, trial=None)
        if ck.is_dir() and not (ck / STATE_FILE).exists():
            write_json(ck / STATE_FILE, {**meta, "global_step": step, "epoch": trainer.state.epoch})
        where = str(ck) if ck.is_dir() else "no new checkpoint (stopped before the first step; resume from the previous one)"
        print(f"gaming guard: host busy ({guard_cb.busy.detail}); {where}; exiting {busy_exit}", file=sys.stderr)
        return busy_exit
    adapter = run_dir / "adapter"
    trainer.save_model(str(adapter))
    tok.save_pretrained(str(adapter))
    write_json(run_dir / "train_summary.json", {**meta, "global_step": trainer.state.global_step})
    print(f"adapter -> {adapter}")
    return 0
