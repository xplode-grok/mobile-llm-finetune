# Architecture

## Stages

```
 recipe.yaml
     |
     v
 datagen ──► generator plugin (synthetic) and/or teacher model ──► code verifiers ──► train / valid / test JSONL
     |                                                               (schema, JSON, grounding, dedupe,
     |                                                                held-out leakage, recipe checks)
     v
 train (SFT) ──► LoRA / QLoRA via TRL, assistant-only loss ──► adapter + periodic checkpoints (resumable)
     |
     v
 align (optional) ──► GRPO with code-verifier rewards, or DPO on preference pairs ──► adapter
     |
     v
 export ──► merge LoRA ──► GGUF bf16 ──► imatrix ──► Q4_K_M (ships) + Q8_0 (reference) + model-manifest.json   [MLX, LiteRT: stubs]
     |
     v
 eval ──► llama-server on the quantized artifact  vs  few-shot quantized base model ──► report + deltas
```

Each recipe plugs into the generic stages through plugin references of the form `path/to/file.py:function`, resolved relative to the recipe directory:

| plugin | signature | purpose |
|---|---|---|
| `datagen.generator` | `(config_path, recipe_dir) -> {split: [rows]}` | produce rows in chat format `{id, skill, messages, tools?, meta?}` |
| `datagen.verify.recipe_verifier` | `(row, split) -> [reasons]` | domain checks on top of the generic verifiers |
| `eval.scorer` | `(cases, preds, baseline, recipe_dir) -> report` | task metrics; `baseline` is `gold`/`corrupt` for sanity checks |
| `align.reward_verifier` | same as recipe verifier | reward source for GRPO |

## Config schema

One YAML file per recipe. Paths are relative to the recipe directory. Unknown keys and wrong types are rejected. Defaults live in `pipeline/config.py`.

| key | meaning |
|---|---|
| `name`, `description` | recipe identity |
| `base_model.id`, `base_model.fallback` | Hugging Face model ids |
| `output_dir` | run outputs (git-ignored) |
| `datagen.generator`, `datagen.generator_config`, `datagen.output_dir` | generator plugin and its config |
| `datagen.teacher.{enabled, base_url, model, api_key_env, tasks, temperature, max_tokens}` | optional teacher endpoint; the key is read from the named environment variable |
| `datagen.verify.{recipe_verifier, json_skills, schemas, grounding, dedupe, heldout_split}` | verifier settings |
| `sft.backend` | `trl` or `unsloth` |
| `sft.method` | `lora` (bf16) or `qlora` (4-bit NF4 base) |
| `sft.{train_file, valid_file, skill_repeat, max_seq_len, chat_template_kwargs, loss_mask}` | data and masking |
| `sft.lora.{r, alpha, dropout, target_modules, exclude_modules}` | adapter; `all-linear` targets every linear layer |
| `sft.train.{epochs, max_steps, lr, lr_scheduler, warmup_ratio, weight_decay, per_device_batch, grad_accum, bf16, gradient_checkpointing, eval_steps, logging_steps, seed, optim}` | optimizer and schedule |
| `sft.checkpoint.{save_steps, save_total_limit}` | checkpoint every N optimizer steps |
| `sft.gaming_guard.{enabled, command, processes, check_every_steps, timeout_s, busy_exit_code}` | pause when the host is busy |
| `align.{method, reward_verifier, tasks, beta, num_generations, lr, max_steps}` | `none`, `grpo` or `dpo` |
| `eval.{test_file, scorer, artifact, reference_artifact, base_model_artifact, few_shot, server, max_tokens, limit, grammar_check}` | evaluation of the quantized export |
| `export.{targets, llama_cpp_dir, quantizations, imatrix, chat_template, out_dir, artifact_stem, manifest}` | export targets, quantization, artifact naming and `model-manifest.json` sidecar |
| `contract.{tool_call_format, enable_thinking, tools_file, schema_version, tools_version, context_length, sampling}` | app contract recorded in the manifest (see [CONTRACT.md](CONTRACT.md)) |
| `datagen.verify.layout.{enabled, skills, schema, check_literal_amounts, binding_pattern}` | placeholder v5 layout checks, off by default |

## Resumable training

- A checkpoint is written every `sft.checkpoint.save_steps` optimizer steps. Each checkpoint directory also gets `mlf_state.json` with the global step, epoch, a hash of the recipe and a fingerprint of the training file.
- `mlf train --resume` continues from the latest checkpoint; `--resume <dir>` picks one. It uses the Trainer/TRL `resume_from_checkpoint`, which restores model, optimizer, scheduler, RNG state and the dataloader position.
- The data order is reproduced on resume because rows are shuffled with the configured seed and encoded deterministically. If the recipe or the training file changed since the checkpoint, resume refuses instead of silently mixing runs.

## Gaming guard

- `sft.gaming_guard.command` runs before training and every `check_every_steps` optimizer steps, with `processes` appended as arguments and in `MLF_GUARD_PROCESSES`.
- Exit 0 means free; any other exit means busy. A command that cannot run or times out counts as busy.
- When busy, the trainer saves a checkpoint and exits with `busy_exit_code` (default 75), so a scheduler can retry later with `--resume`.
- `scripts/gaming_guard.sh` is the reference command for WSL2: it reads `tasklist.exe /FO CSV /NH` and matches the configured Windows process names (for example `BlackDesert64.exe`, `Wow*.exe`).

## Evaluation contract

Evaluation always runs on the **quantized exported artifact** (the file the app ships), never on the bf16 merged model alone. The baseline is the base model, quantized the same way, prompted few-shot with solved examples from the validation split. Generic metrics: JSON validity, grammar checks on free text, tokens-to-answer. Recipe metrics: field accuracy, tool-call accuracy and task-specific checks.
