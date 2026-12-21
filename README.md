# mobile-llm-finetune

A pipeline for fine-tuning small LLMs so they run **directly inside mobile apps** on iOS and Android. It covers data generation and filtering, LoRA/QLoRA supervised fine-tuning, alignment, evaluation of the quantized export, and export to on-device formats (GGUF via llama.cpp first; MLX and LiteRT later).

It is maintained as a long-lived project: new recipes, methods and evals are added over time. See [docs/ROADMAP.md](docs/ROADMAP.md) and the living methods comparison in [docs/METHODS.md](docs/METHODS.md).

The first recipe is **Lumen**, an on-device personal accountant model: [recipes/lumen-accountant/](recipes/lumen-accountant/). Plan: Qwen3.5-2B with bf16 LoRA, exported to GGUF Q4_K_M (about 1.3 GB), served by llama.cpp on both platforms. Nothing has been trained yet.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements/cpu.lock
pip install --no-deps -e .

# GPU host only. Torch comes from the CUDA 12.8 index; never use --extra-index-url.
pip install --require-hashes --no-deps -r requirements/torch-cu128.lock \
  --index-url https://download.pytorch.org/whl/cu128
pip install --require-hashes -r requirements/train.lock

R=recipes/lumen-accountant/recipe.yaml
mlf datagen --recipe $R --generator-config gen/config.sample.json   # generate + verify + split
mlf train   --recipe $R --dry-run                                   # resolved training plan
mlf train   --recipe $R                                             # LoRA SFT (GPU)
mlf train   --recipe $R --resume                                    # continue from the latest checkpoint
mlf export  --recipe $R --dry-run                                   # merge + GGUF + Q4_K_M commands
mlf eval    --recipe $R                                             # quantized artifact vs few-shot base
mlf eval    --recipe $R --baseline gold                             # scorer sanity check, no model
mlf guard-check --recipe $R                                         # is the GPU host busy with a game?
```

`python -m pipeline ...` works the same as `mlf ...`.

## Layout

```
pipeline/                 generic, model-agnostic pipeline driven by one YAML per recipe
  config.py               recipe loading, defaults, validation
  cli.py                  mlf datagen | train | align | eval | export | guard-check
  datagen/                generator/teacher hooks and code verifiers (schema, grounding, dedupe, held-out)
  sft/                    LoRA/QLoRA SFT via TRL, assistant-only loss masking, checkpoints, gaming guard
  align/                  GRPO (code-verifier rewards) and DPO interfaces
  eval/                   quantized-artifact eval vs few-shot base; generic metrics
  export/                 merge LoRA -> GGUF -> Q4_K_M / Q8_0; MLX and LiteRT stubs
recipes/lumen-accountant/ Lumen recipe: schema, chat templates, generator, prompts, eval sets, adapter
docs/                     ARCHITECTURE, ROADMAP, METHODS, TRAINING_HOST
requirements/             hash-pinned lockfiles (`cpu.lock`, `torch-cu128.lock`, `train.lock`)
scripts/gaming_guard.sh   checks via /mnt/c/Windows/System32/tasklist.exe whether a game is running
scripts/run_or_resume.sh  04:00 ICT unattended train/resume; refuses if the gaming guard is disabled
tests/                    CPU-only unit tests, no GPU or network
```

## Rules for this repository

- No secrets, tokens, API keys or model weights in git. Teacher API keys are read from an environment variable. Weights, checkpoints, outputs and large generated data are git-ignored; only small samples and the generators are committed.
- Every code change is reviewed before it merges.
- A method only becomes the default after it beats the current one on our own evals ([docs/METHODS.md](docs/METHODS.md)).

## License

Apache-2.0. See [LICENSE](LICENSE).
