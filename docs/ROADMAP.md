# Roadmap

This repository is a long-lived product. Phases are sequential unless marked otherwise; each phase lands through a reviewed pull request into a feature branch.

| phase | goal | status |
|---|---|---|
| R0 | Scaffold: pipeline package, Lumen recipe, docs, CPU tests | in review (PR #1) |
| R1 | Lumen v0 | next |
| R2 | GRPO alignment on parse/tool-call tasks | planned |
| R3 | Quantization-aware training and evals | planned |
| R4 | On-policy distillation between SFT and RL | planned |
| R5 | More export targets and on-device benchmarks | planned |
| R6 | Recipe template for new app models | planned |

## R0: scaffold (PR #1)

- Generic `pipeline/` package with `mlf` CLI: datagen, train, align, eval, export, guard-check.
- Lumen kit imported as `recipes/lumen-accountant/` and adapted through plugin interfaces.
- Resumable SFT checkpoints and the gaming guard for the shared training host.
- Docs: architecture, roadmap, methods comparison, training host.
- CPU unit tests for verifiers, config loading, CLI wiring, guard, masking and metrics.

## R1: Lumen v0

- 10–20k synthetic examples from the Lumen generator (full config gives 40k train), verified by the code verifiers.
- bf16 LoRA SFT on Qwen3.5-2B.
- Export to GGUF Q4_K_M (Q8_0 as the quantization-loss reference).
- Eval of the Q4_K_M artifact against the few-shot base model on the held-out split.
- Hardware: the local RTX 5070 Ti (16 GB, Blackwell sm_120) on a Windows 11 PC, running under WSL2 Ubuntu with PyTorch CUDA 12.8+ wheels. See [TRAINING_HOST.md](TRAINING_HOST.md).
- Teacher generation stays disabled for R1: the template generator's 40k training rows are enough for v0.
- Export writes `model-manifest.json` next to the default artifact (`qwen3_5-2b-acct-Q4_K_M.gguf`) and one sidecar per quant; format pending App Builder confirmation (see [CONTRACT.md](CONTRACT.md)).
- **R1 data target: v5 layout output (pending contract).** The app is expected to end assistant turns with a v5 generative-UI layout `{surface, headline, blocks[]}` built from 14 block types, with numbers only as binding ids such as `{goal.dining.projected}`, never literal amounts. App Builder will pin this in `contract/layout.schema.json`, `contract/tools.json`, `contract/MODEL.md` and `contract/examples.jsonl`. Until then the generator keeps the kit's current outputs, and the layout verifier hook (`datagen.verify.layout.enabled`, off by default) stays a placeholder.
- Exit: model card filled with measured numbers; artifact handed to the app integration.

## R1.5: teacher paraphrase augmentation

- Optional paraphrase augmentation of prose targets (nudge, answers) with a teacher model. Not part of R1.
- Teacher model: to be decided.

## R2: GRPO pass

- GRPO ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)) on the parse and tool-call tasks, with rewards from the same code verifiers used in datagen (schema validity, numeric grounding, tool schema, SQL executes).
- Compare against SFT-only on the quantized artifact.

## R3: quantization-aware training and evals

- Quantization-aware training for the shipping 4-bit format, and evals that always score the quantized artifact.
- Grammar checks for free-text surfaces use LanguageTool.
- Grammar-sensitivity checks: quantization harms capabilities unevenly. In [arXiv 2612.17349](https://arxiv.org/abs/2612.17349), 4-bit Qwen made +19% grammar errors while Llama improved. Track grammar error rate for free-text surfaces (answers, nudges) across Q8_0, Q4_K_M and QAT builds.

## R4: on-policy distillation

- On-policy distillation between SFT and RL, as used for Nanbeige4.3 ([arXiv 2612.22025](https://arxiv.org/abs/2612.22025)): dense token-level supervision on student-generated turns with response-level reward weighting.
- Needs a teacher; decide between a larger open model served locally and an API teacher.

## R5: export targets and on-device benchmarks

- MLX (4-bit) for iOS via MLX-Swift; LiteRT / ExecuTorch for Android.
- On-device benchmarks on real phones: time to first token (TTFT), decode tok/s, peak RSS, for each export and device class.

## R6: recipe template

- A `recipes/_template/` with config, adapter stubs, schema and eval placeholders, plus a short guide, so a new app model can be added quickly.

## Standing tracks

### Methods bake-off

- Each promising candidate method gets a small, fixed-budget benchmark against the current baseline on the Lumen evals (`mlf eval` on the quantized artifact).
- Results are recorded in [METHODS.md](METHODS.md) under *Tried*, with the eval numbers. A candidate moves to *In use* only if it beats the current method there.

Ranked shortlist from the 2026-12-16 fine-tuning digest (sources and per-item review in [METHODS.md](METHODS.md)). Common setup: RTX 5070 Ti 16 GB, same train/valid/test splits, seed 3407, `mlf eval` on the Q4_K_M artifact, compared with the R1 LoRA SFT baseline.

| rank | candidate | fixed-budget experiment | decision metric |
|---|---|---|---|
| 1 | Baseline: bf16 LoRA SFT on Qwen3.5-2B (R1) | Full R1 run, 2 epochs on the 40k train split; also one run on a 10k subset for budget-matched comparisons | parse field F1 and txn_exact, tool-call name/argument accuracy, grounded-number rate on prose |
| 2 | Smaller base: Qwen3.5-0.8B bf16 LoRA SFT | Same 40k data, same LoRA config and epochs as rank 1; export Q4_K_M; record GGUF size | Must be within 2 points of rank 1 on parse field F1 and tool-call accuracy to justify a switch; report size and tokens-to-answer |
| 3 | GRPO with per-field verifier rewards (digest items 10, 11) | Start from the best R1 checkpoint; TRL GRPO, 8 generations, 300 steps, parse and tools rows only; reward = schema-valid + per-field match + required keys present (missing key is not a match for a null gold field), invalid JSON = 0; keep the best checkpoint by valid-split score, not the last | Gain over the SFT start on parse field F1, JSON validity and tool-call accuracy; peak VRAM must stay under 16 GB |
| 4 | Failure-driven targeted data (digest item 1) | Categorise R1 eval failures by field and skill; generate up to 4k targeted rows for the top categories with the existing generator; retrain rank 1 with the same budget | Per-category error reduction on the held-out split without regressions on other skills |
| 5 | LoRA learning-rate tuning before LoRA variants (digest items 8, 9) | Rank 1 on the 10k subset with lr in {1e-4, 2e-4, 5e-4}; DoRA/PiSSA only if tuning does not close the gap | Best valid-split loss is not enough; use the Q4_K_M eval metrics |

### Ongoing monitoring

- Track **tokens-to-answer** when MoE expert counts change: fewer active experts can raise throughput but lengthen answers ([arXiv 2612.20396](https://arxiv.org/abs/2612.20396)). Relevant if a recipe moves to an MoE base model.
- Track **multi-turn state retention** for multi-step tool trajectories and onboarding ([arXiv 2612.21021](https://arxiv.org/abs/2612.21021)).
- **CI**: add automated test runs once a token with workflow scope is available. Until then, run `python -m pytest` locally before each review.

## Research intake

Findings from the daily ML research brief and from external scouting digests are added here when relevant, with the paper link and the claimed result, and listed as candidates in [METHODS.md](METHODS.md).

| date | source | finding | relevance | action |
|---|---|---|---|---|
| 2026-12-16 | daily research brief | Quantization degrades grammar unevenly across architectures ([2612.17349](https://arxiv.org/abs/2612.17349)) | eval design | planned for R3 |
| 2026-12-16 | daily research brief | On-policy distillation between SFT and RL ([2612.22025](https://arxiv.org/abs/2612.22025)) | alignment | planned for R4 |
| 2026-12-16 | fine-tuning digest (open source contrinbutor) | 23 techniques reviewed against primary sources | all stages | recorded in METHODS.md; bake-off shortlist above |
