# Roadmap

This repository is a long-lived product. Phases are sequential unless marked otherwise; each phase lands through a reviewed pull request into a feature branch.

| phase | goal | status |
|---|---|---|
| R0 | Scaffold: pipeline package, Lumen recipe, docs, CPU tests | this PR |
| R1 | Lumen v0 | next |
| R2 | GRPO alignment on parse/tool-call tasks | planned |
| R3 | Quantization-aware training and evals | planned |
| R4 | On-policy distillation between SFT and RL | planned |
| R5 | More export targets and on-device benchmarks | planned |
| R6 | Recipe template for new app models | planned |

## R0: scaffold (this PR)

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
- Exit: model card filled with measured numbers; artifact handed to the app integration.

## R2: GRPO pass

- GRPO ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)) on the parse and tool-call tasks, with rewards from the same code verifiers used in datagen (schema validity, numeric grounding, tool schema, SQL executes).
- Compare against SFT-only on the quantized artifact.

## R3: quantization-aware training and evals

- Quantization-aware training for the shipping 4-bit format, and evals that always score the quantized artifact.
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
